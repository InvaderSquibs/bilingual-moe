"""Fine-tune a dense baseline or an upcycled MoE on data/processed.

Routing variants (config training.routing):
  "learned"     : LM loss + load-balancing + z-loss
  "supervised"  : LM loss + z-loss + label-supervised routing loss (no balance loss)
  "both"        : LM loss + load-balancing + z-loss + label-supervised routing loss
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import torch

from moe_experts.data.format import collate, encode_record, windows
from moe_experts.model.moe import (build_model, build_route_target, collect_aux_losses,
                                   expert_divergence, expert_reference, moe_modules, set_route_targets)


def load_split(path: Path, tok, seq_len: int, limit: int | None = None):
    items = []
    with open(path) as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            rec = json.loads(line)
            for w in windows(encode_record(rec, tok), seq_len):
                w["_domain"], w["_register"], w["_source"] = rec["domain"], rec.get("register"), rec["source"]
                items.append(w)
    return items


def expert_map_from_config(cfg: dict) -> dict:
    """configs: model.expert_map: {axis: {label_name: [expert ids]}} -> ids."""
    from moe_experts.data.format import label_id
    em = cfg["model"].get("expert_map", {})
    return {ax: {label_id(ax, name): ids for name, ids in m.items()} for ax, m in em.items()}


def batches(items, bs, shuffle, seed):
    idx = list(range(len(items)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for s in range(0, len(idx), bs):
        yield [items[i] for i in idx[s:s + bs]]


def strip_meta(b):
    return [{k: v for k, v in x.items() if not k.startswith("_")} for x in b]


@torch.no_grad()
def evaluate_loss(model, items, tok, bs, device, max_batches=None):
    """Mean token NLL overall and per domain/register/language."""
    model.eval()
    tot, cnt = {}, {}
    # with a batch cap, evaluate a fixed (seeded) random sample, not the first rows of the file,
    # which are sorted by source
    for bi, b in enumerate(batches(items, bs, max_batches is not None, 0)):
        if max_batches and bi >= max_batches:
            break
        batch = collate(strip_meta(b), tok.pad_token_id)
        set_route_targets(model, None)
        ids = batch["input_ids"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(input_ids=ids, attention_mask=batch["attention_mask"].to(device)).logits
        nll = torch.nn.functional.cross_entropy(
            logits[:, :-1].float().transpose(1, 2), batch["labels"][:, 1:].to(device),
            reduction="none", ignore_index=-100).cpu()                 # (B, T-1)
        valid = (batch["labels"][:, 1:] != -100) & (batch["is_header"][:, 1:] == 0)
        for j, x in enumerate(b):
            keys = ["all", f"domain:{x['_domain']}", f"register:{x['_register']}"]
            v = valid[j]
            for k in keys:
                tot[k] = tot.get(k, 0.0) + nll[j][v].sum().item(); cnt[k] = cnt.get(k, 0) + int(v.sum())
            for lid, name in enumerate(["en", "es", "zh"]):
                m = v & (batch["lang"][j, 1:] == lid)
                if m.any():
                    k = f"lang:{name}"
                    tot[k] = tot.get(k, 0.0) + nll[j][m].sum().item(); cnt[k] = cnt.get(k, 0) + int(m.sum())
    model.train()
    return {k: {"nll": tot[k] / cnt[k], "ppl": math.exp(tot[k] / cnt[k]), "tokens": cnt[k]} for k in tot if cnt[k]}


def register_penalty(logits, batch, costs, device, max_rows=2048):
    """Expected 'too hard' cost of the next token: sum_v p(v) * alpha * max(0, grade_v - target),
    at positions whose NEXT token belongs to text labeled with a register band (non-header).
    Graded: a word one grade too hard costs 1, five grades too hard costs 5. (The light 'too easy'
    cost is judged per reply in evaluation only; per token it would punish common words.)"""
    from moe_experts.data.format import label_id
    nxt_reg = batch["register"][:, 1:].to(device)
    ok = (batch["is_header"][:, 1:] == 0).to(device) & (batch["attention_mask"][:, 1:] == 1).to(device)
    lg = logits[:, :-1]
    terms = []
    for band, cost in costs.items():
        sel = ok & (nxt_reg == label_id("register", band))
        if not sel.any():
            continue
        rows = lg[sel]
        if rows.shape[0] > max_rows:
            rows = rows[torch.randperm(rows.shape[0], device=device)[:max_rows]]
        probs = rows.float().softmax(-1)
        if cost.numel() < probs.shape[-1]:           # output layer is padded past len(tokenizer)
            cost = torch.cat([cost, torch.zeros(probs.shape[-1] - cost.numel(), device=cost.device)])
        terms.append(probs @ cost)
    return torch.cat(terms).mean() if terms else None


def register_easy_penalty(logits, batch, easy, token_grades, device, min_ref_grade=5.0, max_rows=2048):
    """H6: 'too easy' cost at word slots. At positions whose NEXT (reference) token is a substantive
    whole word (grade >= min_ref_grade) inside text labeled intermediate/advanced, the expected
    grade shortfall of the model's choice among graded words:
        sum_{v graded} p(v) * max(0, L - g_v) / sum_{v graded} p(v).
    Function-word slots and ungraded pieces are untouched, so short common words are not punished."""
    from moe_experts.data.format import label_id
    nxt_reg = batch["register"][:, 1:].to(device)
    nxt_tok = batch["labels"][:, 1:].to(device)
    ok = (batch["is_header"][:, 1:] == 0).to(device) & (batch["attention_mask"][:, 1:] == 1).to(device)
    tg = token_grades.to(device)
    V = tg.numel()
    ref_g = torch.full_like(nxt_tok, float("nan"), dtype=torch.float32)
    valid_tok = (nxt_tok >= 0) & (nxt_tok < V)
    ref_g[valid_tok] = tg[nxt_tok[valid_tok]]
    lg = logits[:, :-1]
    terms = []
    for band, cost in easy.items():
        sel = ok & (nxt_reg == label_id("register", band)) & (ref_g >= min_ref_grade)
        if not sel.any():
            continue
        rows = lg[sel]
        if rows.shape[0] > max_rows:
            rows = rows[torch.randperm(rows.shape[0], device=device)[:max_rows]]
        probs = rows.float().softmax(-1)[:, :V]
        graded = ~torch.isnan(cost)
        c = torch.nan_to_num(cost, nan=0.0).to(device)
        mass = probs[:, graded.to(device)].sum(-1).clamp_min(1e-6)
        terms.append((probs @ c) / mass)
    return torch.cat(terms).mean() if terms else None


def load_trained(run_dir, device="cpu"):
    """Rebuild the (possibly upcycled) model from a run directory."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    model = build_model(config)
    model.load_state_dict(torch.load(run_dir / "final" / "model.pt", map_location="cpu"))
    return model.to(device).eval(), config


def train(config: dict):
    from transformers import AutoTokenizer
    tc, mc = config["training"], config["model"]
    torch.manual_seed(config.get("seed", 0)); random.seed(config.get("seed", 0))
    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    out = Path(config.get("output_dir", "runs")) / config["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=1))

    tok = AutoTokenizer.from_pretrained(mc["name"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pdir = Path(config["data"]["processed_dir"])
    lim = tc.get("limit_docs")
    train_items = load_split(pdir / "train.jsonl", tok, tc["seq_len"], lim)
    val_items = load_split(pdir / "val.jsonl", tok, tc["seq_len"], lim)

    model = build_model(config).to(device)
    model.config.use_cache = False
    if tc.get("grad_checkpointing", False):
        model.gradient_checkpointing_enable()
    is_moe = bool(moe_modules(model))
    if tc.get("freeze_backbone", False):           # only experts + routers train
        assert is_moe, "freeze_backbone needs an MoE model"
        for p_ in model.parameters():
            p_.requires_grad = False
        for m in moe_modules(model):
            for p_ in m.parameters():
                p_.requires_grad = True
    exp_ref = expert_reference(model) if is_moe else None
    # register penalty: probability mass on above-level whole-word tokens where the text is labeled simple/intermediate
    w_reg = tc.get("w_register_penalty", 0.0)
    reg_masks = None                                # band -> per-token 'too hard' cost vector
    if w_reg > 0:
        from moe_experts.register import load_word_grades, token_grade_vector, too_hard_cost_vectors
        tg = token_grade_vector(tok, load_word_grades())
        reg_masks = {b: c.to(device) for b, c in too_hard_cost_vectors(tg).items()}
        print({b: int((c > 0).sum()) for b, c in reg_masks.items()}, "tokens with a too-hard cost per band")
    w_easy = tc.get("w_easy_penalty", 0.0)
    easy_vecs = tg_easy = None
    if w_easy > 0:
        from moe_experts.register import load_word_grades, token_grade_vector, too_easy_cost_vectors
        tg_easy = token_grade_vector(tok, load_word_grades())
        easy_vecs = too_easy_cost_vectors(tg_easy)
        print("too-easy penalty on", int((~torch.isnan(tg_easy)).sum()), "graded tokens")
    gen_eval = None
    if tc.get("gen_eval_every"):
        from moe_experts.eval_generation import GenEvaluator
        gen_eval = GenEvaluator(config["data"].get("prompt_suite", "data/processed/prompt_suite.jsonl"),
                                mc["name"], tok, device, limit=tc.get("gen_eval_limit", 96))
    E = mc.get("num_experts", 0)
    emap = expert_map_from_config(config) if is_moe else {}
    routing = tc.get("routing", "learned") if is_moe else "dense"
    w_bal = tc.get("w_balance", 0.01) if routing in ("learned", "both") else 0.0
    w_sup = tc.get("w_route_sup", 0.1) if routing in ("supervised", "both") else 0.0
    w_z = tc.get("w_zloss", 1e-3) if is_moe else 0.0
    sup_mode = tc.get("route_sup_mode", "union")         # "union" (v1/v2a) | "per_axis"
    sup_weights = tc.get("route_axis_weights", {"lang": 1.0, "register": 1.0, "domain": 0.5})

    params = [p for p in model.parameters() if p.requires_grad]
    router_params = [m.router.weight for m in moe_modules(model)]
    rid = {id(p) for p in router_params}
    groups = [{"params": [p for p in params if id(p) not in rid], "lr": tc["lr"]}]
    if router_params:
        groups.append({"params": router_params, "lr": tc.get("router_lr", tc["lr"] * 10)})
    opt = torch.optim.AdamW(groups, weight_decay=tc.get("weight_decay", 0.0), betas=(0.9, 0.95))
    steps_per_epoch = math.ceil(len(train_items) / (tc["micro_batch"] * tc["grad_accum"]))
    total = tc.get("max_steps") or steps_per_epoch * tc.get("epochs", 1)
    warm = tc.get("warmup_steps", max(1, total // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    log = open(out / "train_log.jsonl", "a")
    meta = {"event": "start", "n_params": sum(p.numel() for p in params), "train_windows": len(train_items),
            "val_windows": len(val_items), "total_steps": total, "routing": routing, "device": str(device)}
    log.write(json.dumps(meta) + "\n"); log.flush(); print(meta)
    step, t0, tokens_seen = 0, time.time(), 0

    def checkpoint_eval(step):
        rec = {"step": step, "event": "gen_eval"}
        if gen_eval is not None:
            rec["gen"] = gen_eval(model)
        if exp_ref is not None:
            rec["experts"] = expert_divergence(model, exp_ref)
        if len(rec) > 2:
            log.write(json.dumps(rec) + "\n"); log.flush()
            print({"step": step, "gen_all": rec.get("gen", {}).get("all"), "experts": rec.get("experts")})
    checkpoint_eval(0)
    if tc.get("eval_at_start", True):            # base model / fresh upcycle, before any update
        ev = evaluate_loss(model, val_items, tok, tc["micro_batch"], device, tc.get("eval_batches"))
        log.write(json.dumps({"step": 0, "event": "eval", "val": ev}) + "\n"); log.flush()
        print({"step": 0, "val_ppl": ev["all"]["ppl"]})
    model.train()
    done = False
    epoch = 0
    while not done:
        it = batches(train_items, tc["micro_batch"], True, config.get("seed", 0) + epoch)
        while True:
            acc = {"lm": 0.0, "balance": 0.0, "zloss": 0.0, "route_sup": 0.0}
            got = False
            for _ in range(tc["grad_accum"]):
                b = next(it, None)
                if b is None:
                    break
                got = True
                batch = collate(strip_meta(b), tok.pad_token_id)
                ids = batch["input_ids"].to(device)
                if is_moe and w_sup > 0:
                    set_route_targets(model, build_route_target(
                        {ax: batch[ax].to(device) for ax in ("lang", "register", "domain")}, emap, E,
                        per_axis=(sup_mode == "per_axis")), sup_weights)
                else:
                    set_route_targets(model, None)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    o = model(input_ids=ids, attention_mask=batch["attention_mask"].to(device),
                              labels=batch["labels"].to(device))
                loss = o.loss
                if reg_masks is not None:
                    pen = register_penalty(o.logits, batch, reg_masks, device)
                    if pen is not None:
                        loss = loss + w_reg * pen
                        acc["reg_pen"] = acc.get("reg_pen", 0.0) + pen.item() / tc["grad_accum"]
                if easy_vecs is not None:
                    pe = register_easy_penalty(o.logits, batch, easy_vecs, tg_easy, device)
                    if pe is not None:
                        loss = loss + w_easy * pe
                        acc["easy_pen"] = acc.get("easy_pen", 0.0) + pe.item() / tc["grad_accum"]
                if is_moe:
                    aux = collect_aux_losses(model)
                    loss = loss + w_bal * aux["balance"] + w_z * aux["zloss"]
                    if w_sup > 0 and "route_sup" in aux:
                        loss = loss + w_sup * aux["route_sup"]
                    for k in ("balance", "zloss", "route_sup"):
                        if k in aux:
                            acc[k] += aux[k].item() / tc["grad_accum"]
                (loss / tc["grad_accum"]).backward()
                acc["lm"] += o.loss.item() / tc["grad_accum"]
                tokens_seen += int(batch["attention_mask"].sum())
            if not got:
                break
            torch.nn.utils.clip_grad_norm_(params, tc.get("clip", 1.0))
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % tc.get("log_every", 10) == 0:
                rec = {"step": step, **{k: round(v, 5) for k, v in acc.items()}, "lr": sched.get_last_lr()[0],
                       "tok_per_s": round(tokens_seen / (time.time() - t0), 1),
                       "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else 0}
                log.write(json.dumps(rec) + "\n"); log.flush(); print(rec)
            if step % tc.get("eval_every", 200) == 0 or step >= total:
                ev = evaluate_loss(model, val_items, tok, tc["micro_batch"], device, tc.get("eval_batches"))
                log.write(json.dumps({"step": step, "event": "eval", "val": ev}) + "\n"); log.flush()
                print({"step": step, "val_ppl": ev["all"]["ppl"]})
            if tc.get("gen_eval_every") and step % tc["gen_eval_every"] == 0 and step < total:
                checkpoint_eval(step)
            if step >= total:
                done = True
                break
        epoch += 1
    set_route_targets(model, None)
    checkpoint_eval(step)
    (out / "final").mkdir(exist_ok=True)
    torch.save(model.state_dict(), out / "final" / "model.pt")  # load with load_trained()
    tok.save_pretrained(out / "final")
    summ = {"event": "end", "steps": step, "minutes": round((time.time() - t0) / 60, 2), "tokens_seen": tokens_seen}
    log.write(json.dumps(summ) + "\n"); log.close(); print(summ)
    return out
