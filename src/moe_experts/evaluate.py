"""Evaluation: per-label perplexity (RQ2), expert specialization (RQ1), routing
stickiness / predictability for storage-offloaded inference (RQ3).

All routing statistics use the top-k expert sets recorded for every non-header,
non-pad token of the test split.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from moe_experts.data.format import AXES, collate
from moe_experts.model.moe import moe_modules, record_routing, set_route_targets
from moe_experts.train import batches, evaluate_loss, load_split, load_trained, strip_meta


def nmi(x: np.ndarray, y: np.ndarray) -> float:
    """Normalized mutual information (arithmetic mean normalization) of two int arrays."""
    if len(x) == 0:
        return float("nan")
    def H(a):
        p = np.bincount(a) / len(a); p = p[p > 0]; return -(p * np.log(p)).sum()
    joint = Counter(zip(x.tolist(), y.tolist())); n = len(x)
    px, py = Counter(x.tolist()), Counter(y.tolist())
    mi = sum(c / n * math.log((c / n) / (px[a] / n * py[b] / n)) for (a, b), c in joint.items())
    d = (H(x) + H(y)) / 2
    return float(mi / d) if d > 0 else 0.0


@torch.no_grad()
def collect_routing(model, items, tok, bs, device, max_batches=None):
    """Returns per-layer list of per-window dicts with topk (T,k) arrays and token labels."""
    model.eval(); set_route_targets(model, None)
    recs = defaultdict(list)
    for bi, b in enumerate(batches(items, bs, False, 0)):
        if max_batches and bi >= max_batches:
            break
        batch = collate(strip_meta(b), tok.pad_token_id)
        with record_routing(model) as mods, torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device))
        keep = (batch["attention_mask"] == 1) & (batch["is_header"] == 0)
        for m in mods:
            tk = m.last_topk.numpy()
            for j, x in enumerate(b):
                kj = keep[j].numpy()
                recs[m.layer_idx].append({
                    "topk": tk[j][kj], "turn": batch["turn"][j].numpy()[kj],
                    "lang": batch["lang"][j].numpy()[kj], "register": batch["register"][j].numpy()[kj],
                    "domain": batch["domain"][j].numpy()[kj], "source": x["_source"]})
    return recs


def specialization(recs, E):
    """RQ1: per layer and axis, usage matrix label x expert and NMI(top-1 expert; label)."""
    out = {}
    for layer, wins in recs.items():
        top1 = np.concatenate([w["topk"][:, 0] for w in wins]).astype(int)
        allk = np.concatenate([w["topk"] for w in wins]).astype(int)
        res = {}
        for ax, names in AXES.items():
            lab = np.concatenate([w[ax] for w in wins]).astype(int)
            ok = lab >= 0
            mat = np.zeros((len(names), E), dtype=np.int64)
            for li in range(len(names)):
                sel = allk[lab == li].ravel()
                if sel.size:
                    mat[li] = np.bincount(sel, minlength=E)
            res[ax] = {"nmi_top1": nmi(top1[ok], lab[ok]), "usage": mat.tolist(), "labels": names}
        res["expert_load"] = (np.bincount(allk.ravel(), minlength=E) / allk.size).tolist()
        out[layer] = res
    return out


def stickiness(recs, E, Ns=(8, 16, 32, 64), ms=(2, 4)):
    """RQ3 metrics per layer, computed within speaker turns (segments of equal turn id).
    - reuse_top1: P(top-1 expert of token t == top-1 of token t-1)
    - jaccard_k:  mean Jaccard overlap of consecutive top-k sets
    - turn_entropy_bits: entropy of the expert-usage histogram within a turn (vs log2 E max)
    - experts_for_90pct: experts needed to cover 90% of a turn's selections
    - firstN_cover[N][m]: fraction of a turn's remaining selections (after N tokens) that fall
      in the m experts most used in its first N tokens; global_cover[m] = same with the m most
      used experts overall (a no-lookahead baseline)."""
    out = {}
    for layer, wins in recs.items():
        allk = np.concatenate([w["topk"] for w in wins]).astype(int)
        glob_rank = np.argsort(-np.bincount(allk.ravel(), minlength=E))
        reuse, jac, ent, e90 = [], [], [], []
        cover = {N: {m: [] for m in ms} for N in Ns}
        gcover = {N: {m: [] for m in ms} for N in Ns}
        for w in wins:
            tk, turn = w["topk"].astype(int), w["turn"]
            for t in np.unique(turn):
                seg = tk[turn == t]
                if len(seg) < 2:
                    continue
                reuse.append((seg[1:, 0] == seg[:-1, 0]).mean())
                jac.append(np.mean([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(seg[1:], seg[:-1])]))
                h = np.bincount(seg.ravel(), minlength=E) / seg.size
                nz = h[h > 0]; ent.append(float(-(nz * np.log2(nz)).sum()))
                srt = np.sort(h)[::-1]; e90.append(int(np.searchsorted(np.cumsum(srt), 0.9) + 1))
                for N in Ns:
                    if len(seg) <= N + 4:
                        continue
                    first, rest = seg[:N].ravel(), seg[N:].ravel()
                    rank = np.argsort(-np.bincount(first, minlength=E))
                    for m in ms:
                        cover[N][m].append(np.isin(rest, rank[:m]).mean())
                        gcover[N][m].append(np.isin(rest, glob_rank[:m]).mean())
        f = lambda v: float(np.mean(v)) if len(v) else float("nan")
        out[layer] = {
            "turns": len(ent), "reuse_top1": f(reuse), "chance_reuse_top1": 1.0 / E,
            "jaccard_k": f(jac), "turn_entropy_bits": f(ent), "max_entropy_bits": math.log2(E),
            "experts_for_90pct": f(e90),
            "firstN_cover": {N: {m: f(cover[N][m]) for m in ms} for N in Ns},
            "global_cover": {N: {m: f(gcover[N][m]) for m in ms} for N in Ns},
            "n_turns_per_N": {N: len(cover[N][ms[0]]) for N in Ns},
        }
    return out


def evaluate(run_dir: str, split: str = "test", bs: int = 8, max_batches: int | None = None):
    from transformers import AutoTokenizer
    run_dir = Path(run_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_trained(run_dir, device)
    tok = AutoTokenizer.from_pretrained(run_dir / "final")
    items = load_split(Path(config["data"]["processed_dir"]) / f"{split}.jsonl", tok, config["training"]["seq_len"])
    res = {"run": config["run_name"], "split": split, "ppl": evaluate_loss(model, items, tok, bs, device, max_batches)}
    if moe_modules(model):
        E = config["model"]["num_experts"]
        recs = collect_routing(model, items, tok, bs, device, max_batches)
        res["specialization"] = specialization(recs, E)
        res["stickiness"] = stickiness(recs, E)
    (run_dir / f"eval_{split}.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def analyze_expert_specialization(config: dict, checkpoint: str):
    return evaluate(checkpoint)
