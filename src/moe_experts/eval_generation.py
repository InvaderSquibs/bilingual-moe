"""Prompt-suite generation evaluation (RQ2 control): the SAME fixed prompts go to every model —
the untouched base model (frozen reference), the dense fine-tune, every MoE variant, and
intermediate checkpoints — so changes over training can be tracked.

Each prompt is a held-out multi-party conversation cut right before an AI turn, ending in the
AI's speaker header (which names the addressee). Per reply we score:
  lang_match     reply language (langid over en/es/zh) == addressee's preferred language
  level_err      share of content words above the target band's vocabulary ceiling (an error
                 when a 'simple' reply uses advanced words); see moe_experts.register
  level_cost     graded, asymmetric: heavy per-word cost for every grade a word sits ABOVE the
                 target (alpha=1/grade) + light reply-level cost for every grade the reply's
                 estimated level sits BELOW it (beta=0.25/grade); est_grade = that estimate
  fk / fh        Flesch-Kincaid grade (en) / Fernandez-Huerta (es) readability
  coherence_ppl  perplexity of the reply under the frozen base model, given the prompt
  rep3           share of repeated word trigrams (degeneration)
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

import torch

from moe_experts.data.format import turn_header
from moe_experts.register import level_cost, level_errors, load_thresholds, load_word_grades

STOP_STRINGS = ("\n", "[speaker=")


def build_prompt_suite(test_path, out_path, n=300, seed=0):
    """Balanced sample over (language pair, scenario, register) from synthetic TEST dialogues."""
    rng = random.Random(seed)
    cells = defaultdict(list)
    for line in open(test_path):
        r = json.loads(line)
        if not r.get("synthetic"):
            continue
        ai_idx = [i for i, t in enumerate(r["turns"]) if t["speaker"] == "AI" and i >= 2 and t.get("addressee_pref")]
        if not ai_idx:
            continue
        i = rng.choice(ai_idx)
        ctx = "".join(turn_header(t, r["register"]) + t["text"].strip() + "\n" for t in r["turns"][:i])
        ai = r["turns"][i]
        names = sorted({t["speaker"] for t in r["turns"] if t["speaker"] != "AI"})
        cells[(r.get("pair"), r["scenario"], r["register"])].append({
            "id": f"{r['id']}@{i}", "prompt": ctx + turn_header(ai, r["register"]), "addressee": ai.get("addressee"),
            "target_lang": ai["addressee_pref"], "register": r["register"], "pair": r.get("pair"),
            "scenario": r["scenario"], "domain": r["domain"], "names": names, "reference": ai["text"]})
    keys = sorted(cells)
    suite, k = [], 0
    while len(suite) < n and any(cells[c] for c in keys):      # round-robin over cells
        c = keys[k % len(keys)]
        if cells[c]:
            suite.append(cells[c].pop(rng.randrange(len(cells[c]))))
        k += 1
    Path(out_path).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in suite))
    return suite


def load_suite(path, limit=None):
    s = [json.loads(l) for l in open(path)]
    return s[:limit] if limit else s


@torch.no_grad()
def generate(model, tok, prompts, device, max_new_tokens=80, bs=24, max_prompt_tokens=768,
             logits_processor=None):
    tok.padding_side = "left"
    outs = []
    model.eval()
    for s in range(0, len(prompts), bs):
        chunk = prompts[s:s + bs]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_prompt_tokens,
                  add_special_tokens=False)
        # keep the END of long prompts (the speaker header must survive truncation)
        if enc["input_ids"].shape[1] >= max_prompt_tokens:
            enc = tok([tok.decode(tok(p, add_special_tokens=False)["input_ids"][-max_prompt_tokens:]) for p in chunk],
                      return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                               logits_processor=logits_processor,
                               pad_token_id=tok.pad_token_id, use_cache=True)
        for row in g[:, enc["input_ids"].shape[1]:]:
            txt = tok.decode(row, skip_special_tokens=True)
            for st in STOP_STRINGS:
                txt = txt.split(st)[0]
            outs.append(txt.strip())
    model.train()
    return outs


@torch.no_grad()
def coherence_ppl(base, tok, prompts, replies, device, bs=16):
    """Perplexity of each reply under the frozen base model, conditioned on its prompt."""
    tok.padding_side = "right"
    res = []
    for s in range(0, len(prompts), bs):
        P, R = prompts[s:s + bs], replies[s:s + bs]
        ids, masks = [], []
        for p, r in zip(P, R):
            pi = tok(p, add_special_tokens=False)["input_ids"][-512:]
            ri = tok(" " + r if r else " .", add_special_tokens=False)["input_ids"][:120]
            ids.append(pi + ri); masks.append([0] * len(pi) + [1] * len(ri))
        L = max(map(len, ids))
        x = torch.tensor([i + [tok.pad_token_id] * (L - len(i)) for i in ids], device=device)
        m = torch.tensor([k + [0] * (L - len(k)) for k in masks], device=device)
        att = torch.tensor([[1] * len(i) + [0] * (L - len(i)) for i in ids], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = base(input_ids=x, attention_mask=att).logits.float()
        nll = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), x[:, 1:], reduction="none")
        mm = m[:, 1:].float()
        res += torch.exp((nll * mm).sum(1) / mm.sum(1).clamp_min(1)).tolist()
    return res


def _rep3(text):
    w = text.split()
    tri = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return 1 - len(set(tri)) / len(tri) if tri else 0.0


def score(suite, replies, thresholds, coh=None, word_grades=None):
    import langid
    import textstat
    from wordfreq import tokenize
    langid.set_languages(["en", "es", "zh"])
    rows = []
    for k, (p, r) in enumerate(zip(suite, replies)):
        lang = langid.classify(r)[0] if r.strip() else None
        names = set()
        for nm in p["names"] + ([p["addressee"]] if p.get("addressee") else []):
            names |= set(tokenize(nm, lang or "en")) | {nm.lower()}
        le = level_errors(r, lang, p["register"], thresholds, names) if lang else {"rate": None}
        row = {"id": p["id"], "target_lang": p["target_lang"], "lang": lang, "lang_match": float(lang == p["target_lang"]),
               "register": p["register"], "pair": p["pair"], "scenario": p["scenario"], "level_err": le["rate"],
               "above": le.get("above", []), "rep3": _rep3(r), "len_words": len(r.split()), "reply": r}
        if word_grades is not None and lang:
            lc = level_cost(r, lang, p["register"], word_grades, names)
            row.update({k: lc[k] for k in ("est_grade", "hard_cost", "easy_cost", "level_cost")})
        if lang == "en" and len(r.split()) >= 5:
            row["fk"] = textstat.flesch_kincaid_grade(r)
        if lang == "es" and len(r.split()) >= 5:
            textstat.set_lang("es"); row["fh"] = textstat.fernandez_huerta(r); textstat.set_lang("en")
        if coh is not None:
            row["coherence_ppl"] = coh[k]
        rows.append(row)
    return rows


def aggregate(rows):
    def mean(v):
        v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
        return round(sum(v) / len(v), 4) if v else None
    def summ(rs):
        out = {"n": len(rs)}
        for k in ("lang_match", "level_err", "level_cost", "hard_cost", "easy_cost", "est_grade",
                  "rep3", "len_words", "fk", "fh", "coherence_ppl"):
            out[k] = mean([r.get(k) for r in rs])
        if any(r.get("coherence_ppl") for r in rs):     # median is robust to a few blow-ups
            v = sorted(r["coherence_ppl"] for r in rs if r.get("coherence_ppl"))
            out["coherence_ppl_median"] = round(v[len(v) // 2], 3)
        return out
    agg = {"all": summ(rows)}
    for key in ("target_lang", "register", "pair", "scenario"):
        for val in sorted({str(r[key]) for r in rows}):
            agg[f"{key}:{val}"] = summ([r for r in rows if str(r[key]) == val])
    return agg


class GenEvaluator:
    """Holds the suite, thresholds and the frozen base model; call with any model."""
    def __init__(self, suite_path, base_name, tok, device, limit=None, thresholds_path="configs/register_thresholds.json"):
        from transformers import AutoModelForCausalLM
        self.suite = load_suite(suite_path, limit)
        self.th = load_thresholds(thresholds_path)
        self.wg = load_word_grades()
        self.tok, self.device = tok, device
        self.base = AutoModelForCausalLM.from_pretrained(base_name, dtype=torch.bfloat16).to(device).eval()

    def __call__(self, model, return_rows=False):
        from moe_experts.model.moe import set_route_targets
        set_route_targets(model, None)            # never reuse a training batch's routing targets
        prompts = [p["prompt"] for p in self.suite]
        replies = generate(model, self.tok, prompts, self.device)
        coh = coherence_ppl(self.base, self.tok, prompts, replies, self.device)
        rows = score(self.suite, replies, self.th, coh, self.wg)
        agg = aggregate(rows)
        return (agg, rows) if return_rows else agg


def level_sweep(model, tok, suite, device, word_grades, levels=("simple", "intermediate", "advanced")):
    """Comprehension-level control: regenerate every prompt with each requested level in the AI
    header and check that the reply's estimated grade rises with the request.
    Returns per-level means and 'ordered' = share of prompts with grade(simple) < grade(advanced)."""
    import re as _re
    import langid
    import textstat
    from moe_experts.register import level_cost
    langid.set_languages(["en", "es", "zh"])
    per = {lv: [] for lv in levels}
    for lv in levels:
        prompts = [_re.sub(r"level=\w+\]: $", f"level={lv}]: ", p["prompt"]) for p in suite]
        replies = generate(model, tok, prompts, device)
        for p, r in zip(suite, replies):
            lang = langid.classify(r)[0] if r.strip() else None
            lc = level_cost(r, lang, lv, word_grades, set(n.lower() for n in p["names"])) if lang else {}
            fk = textstat.flesch_kincaid_grade(r) if lang == "en" and len(r.split()) >= 5 else None
            per[lv].append({"est_grade": lc.get("est_grade"), "level_cost": lc.get("level_cost"),
                            "fk": fk, "len": len(r), "lang_ok": float(lang == p["target_lang"])})
    def m(v):
        v = [x for x in v if x is not None]
        return round(sum(v) / len(v), 3) if v else None
    out = {lv: {k: m([x[k] for x in per[lv]]) for k in ("est_grade", "level_cost", "fk", "len", "lang_ok")} for lv in levels}
    pairs = [(a["est_grade"], b["est_grade"]) for a, b in zip(per[levels[0]], per[levels[-1]])
             if a["est_grade"] is not None and b["est_grade"] is not None]
    out["ordered_simple_lt_advanced"] = round(sum(a < b for a, b in pairs) / len(pairs), 3) if pairs else None
    out["mean_grade_gap_adv_minus_simple"] = round(sum(b - a for a, b in pairs) / len(pairs), 3) if pairs else None
    return out
