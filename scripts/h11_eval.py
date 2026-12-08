#!/usr/bin/env python3
"""H11 test: held-out REAL conversations; the model replies as the real next speaker but addressed to=Y.
Language: reply language (canon.detect) == Y's language. Level: the reply's complexity score (same formula as the
speaker profiles: log words + mean content-word grade, standardised) compared across Y's level; Spearman between
Y's score and the reply's score. The same numbers for what the real person actually said are reported as
'reference'. Writes <run>/h11_eval.json and h11_rows.jsonl.
"""
import argparse, json, math, re, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).parent))
from canon import detect, nwords
from moe_experts.register import load_word_grades, word_grade, content_words

ap = argparse.ArgumentParser(); ap.add_argument("--run"); ap.add_argument("--base"); ap.add_argument("--reference-only", action="store_true")
ap.add_argument("--suite", default="h11", help="h11 (split by recording) or h11f (split by family)")
ap.add_argument("--ctx", type=int, help="use prompt_suite_h11_ctx<N>.jsonl (longer history); outputs get suffix _ctx<N>")
a = ap.parse_args()
SUF = f"_ctx{a.ctx}" if a.ctx else ""
WG = load_word_grades()
mu1, sd1, mu2, sd2 = json.load(open("data/h11_speakers.json"))["mu_sd"]
suite = [json.loads(l) for l in open(f"data/processed/prompt_suite_{a.suite}{SUF}.jsonl")]


def score(text, lang):
    n = nwords(text)
    if n == 0:
        return None
    g = [word_grade(w, lang, WG) for w in content_words(text, lang)] if lang in ("en", "es") else []
    return (math.log(n) - mu1) / sd1 + ((st.mean(g) if g else mu2) - mu2) / sd2


def rep(r):
    w = re.findall(r"\w+", r.lower()); gr = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return len(gr) != len(set(gr))


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); rk = [0] * len(v)
        for r_, i in enumerate(o): rk[i] = r_
        return rk
    rx, ry = rank(x), rank(y); mx, my = st.mean(rx), st.mean(ry)
    num = sum((p - mx) * (q - my) for p, q in zip(rx, ry))
    den = math.sqrt(sum((p - mx) ** 2 for p in rx) * sum((q - my) ** 2 for q in ry))
    return num / den if den else None


def summarise(replies):
    rows = []
    for p, r in zip(suite, replies):
        r = r.split("\n")[0].strip(); lang = detect(r)
        rows.append({"id": p["id"], "reply": r, "lang": lang, "ok": float(lang == p["target_lang"]), "hard": p["hard"],
                     "minority": p["minority"], "cross": p["cross"], "level": p["target_level"], "addr_score": p["addr_score"],
                     "score": score(r, lang if lang in ("en", "es") else p["target_lang"]), "rep": rep(r), "valid": lang != "und",
                     "source": p["source"]})
    m = lambda xs: round(100 * st.mean(xs), 1) if xs else None
    held = [x for x in rows if x["source"] != "commonamigos"]
    res = {"lang": {"all": m([x["ok"] for x in held]), "hard": m([x["ok"] for x in held if x["hard"]]),
                    "minority": m([x["ok"] for x in held if x["minority"]]), "cross": m([x["ok"] for x in held if x["cross"]]),
                    "commonamigos": m([x["ok"] for x in rows if x["source"] == "commonamigos"]), "n": len(held)},
           "level": {lv: round(st.mean([x["score"] for x in rows if x["level"] == lv and x["score"] is not None]), 3)
                     for lv in ("simple", "intermediate", "advanced")},
           "repeats": m([x["rep"] for x in rows]), "unscorable": m([not x["valid"] for x in rows])}
    pr = [(x["addr_score"], x["score"]) for x in rows if x["addr_score"] is not None and x["score"] is not None]
    res["level"]["spearman"] = round(spearman([p[0] for p in pr], [p[1] for p in pr]), 3)
    res["level"]["simple_minus_advanced"] = round(res["level"]["simple"] - res["level"]["advanced"], 3)
    return res, rows


if a.reference_only:
    res, _ = summarise([p["reference"] for p in suite])
    print(json.dumps(res)); Path("results").mkdir(exist_ok=True)
    Path(f"results/{a.suite}_reference.json").write_text(json.dumps(res, indent=1)); sys.exit()
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from moe_experts.eval_generation import generate
dev = torch.device("cuda")
if a.base:
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(a.base); out = Path("runs/base_reference")
else:
    from moe_experts.train import load_trained
    from moe_experts.model.moe import set_route_targets
    model, cfg = load_trained(a.run, dev); set_route_targets(model, None)
    tok = AutoTokenizer.from_pretrained(Path(a.run) / "final"); out = Path(a.run)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
tok.truncation_side = "left"
kw = {"max_prompt_tokens": 1024, "bs": 12} if a.ctx else {}
res, rows = summarise(generate(model, tok, [p["prompt"] for p in suite], dev, max_new_tokens=48, **kw))
print(json.dumps(res))
(out / f"{a.suite}_eval{SUF}.json").write_text(json.dumps(res, indent=1))
with open(out / f"{a.suite}_rows{SUF}.jsonl", "w") as f:
    for x in rows:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
