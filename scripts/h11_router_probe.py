#!/usr/bin/env python3
"""Does the router detect a person's level from how they speak? On the H11 test prompts (held-out real
conversations, Person A/B labels, no hints), count how often experts 3/4/5 (trained toward simple /
intermediate / advanced speech in moe_level) are chosen on the ADDRESSEE's own turn tokens, across all MoE
layers. Vote = the most-used of the three. Compared with the addressee's measured level (from their own words)
and with child vs adult (CHILDES target child). Control: the same count on a model whose experts 3-5 were never
supervised (moe_lang). Writes results/h11_router_probe_<run>.json.
"""
import argparse, json, re, statistics as st, sys
from pathlib import Path
Path("results").mkdir(exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from transformers import AutoTokenizer
from moe_experts.train import load_trained
from moe_experts.model.moe import set_route_targets, record_routing

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()
dev = torch.device("cuda")
model, cfg = load_trained(a.run, dev); set_route_targets(model, None)
tok = AutoTokenizer.from_pretrained(Path(a.run) / "final"); tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
suite = [p for p in map(json.loads, open("data/processed/prompt_suite_h11.jsonl")) if p["target_level"]]
rows = []
for i in range(0, len(suite), a.batch):
    chunk = suite[i:i + a.batch]
    prompts = [p["prompt"] for p in chunk]
    who = [re.search(r"to=(Person \w+)\]: $", p).group(1) for p in prompts]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False, return_offsets_mapping=True,
              truncation=True, max_length=1024)
    offs = enc.pop("offset_mapping")
    with torch.no_grad(), record_routing(model) as ms, torch.autocast("cuda", dtype=torch.bfloat16):
        model(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev))
    tk = torch.stack([m.last_topk.long() for m in ms])                 # (L, B, T, k)
    for b, (p, w) in enumerate(zip(chunk, who)):
        spans = [(m.start(1), m.end(1)) for m in re.finditer(rf"\[speaker={re.escape(w)} role=person\]: ([^\n]*)", p["prompt"])]
        sel = torch.tensor([any(s <= o[0] < e for s, e in spans) and o[1] > o[0] for o in offs[b].tolist()])
        if not sel.any():
            continue
        x = tk[:, b][:, sel]
        c = [int((x == e).sum()) for e in (3, 4, 5)]
        if sum(c) == 0:
            continue
        rows.append({"level": p["target_level"], "child": p["addr_role"] == "child", "counts": c,
                     "vote": ("simple", "intermediate", "advanced")[max(range(3), key=lambda j: c[j])],
                     "simple_share": c[0] / sum(c), "adv_minus_simple": (c[2] - c[0]) / sum(c)})


def auc(pos, neg):
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 3)


res = {"n": len(rows),
       "vote_matches_level": round(100 * st.mean(r["vote"] == r["level"] for r in rows), 1),
       "vote_share": {v: round(100 * st.mean(r["vote"] == v for r in rows), 1) for v in ("simple", "intermediate", "advanced")},
       "auc_simple_vs_advanced": auc([r["adv_minus_simple"] for r in rows if r["level"] == "advanced"],
                                     [r["adv_minus_simple"] for r in rows if r["level"] == "simple"]),
       "auc_adult_vs_child": auc([r["adv_minus_simple"] for r in rows if not r["child"]],
                                 [r["adv_minus_simple"] for r in rows if r["child"]]),
       "simple_share_by_level": {lv: round(st.mean(r["simple_share"] for r in rows if r["level"] == lv), 3)
                                 for lv in ("simple", "intermediate", "advanced")},
       "simple_share_child_vs_adult": [round(st.mean(r["simple_share"] for r in rows if r["child"]), 3),
                                       round(st.mean(r["simple_share"] for r in rows if not r["child"]), 3)]}
print(json.dumps(res))
Path(f"results/h11_router_probe_{Path(a.run).name}.json").write_text(json.dumps(res, indent=1))
