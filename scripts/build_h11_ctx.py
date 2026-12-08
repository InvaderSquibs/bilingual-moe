#!/usr/bin/env python3
"""Same H11 test prompts (same reply points, same targets), but with up to N turns of history instead of 12.
Usage: build_h11_ctx.py 30  ->  data/processed/prompt_suite_h11_ctx30.jsonl (plus history-length stats)."""
import json, sys, statistics as st
from pathlib import Path
sys.path.insert(0, "scripts")
from canon import canon_record

N = int(sys.argv[1])
suite = [json.loads(l) for l in open("data/processed/prompt_suite_h11.jsonl")]
need = {p["id"].rsplit("@", 1)[0] for p in suite}
conv = {}
for l in open("data/real/real_corpus.jsonl"):
    r = json.loads(l)
    if r["id"] in need:
        conv[r["id"]] = canon_record(r)
out, lens = [], []
for p in suite:
    cid, i = p["id"].rsplit("@", 1); i = int(i); turns = conv[cid]["turns"]
    ctx = turns[max(0, i - N):i]
    x_spk, y_spk = turns[i]["speaker"], turns[i - 1]["speaker"]
    order = []
    for s in [t["speaker"] for t in ctx] + [x_spk, y_spk]:
        if s not in order:
            order.append(s)
    ren = {s: f"Person {chr(65 + j)}" if j < 26 else f"Person Z{j}" for j, s in enumerate(order)}
    prompt = "".join(f"[speaker={ren[t['speaker']]} role=person]: {t['text']}\n" for t in ctx)
    prompt += f"[speaker={ren[x_spk]} role=person to={ren[y_spk]}]: "
    out.append(dict(p, prompt=prompt, ctx_turns=len(ctx))); lens.append(len(ctx))
Path(f"data/processed/prompt_suite_h11_ctx{N}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
print(f"ctx{N}: {len(out)} prompts; history turns mean {st.mean(lens):.1f}, median {st.median(lens)}, "
      f"share with more than 12 turns {sum(l > 12 for l in lens) / len(lens):.1%}")
