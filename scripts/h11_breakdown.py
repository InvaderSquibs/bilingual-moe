#!/usr/bin/env python3
"""Where does H11 fail? Splits the H11 test by kinds of 'minority':
  local    - the listener's language is < 50% of the last 12 turns (the current 'minority' flag)
  conv     - the listener's language is < 50% of the WHOLE conversation's turns
  lang     - the listener's language itself (Spanish = the less common language in the corpus and for the base model)
  start    - whether the conversation's first 3 en/es turns were mostly in the listener's language
  listener - child (CHILDES target child) vs adult, and the listener's measured level
Real people's own replies are scored the same way ('people'). Usage: h11_breakdown.py run1 run2 ... (seeds pooled
per model name). Prints a table and writes results/h11_breakdown.json.
"""
import glob, json, sys
from collections import defaultdict, Counter
from pathlib import Path
sys.path.insert(0, "scripts")
from canon import canon_record, detect

suite = {p["id"]: p for p in map(json.loads, open("data/processed/prompt_suite_h11.jsonl"))}
need = {i.rsplit("@", 1)[0] for i in suite}
conv = {}
for l in open("data/real/real_corpus.jsonl"):
    r = json.loads(l)
    if r["id"] in need:
        conv[r["id"]] = canon_record(r)
info = {}
for pid, p in suite.items():
    cid, i = pid.rsplit("@", 1); i = int(i); r = conv[cid]
    L = p["target_lang"]
    allL = [t["lang"] for t in r["turns"] if t["lang"] in ("en", "es")]
    first = allL[:3]
    info[pid] = {"local_min": p["minority"], "conv_min": sum(x == L for x in allL) / len(allL) < 0.5,
                 "lang": L, "start_in_listener": sum(x == L for x in first) >= 2,
                 "listener": "child" if p["addr_role"] == "child" else "adult", "level": p["target_level"],
                 "cross": p["cross"], "src": p["source"]}

models = defaultdict(list)
for run in sys.argv[1:]:
    name = Path(run).name.rsplit("_s", 1)[0]
    import os
    for x in map(json.loads, open(Path(run) / f"h11_rows{os.environ.get('H11_SUFFIX', '')}.jsonl")):
        models[name].append((x["id"], x["ok"]))
models["people"] = [(pid, float(detect(p["reference"]) == p["target_lang"])) for pid, p in suite.items()]

cuts = {
    "all": lambda d: True,
    "local minority": lambda d: d["local_min"], "local majority": lambda d: not d["local_min"],
    "conversation minority": lambda d: d["conv_min"], "conversation majority": lambda d: not d["conv_min"],
    "local minority, but conversation majority": lambda d: d["local_min"] and not d["conv_min"],
    "local minority and conversation minority": lambda d: d["local_min"] and d["conv_min"],
    "listener speaks Spanish": lambda d: d["lang"] == "es", "listener speaks English": lambda d: d["lang"] == "en",
    "local minority, listener Spanish": lambda d: d["local_min"] and d["lang"] == "es",
    "local minority, listener English": lambda d: d["local_min"] and d["lang"] == "en",
    "started in listener's language": lambda d: d["start_in_listener"],
    "started in the other language": lambda d: not d["start_in_listener"],
    "conv. minority, started in listener's language": lambda d: d["conv_min"] and d["start_in_listener"],
    "conv. minority, started in the other language": lambda d: d["conv_min"] and not d["start_in_listener"],
    "listener is a child": lambda d: d["listener"] == "child", "listener is an adult": lambda d: d["listener"] == "adult",
    "listener level simple": lambda d: d["level"] == "simple", "listener level advanced": lambda d: d["level"] == "advanced",
}
out = {}
names = list(models)
print(f"{'cut':48s} {'n':>5s} " + " ".join(f"{n[:16]:>16s}" for n in names))
for c, f in cuts.items():
    row = {}
    for n in names:
        xs = [ok for pid, ok in models[n] if info[pid]["src"] != "commonamigos" and f(info[pid])]
        row[n] = round(100 * sum(xs) / len(xs), 1) if xs else None
    k = sum(1 for pid in suite if info[pid]["src"] != "commonamigos" and f(info[pid]))
    out[c] = {"n": k, **row}
    print(f"{c:48s} {k:5d} " + " ".join(f"{(row[n] if row[n] is not None else '-'):>16}" for n in names))
Path("results/h11_breakdown.json").write_text(json.dumps(out, indent=1))
