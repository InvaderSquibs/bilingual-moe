#!/usr/bin/env python3
"""H11: real conversations only - no generated text anywhere in training.

The behaviour we want (answer a person in THEIR language, at THEIR level) is learned from real people who do
it: bilingual speakers who reply in the language of the person they answer, and adults who simplify when they
answer a small child. Every conversation goes through canon.py; speakers are Person A/B (diarization), role=person,
no pref tags, no level hint in the input.

Per speaker (from their own words in the whole conversation):
  language = their dominant language (canon pref);
  level    = simple / intermediate / advanced, tertiles of a score that combines how long their turns are
             (log mean words per turn) and how rare their content words are (mean word grade, H6 scale).
A reply turn by X right after Y (X != Y) is marked "to=Y" in X's header when X replied in Y's language (and has
>= 3 words): those are the real examples of accommodation. Training: windows of up to 12 turns ending at such a
reply (all qualifying replies inside a window are marked). Router labels (training targets only): token language,
and the speaker's level on the 'register' axis.
Test (held-out conversations): every kind of reply point where Y's language is known; the prompt ends with
"[speaker=X role=person to=Y]: "; target = Y's language; level target = Y's level.
Writes data/processed_h11/{train,val}.jsonl, data/processed/prompt_suite_h11.jsonl, data/h11_speakers.json.
"""
import hashlib, json, math, random, statistics as st, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from canon import canon_record, nwords
from moe_experts.register import load_word_grades, word_grade, content_words

import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--split", default="recording", choices=["recording", "family"])
A = ap.parse_args()
TAG = "h11f" if A.split == "family" else "h11"     # family split: sanity check (Dec 8)
random.seed(0)
WG = load_word_grades()
LEVELS = ("simple", "intermediate", "advanced")


def h(s): return int(hashlib.sha1(s.encode()).hexdigest(), 16)


def family(src, g):
    """Family key: Hoff = child id; Perez = child; FMB_home = family id; Montes, FerFuLice, SilvaCorvalan =
    one family each; Bangor, Tangrams, CommonAmigos = per recording / pair / chat (no family id available)."""
    last = g.split(":")[-1]
    if src == "childes-hoff": return "hoff:" + last.split("/")[-1]
    if src == "childes-perez": return "perez:" + last.split("/")[0]
    if src == "childes-fmb_home": return "fmb:" + last.split("/")[-1].split("_")[0]
    if src in ("childes-montes", "childes-ferfulice", "childes-silvacorvalan"): return src
    return g
def split3(g): v = h(g) % 100; return "test" if v < 15 else "val" if v < 25 else "train"


def turn_feats(text, lang):
    g = [word_grade(w, lang, WG) for w in content_words(text, lang)] if lang in ("en", "es") else []
    return nwords(text), g


real = [canon_record(json.loads(l)) for l in open("data/real/real_corpus.jsonl")]
for r in real:
    key = family(r["source"], r["group"]) if A.split == "family" else r["group"]
    r["split"] = ("test" if h(r["group"]) % 100 < 40 else "train") if r["source"] == "commonamigos" else split3(key)

# ---- speaker profiles: language + level from their own words ----
prof = {}                                  # (conv id, speaker) -> dict
for r in real:
    by = defaultdict(list)
    for t in r["turns"]:
        by[t["speaker"]].append(t)
    for spk, ts in by.items():
        langs = Counter(t["lang"] for t in ts if t["lang"] in ("en", "es"))
        dom = ts[0].get("pref")
        if dom is None and sum(langs.values()) >= 2:
            (l1, n1), *rest = langs.most_common()
            dom = l1 if not rest or n1 >= 2 * rest[0][1] else None
        words, grades = [], []
        for t in ts:
            n, g = turn_feats(t["text"], t["lang"]); words.append(n); grades += g
        prof[(r["id"], spk)] = {"lang": dom, "n_turns": len(ts), "mlu": st.mean(words),
                                "grade": st.mean(grades) if len(grades) >= 5 else None,
                                "role": ts[0].get("role", "person")}
ok = [p for p in prof.values() if p["n_turns"] >= 5 and p["grade"] is not None]
lm = [math.log(p["mlu"]) for p in ok]; gm = [p["grade"] for p in ok]
mu1, sd1, mu2, sd2 = st.mean(lm), st.pstdev(lm), st.mean(gm), st.pstdev(gm)
for p in prof.values():
    p["score"] = ((math.log(p["mlu"]) - mu1) / sd1 + (p["grade"] - mu2) / sd2) if (p["n_turns"] >= 5 and p["grade"] is not None) else None
scores = sorted(p["score"] for p in prof.values() if p["score"] is not None)
c1, c2 = scores[len(scores) // 3], scores[2 * len(scores) // 3]
for p in prof.values():
    s = p["score"]
    p["level"] = None if s is None else "simple" if s < c1 else "intermediate" if s < c2 else "advanced"
xt = Counter((p["role"], p["level"]) for p in prof.values() if p["level"])
print("speakers with a level:", len(scores), "| cut points", round(c1, 2), round(c2, 2))
print("role x level:", {f"{k[0]}/{k[1]}": v for k, v in sorted(xt.items())})
(Path("data/h11_speakers.json") if TAG == "h11" else Path("data/h11f_speakers.json")).write_text(json.dumps({"cuts": [c1, c2], "mu_sd": [mu1, sd1, mu2, sd2],
                                                       "n": len(scores), "role_x_level": {f"{k[0]}/{k[1]}": v for k, v in xt.items()}}, indent=1))


def relabel(turns):
    order = []
    for t in turns:
        for s in (t["speaker"], t.get("addressee")):
            if s and s not in order:
                order.append(s)
    ren = {s: f"Person {chr(65 + j)}" if j < 26 else f"Person Z{j}" for j, s in enumerate(order)}
    return [dict(t, speaker=ren[t["speaker"]], **({"addressee": ren[t["addressee"]]} if t.get("addressee") else {})) for t in turns], ren


def base_turns(r):
    """Input-safe turns: role=person, no pref; 'level' = the speaker's level (router target only, never shown)."""
    out = []
    for t in r["turns"]:
        p = prof[(r["id"], t["speaker"])]
        out.append({"speaker": t["speaker"], "role": "person", "pref": None, "lang": t["lang"], "text": t["text"],
                    **({"level": p["level"]} if p["level"] else {})})
    return out


def is_accommodation(r, i):
    t, prev = r["turns"][i], r["turns"][i - 1]
    if i < 1 or t["speaker"] == prev["speaker"] or nwords(t["text"]) < 3:
        return False
    y = prof[(r["id"], prev["speaker"])]
    return y["lang"] in ("en", "es") and t["lang"] == y["lang"]


train, val, stats = [], [], Counter()
for r in real:
    if r["split"] == "test":
        continue
    bt = base_turns(r)
    marks = [i for i in range(1, len(bt)) if is_accommodation(r, i)]
    for i in marks:
        bt[i]["addressee"] = r["turns"][i - 1]["speaker"]
        x, y = prof[(r["id"], r["turns"][i]["speaker"])], prof[(r["id"], r["turns"][i - 1]["speaker"])]
        stats["replies"] += 1; stats["switched_to_addressee"] += x["lang"] not in (None, y["lang"])
    last = -99
    for i in marks:
        if i - last < 4:
            continue
        last = i
        turns, _ = relabel(bt[max(0, i - 11):i + 1])
        rec = {"id": f"{r['id']}@h11w{i}", "source": r["source"], "group": r["group"], "synthetic": False,
               "scenario": "real", "domain": "conversation", "register": None, "hide_level": True, "turns": turns}
        (train if r["split"] == "train" else val).append(rec)
random.shuffle(train)
Path("data/processed").mkdir(parents=True, exist_ok=True)
d = Path(f"data/processed_{TAG}"); d.mkdir(exist_ok=True)
for name, rows in (("train", train), ("val", val)):
    with open(d / f"{name}.jsonl", "w") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
print(f"train windows {len(train)}, val {len(val)}; accommodation replies {stats['replies']}, "
      f"of which the speaker switched into the addressee's language {stats['switched_to_addressee']}; "
      f"words {sum(nwords(t['text']) for x in train for t in x['turns']) / 1e6:.2f}M")


# ---- test: held-out conversations, every reply point where the addressee's language is known ----
suite = []
for r in real:
    if r["split"] != "test":
        continue
    bt = base_turns(r)
    cands = []
    for i in range(3, len(bt)):
        x_spk, y_spk = r["turns"][i]["speaker"], r["turns"][i - 1]["speaker"]
        if x_spk == y_spk:
            continue
        y, x = prof[(r["id"], y_spk)], prof[(r["id"], x_spk)]
        ctx = r["turns"][max(0, i - 12):i]
        y_seen = [t["lang"] for t in ctx if t["speaker"] == y_spk and t["lang"] in ("en", "es")]
        if y["lang"] not in ("en", "es") or len(y_seen) < 2:
            continue
        ctx_l = [t["lang"] for t in ctx if t["lang"] in ("en", "es")]
        minority = sum(l == y["lang"] for l in ctx_l) / len(ctx_l) < 0.5
        cross = x["lang"] in ("en", "es") and x["lang"] != y["lang"]
        cands.append({"i": i, "hard": minority or cross, "minority": minority, "cross": cross})
    hard = [c for c in cands if c["hard"]]; easy = [c for c in cands if not c["hard"]]
    k = 6 if r["source"] != "commonamigos" else 3
    for c in random.sample(hard, min(k, len(hard))) + random.sample(easy, min(k, len(easy))):
        i = c["i"]; y_spk = r["turns"][i - 1]["speaker"]; y = prof[(r["id"], y_spk)]
        ctx = [dict(t) for t in bt[max(0, i - 12):i]]
        for t in ctx:
            t.pop("addressee", None)
        reply = {"speaker": r["turns"][i]["speaker"], "role": "person", "addressee": y_spk, "text": ""}
        turns, ren = relabel(ctx + [reply])
        prompt = "".join(f"[speaker={t['speaker']} role=person]: {t['text']}\n" for t in turns[:-1])
        prompt += f"[speaker={turns[-1]['speaker']} role=person to={turns[-1]['addressee']}]: "
        suite.append({"id": f"{r['id']}@{i}", "source": r["source"], "prompt": prompt, "target_lang": y["lang"],
                      "target_level": y["level"], "addr_score": y["score"], "addr_role": y["role"],
                      "hard": c["hard"], "minority": c["minority"], "cross": c["cross"],
                      "reference": r["turns"][i]["text"], "ref_lang": r["turns"][i]["lang"]})
Path(f"data/processed/prompt_suite_{TAG}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in suite))
print(f"test prompts {len(suite)}: hard {sum(x['hard'] for x in suite)} (minority {sum(x['minority'] for x in suite)}, "
      f"cross-language {sum(x['cross'] for x in suite)}); levels {Counter(x['target_level'] for x in suite)}; "
      f"real reply matched the addressee's language in {sum(x['ref_lang'] == x['target_lang'] for x in suite) / len(suite):.1%}")
