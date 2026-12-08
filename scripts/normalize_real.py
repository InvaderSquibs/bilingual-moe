#!/usr/bin/env python3
"""Real (human) English-Spanish conversation corpus, kept separate from the synthetic data.

Sources (data/raw/real/ unless noted):
  childes/<Corpus>/**/*.cha     CHILDES BilingBank family recordings (CHAT; TalkBank, CC BY-NC-SA)
  data/raw/real/bangor  Bangor Miami (CHAT; GPL-3.0) - already in the training corpus as 'bangor-miami'
  tangrams/tcc_utterance_osf.csv  Tangrams Codeswitching Corpus (text chat; CC BY 4.0)
  commonamigos/data/*/*_chat.json CommonAmigos human-bot chats (no licence stated: EVALUATION ONLY)
Every record: {id, source, license, group, split, turns:[{speaker, role, lang, text, pref}], stats}.
lang per utterance: en | es | mixed. A speaker's pref = majority of their own en/es utterances (None if < 3).
'speaker_consistent' (per record): >= 2 speakers with different prefs and >= 80% of their en/es
utterances in their own pref - the conversations that match our task (each person keeps to a language).
Split: by group (family / dyad / chat), 15% test; CommonAmigos is test-only.
Writes data/real/real_corpus.jsonl and data/real/stats.json.
"""
import csv, glob, hashlib, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, "scripts")
R = Path("data/raw/real"); OUT = Path("data/real"); OUT.mkdir(exist_ok=True)
L = {"eng": "en", "spa": "es"}


def split_of(group):
    return "test" if int(hashlib.sha1(group.encode()).hexdigest(), 16) % 100 < 15 else "train"


# ---------------- CHAT (CHILDES, Bangor) ----------------
def clean(text):
    text = re.sub(r"\x15[^\x15]*\x15", " ", text)
    text = re.sub(r"\[[^\]]*\]", " ", text)
    toks = []
    for w in text.split():
        if w in {"www", "xxx", "yyy", "+...", "+/.", "+//.", "+/?", "+", "0"} or w.startswith(("&", "0")):
            continue
        toks.append(w)
    return toks


def parse_chat(path):
    lines = open(path, encoding="utf-8", errors="ignore").read().replace("\n\t", " ").splitlines()
    langs, roles, utts = ["eng"], {}, []
    for l in lines:
        if l.startswith("@Languages:"):
            langs = [x.strip() for x in l.split(":", 1)[1].split(",")]
        elif l.startswith("@ID:"):
            f = l.split(":", 1)[1].strip().split("|")
            if len(f) > 7:
                roles[f[2]] = (f[7] or "person").replace("_", " ").lower()
        elif l.startswith("*"):
            m = re.match(r"\*(\w+):\s*(.*)", l)
            if not m:
                continue
            spk, raw = m.group(1), m.group(2)
            pre = re.search(r"\[- (\w+)\]", raw)
            code = pre.group(1) if pre else langs[0]
            if code in ("hun", "mix"):                        # Hoff marks mixed utterances [- hun]
                base = "mixed"
            else:
                base = L.get(code, L.get(langs[0], "en"))
            toks = clean(raw)
            words = [t for t in toks if re.search(r"\w", t)]
            if not words:
                continue
            sw = sum(1 for t in words if "@s" in t)
            if base == "mixed":
                lang = "mixed"
            else:
                lang = ("es" if base == "en" else "en") if sw > len(words) / 2 else ("mixed" if sw else base)
            text = " ".join(re.sub(r"@\w+(:\w+)?", "", t) for t in toks)
            text = re.sub(r"\s+([.,?!])", r"\1", text.replace("_", " ")).strip()   # CHAT compounds: thank_you
            if text:
                utts.append((spk, lang, text))
    return utts, roles


def chat_records(pattern, source, lic, group_fn):
    seen = set()
    for p in sorted(glob.glob(pattern, recursive=True)):
        utts, roles = parse_chat(p)
        h = hashlib.sha1("\n".join(u[2] for u in utts).encode()).hexdigest()
        if len(utts) < 4 or h in seen:
            continue
        seen.add(h)
        yield {"id": f"{source}-{Path(p).stem}-{h[:6]}", "source": source, "license": lic, "group": group_fn(p),
               "turns": [{"speaker": s, "role": roles.get(s, "person"), "lang": lg, "text": t} for s, lg, t in utts]}


# ---------------- Tangrams (text chat) ----------------
def tangrams():
    rows = list(csv.DictReader(open(R / "tangrams/tcc_utterance_osf.csv", encoding="utf-8-sig")))
    by = defaultdict(list)
    for r in rows:
        by[r["dyad_code"]].append(r)
    for dyad, rs in by.items():
        num = lambda v: int(v) if str(v).isdigit() else 10**9
        rs.sort(key=lambda r: (num(r["utterance_order"]), num(r["utterance_no"])))
        turns = []
        for r in rs:
            code = (r["utterance_lang"] or "").upper()
            lang = "en" if code == "E" else "es" if code == "S" else "mixed"
            txt = (r["utterance_original"] or r["utterance"]).strip()
            if txt:
                turns.append({"speaker": r["participant"], "role": r["role"] or "person", "lang": lang, "text": txt})
        yield {"id": f"tangrams-{dyad}", "source": "tangrams", "license": "CC-BY-4.0", "group": f"tangrams:{dyad}",
               "turns": turns}


# ---------------- CommonAmigos (human-bot; evaluation only) ----------------
def commonamigos():
    import langid
    langid.set_languages(["en", "es"])
    for f in sorted(glob.glob(str(R / "commonamigos/data/*/*_chat.json"))):
        for c in json.load(open(f)):
            turns = []
            for e in c["events"]:
                if e.get("action") != "message" or not str(e.get("data", "")).strip():
                    continue
                t = str(e["data"]).strip()
                turns.append({"speaker": f"agent{e['agent']}", "role": "person", "lang": langid.classify(t)[0], "text": t})
            if len(turns) >= 4:
                yield {"id": f"commonamigos-{c['uuid']}", "source": "commonamigos", "license": "unstated; used with citation (Ahn et al. 2020)",
                       "group": f"commonamigos:{c['uuid']}", "turns": turns, "split": "test"}


def finish(rec):
    c = defaultdict(Counter)
    for t in rec["turns"]:
        c[t["speaker"]][t["lang"]] += 1
    pref = {}
    for s, cc in c.items():
        enes = cc["en"] + cc["es"]
        pref[s] = (cc.most_common(1)[0][0] if cc.most_common(1)[0][0] in ("en", "es") else
                   ("en" if cc["en"] >= cc["es"] else "es")) if enes >= 3 else None
    for t in rec["turns"]:
        t["pref"] = pref[t["speaker"]]
    cons = {s: (c[s][pref[s]] / max(1, c[s]["en"] + c[s]["es"])) for s in pref if pref[s]}
    prefs = {pref[s] for s in cons}
    rec["speaker_consistent"] = len(prefs) >= 2 and all(v >= 0.8 for v in cons.values())
    rec["synthetic"] = False; rec["scenario"] = "real"; rec["domain"] = "conversation"; rec["register"] = None
    rec.setdefault("split", split_of(rec["group"]))
    rec["n_words"] = sum(len(t["text"].split()) for t in rec["turns"])
    return rec


def main():
    gens = []
    for corpus_dir in sorted(glob.glob(str(R / "childes/*"))):
        name = Path(corpus_dir).name
        gens.append(chat_records(f"{corpus_dir}/**/*.cha", f"childes-{name.lower()}", "CC-BY-NC-SA-3.0",
                                 lambda p, n=name: f"childes:{n}:{Path(p).parent.name}/{Path(p).stem}"))  # per session
    gens.append(chat_records("data/raw/real/bangor/**/*.cha", "bangor-miami", "GPL-3.0",
                             lambda p: f"bangor:{Path(p).stem}"))
    gens += [tangrams(), commonamigos()]
    stats = defaultdict(lambda: Counter())
    with open(OUT / "real_corpus.jsonl", "w") as fo:
        for g in gens:
            for rec in g:
                rec = finish(rec)
                s = stats[rec["source"]]
                s["records"] += 1; s["turns"] += len(rec["turns"]); s["words"] += rec["n_words"]
                s[f"split_{rec['split']}"] += 1; s["speaker_consistent"] += rec["speaker_consistent"]
                for t in rec["turns"]:
                    s[f"lang_{t['lang']}"] += 1
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    stats = {k: dict(v) for k, v in stats.items()}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    print(f"{'source':24s} records  turns   words  consistent  train/test   en/es/mixed")
    for k, v in sorted(stats.items(), key=lambda x: -x[1]["words"]):
        print(f"{k:24s} {v['records']:6d} {v['turns']:7d} {v['words']:8d} {v.get('speaker_consistent',0):6d}   "
              f"{v.get('split_train',0)}/{v.get('split_test',0)}   {v.get('lang_en',0)}/{v.get('lang_es',0)}/{v.get('lang_mixed',0)}")
    tot = Counter()
    for v in stats.values():
        tot.update(v)
    print(f"{'TOTAL':24s} {tot['records']:6d} {tot['turns']:7d} {tot['words']:8d} {tot['speaker_consistent']:6d}")


if __name__ == "__main__":
    main()
