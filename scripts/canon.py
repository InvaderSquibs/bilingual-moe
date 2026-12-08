#!/usr/bin/env python3
"""One canonical conversation format for every corpus (real and synthetic, train and test).

  * chat_clean(text)  - real transcripts only: removes CHAT transcription markup that survived normalize_real.py
                        (retracing <...>, overlap/continuation markers +< +" +, ++, lengthening "no:", (be)cause,
                        intonation arrows) and collapses retraced repeats ("la cola la cola" -> "la cola").
  * surface(text)     - everyone: one space, no space before punctuation, sentence-initial capital (after ¿/¡ too),
                        terminal punctuation.
  * canon_record(rec) - real records: chat_clean + surface every turn; merge back-to-back turns of one speaker
                        (up to 40 words, never across a confident language change); re-detect each turn's language
                        (word-frequency vote: en / es / mixed / und; und is never a scoring target);
                        recompute pref; speaker codes -> Person A/B/...; roles -> the synthetic role vocabulary.
                        Synthetic records: surface() only (labels were controlled at generation).
"""
import re
from collections import Counter, defaultdict

from functools import lru_cache
from wordfreq import zipf_frequency

GAP = 1.0          # a word votes for a language when its Zipf frequency there is >= 1.0 higher (10x more common)

MAX_MERGE_WORDS = 40
CONF = 0.90
ROLE_MAP = {"mother": "mother", "father": "father", "grandmother": "grandmother", "grandfather": "grandfather",
            "aunt": "aunt", "uncle": "uncle", "target child": "child", "child": "child", "boy": "child",
            "girl": "child", "sibling": "child", "brother": "child", "sister": "child", "cousin": "child",
            "teenager": "teenager", "adolescent": "teenager"}


def _dedupe_repeats(words):
    """Collapse immediately repeated n-grams (n = 6..1): CHAT retracing leaves 'y las patas y las patas'."""
    changed = True
    while changed:
        changed = False
        for n in range(min(6, len(words) // 2), 0, -1):
            i = 0
            while i + 2 * n <= len(words):
                a = [w.lower().strip(".,?!") for w in words[i:i + n]]
                b = [w.lower().strip(".,?!") for w in words[i + n:i + 2 * n]]
                if a == b and any(re.search(r"\w", w) for w in a):
                    del words[i:i + n]; changed = True
                else:
                    i += 1
    return words


def chat_clean(text):
    t = text
    t = re.sub(r"\+[<\"^,/.!?+]*", " ", t)                 # +< +" +, ++ +^ +/. +..? ...
    t = re.sub(r"[‡„↫⌈⌉⌊⌋≠↑↓∙→↗↘≋∬Ϋ∲§∾↻∮⇗⇘∆∇°▔▁☺♋Ϋ]", " ", t)
    t = t.replace("<", " ").replace(">", " ")
    t = re.sub(r"(\w)\((\w+)\)", r"\1\2", t)                # (be)cause -> because, nothin(g) -> nothing
    t = re.sub(r"\((\w+)\)(\w)", r"\1\2", t)
    t = re.sub(r"[()]", " ", t)
    t = re.sub(r"(\w):+(?=\W|$)", r"\1", t)                 # lengthening: no: -> no
    t = re.sub(r"(\w):(\w)", r"\1\2", t)                    # mi:ra -> mira
    t = re.sub(r"\b(xxx|yyy|www)\b", " ", t)
    t = re.sub(r"(?<!\w)[&@]\S*", " ", t)
    words = _dedupe_repeats(t.split())
    return " ".join(words)


def surface(text):
    t = re.sub(r"\s+", " ", text).strip()
    t = re.sub(r"\s+([.,?!;:…])", r"\1", t)
    t = re.sub(r"([¿¡])\s+", r"\1", t)
    t = re.sub(r"^[\s.,;:!?-]+(?=[^\s.,;:!?-])", "", t)    # leading stray punctuation
    t = re.sub(r"([.?!]){2,}", r"\1", t) if "..." not in t else t
    m = re.search(r"[A-Za-zÀ-ÿñÑ]", t)
    if m:
        t = t[:m.start()] + t[m.start()].upper() + t[m.start() + 1:]
    if t and not re.search(r"[.?!…\"'»)。？！」”]$", t):
        t += "?" if t.startswith("¿") else "!" if t.startswith("¡") else "."
    return t


def nwords(t):
    return len([w for w in t.split() if re.search(r"\w", w)])


@lru_cache(maxsize=200000)
def _vote(w):
    if re.search(r"[ñáéíóúü¿¡]", w):
        return "es"
    fe, fs = zipf_frequency(w, "en"), zipf_frequency(w, "es")
    return "en" if fe - fs >= GAP else "es" if fs - fe >= GAP else None


def votes(text):
    c = Counter()
    for w in re.findall(r"[a-záéíóúüñ']+|[¿¡]", text.lower()):
        v = _vote(w)
        if v:
            c[v] += 1
    return c


def detect(text, prior=None):
    """en / es / mixed / und from a per-word frequency vote (wordfreq). Function words shared by both
    languages ('no', 'a', 'me') abstain. mixed = both languages with >= 2 votes and the smaller >= 1/3 of votes.
    und = no votes or a tie. Same detector labels the corpus and scores model replies."""
    c = votes(text); en, es = c["en"], c["es"]
    if min(en, es) >= 2 and min(en, es) / (en + es) >= 1 / 3:
        return "mixed"
    if en == es:
        return "und"
    return "en" if en > es else "es"


def _letter(j):
    return f"Person {chr(65 + j)}" if j < 26 else f"Person Z{j}"


def canon_turns_real(turns):
    # 1. clean text, drop turns that end up empty
    pieces = []
    for t in turns:
        txt = surface(chat_clean(t["text"]))
        if nwords(txt) == 0:
            continue
        pieces.append({"speaker": t["speaker"], "role": t.get("role") or "person", "prior": t.get("lang"),
                       "text": txt, "lang": detect(txt, t.get("lang"))})
    # 2. merge back-to-back turns of one speaker unless two confident, different languages meet
    merged = []
    for p in pieces:
        last = merged[-1] if merged else None
        if (last and last["speaker"] == p["speaker"]
                and nwords(last["text"]) + nwords(p["text"]) <= MAX_MERGE_WORDS
                and not ({last["lang"], p["lang"]} <= {"en", "es"} and last["lang"] != p["lang"])):
            last["text"] = last["text"] + " " + p["text"]
            prior = "mixed" if "mixed" in (last["prior"], p["prior"]) else last["prior"]
            last["prior"] = prior
            last["lang"] = detect(last["text"], prior)
        else:
            merged.append(dict(p))
    # 3. pref = majority language of the speaker's own confident turns (>= 3 of them)
    c = defaultdict(Counter)
    for t in merged:
        if t["lang"] in ("en", "es"):
            c[t["speaker"]][t["lang"]] += 1
    pref = {}
    for s, cc in c.items():
        if sum(cc.values()) >= 3:
            (l1, n1), *rest = cc.most_common()
            pref[s] = l1 if not rest or n1 > rest[0][1] else None
    # 4. neutral speaker labels, synthetic role vocabulary
    order = []
    for t in merged:
        if t["speaker"] not in order:
            order.append(t["speaker"])
    ren = {s: _letter(j) for j, s in enumerate(order)}
    return [{"speaker": ren[t["speaker"]], "role": ROLE_MAP.get(t["role"].lower(), "person"), "lang": t["lang"],
             "text": t["text"], "pref": pref.get(t["speaker"])} for t in merged]


def canon_record(rec):
    if rec.get("synthetic"):
        return dict(rec, turns=[dict(t, text=surface(t["text"])) for t in rec["turns"]], canon=True)
    turns = canon_turns_real(rec["turns"])
    return dict(rec, turns=turns, canon=True, n_words=sum(nwords(t["text"]) for t in turns))
