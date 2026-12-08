"""Register (reading-level) vocabulary rules, shared by evaluation and the training penalty.

A word is "above level" for a target band when its corpus frequency (wordfreq Zipf scale) is
below that band's threshold for the language. Thresholds are calibrated from our graded
reference texts (scripts/calibrate_register.py -> configs/register_thresholds.json):
t[lang][band] = the p-th percentile of word Zipf values in texts labeled with that band, so
~95% (p=5) of the words in genuinely simple text are at or above the simple threshold.
"advanced" has no ceiling. Names, numbers and very short tokens are excluded.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from wordfreq import tokenize, zipf_frequency

BANDS_WITH_CEILING = ("simple", "intermediate")


@lru_cache(maxsize=500_000)
def zipf(word: str, lang: str) -> float:
    return zipf_frequency(word, lang)


def _proper_nouns(text: str) -> set[str]:
    """Capitalized Latin words that are not sentence-initial -> treated as names."""
    out = set()
    for m in re.finditer(r"(?<![.!?¿¡:]\s)(?<!^)\b([A-ZÁÉÍÓÚÑ][\w'-]+)", text):
        out.add(m.group(1).lower())
    return out


def content_words(text: str, lang: str, exclude: set[str] | None = None) -> list[str]:
    ex = set(w.lower() for w in (exclude or set())) | _proper_nouns(text)
    words = []
    for w in tokenize(text, lang):
        if w in ex or any(ch.isdigit() for ch in w):
            continue
        if lang != "zh" and (len(w) < 3 or not re.search(r"[a-záéíóúñü]", w)):
            continue
        if lang == "zh" and not re.search(r"[一-鿿]", w):
            continue
        words.append(w)
    return words


def level_errors(text: str, lang: str, band: str | None, thresholds: dict,
                 exclude: set[str] | None = None) -> dict:
    """Returns {'n_words', 'n_above', 'rate', 'above': [...]} for a reply at a target band."""
    words = content_words(text, lang, exclude)
    if band not in BANDS_WITH_CEILING or lang not in thresholds or not words:
        return {"n_words": len(words), "n_above": 0, "rate": 0.0 if words else None, "above": []}
    t = thresholds[lang][band]
    above = [w for w in words if zipf(w, lang) < t]
    return {"n_words": len(words), "n_above": len(above), "rate": len(above) / len(words), "above": above[:10]}


def load_thresholds(path="configs/register_thresholds.json") -> dict:
    return json.loads(Path(path).read_text())


def hard_token_masks(tok, thresholds: dict, langs=("en", "es", "zh")):
    """Vocabulary masks for the training penalty: token ids that spell a whole word which is above
    level for a band in every language it could belong to. Latin tokens must start a word
    (leading space) and be >= 3 letters; CJK tokens must be all-Han. Subword pieces are never
    penalized (a documented approximation). Returns {band: torch.BoolTensor[vocab]}."""
    import torch
    V = len(tok)
    masks = {b: torch.zeros(V, dtype=torch.bool) for b in BANDS_WITH_CEILING}
    for i in range(V):
        s = tok.decode([i])
        if re.fullmatch(r" [A-Za-záéíóúñü]{3,}", s):
            w = s.strip().lower()
            if w != s.strip():           # capitalized token: likely a name, skip
                continue
            for b in BANDS_WITH_CEILING:
                if all(zipf(w, l) < thresholds[l][b] for l in ("en", "es") if l in thresholds):
                    masks[b][i] = True
        elif re.fullmatch(r"[一-鿿]{2,}", s) and "zh" in thresholds:
            for b in BANDS_WITH_CEILING:
                if zipf(s, "zh") < thresholds["zh"][b]:
                    masks[b][i] = True
    return masks


# ---------------------------------------------------------------- graded (asymmetric) level cost
# Zach's rule: going ABOVE the target level is a heavy error that grows with distance; going
# BELOW is a small error that also grows with distance (target 8: a 9 costs more than a 7; a 1
# costs more than a 7). "Too hard" is judged per word (any word above the target costs); "too
# easy" is judged on the whole reply, because real grade-8 text is still mostly grade-1 words.
TARGET_GRADE = {"simple": 4.0, "intermediate": 8.0, "advanced": 12.0}
ALPHA_UP, BETA_DOWN = 1.0, 0.25          # cost per grade above / below the target


def load_word_grades(path="configs/word_grades.json") -> dict:
    return json.loads(Path(path).read_text())


def word_grade(word: str, lang: str, wg: dict) -> float:
    """Smallest grade G whose Zipf cut the word clears (rarer word -> higher grade)."""
    tab = wg.get(lang) or wg["en"]
    z = zipf(word, lang)
    for g, cut in zip(tab["grades"], tab["zipf_cut"]):
        if z >= cut:
            return float(g)
    return float(tab["grades"][-1] + 1)


def text_grade(words_grades: list[float], q: float = 90) -> float | None:
    """Estimated reading grade of a text = q-th percentile of its content-word grades."""
    if not words_grades:
        return None
    s = sorted(words_grades)
    return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))]


def level_cost(text: str, lang: str, band: str | None, wg: dict, exclude=None,
               alpha=ALPHA_UP, beta=BETA_DOWN) -> dict:
    words = content_words(text, lang, exclude)
    if not words or band not in TARGET_GRADE:
        return {"est_grade": None, "hard_cost": None, "easy_cost": None, "level_cost": None}
    L = TARGET_GRADE[band]
    gs = [word_grade(w, lang, wg) for w in words]
    est = text_grade(gs)
    hard = sum(alpha * max(0.0, g - L) for g in gs) / len(gs)          # per-word, heavy
    easy = beta * max(0.0, L - est)                                     # whole reply, light
    return {"est_grade": est, "hard_cost": hard, "easy_cost": easy, "level_cost": hard + easy,
            "hardest": sorted(zip(gs, words), reverse=True)[:5]}


def token_grade_vector(tok, wg: dict):
    """Grade for every whole-word vocabulary token (NaN for subword pieces / symbols). A Latin
    token that is a word in both en and es gets the MORE lenient (lower) grade."""
    import torch
    V = len(tok)
    g = torch.full((V,), float("nan"))
    for i in range(V):
        s = tok.decode([i])
        if re.fullmatch(r" [a-záéíóúñü]{3,}", s):
            w = s.strip()
            g[i] = min(word_grade(w, "en", wg), word_grade(w, "es", wg))
        elif re.fullmatch(r"[一-鿿]{2,}", s):
            g[i] = word_grade(s, "zh", wg)
    return g


def too_hard_cost_vectors(token_grades, alpha=ALPHA_UP):
    """{band: cost[v] = alpha * max(0, grade_v - target)} (0 for tokens without a grade)."""
    import torch
    out = {}
    for band, L in TARGET_GRADE.items():
        c = (token_grades - L).clamp(min=0) * alpha
        out[band] = torch.nan_to_num(c, nan=0.0)
    return out


def hard_share(text: str, lang: str, wg: dict, exclude=None, min_grade: float = 10.0) -> dict:
    """Vocabulary density: share (and count) of a reply's content words at grade >= min_grade."""
    words = content_words(text, lang, exclude)
    if not words:
        return {"hard_share": None, "hard_words": 0, "n_content": 0}
    gs = [word_grade(w, lang, wg) for w in words]
    k = sum(g >= min_grade for g in gs)
    return {"hard_share": k / len(gs), "hard_words": k, "n_content": len(gs)}


H6_BETA_DOWN, H6_ALPHA_UP, H6_TOL_UP = 1.0, 0.25, 2.0   # flipped asymmetry (Zach, Dec 3)


def too_easy_cost_vectors(token_grades, bands=("intermediate", "advanced"),
                          beta_down=H6_BETA_DOWN, alpha_up=H6_ALPHA_UP, tol_up=H6_TOL_UP):
    """H6 per-word cost, the reverse of H2's asymmetry: heavy for words BELOW the target grade,
    free up to tol_up grades above it, light beyond that:
        cost[v] = beta_down * max(0, L - g_v) + alpha_up * max(0, g_v - (L + tol_up))
    for graded whole-word tokens; NaN elsewhere (the training loss averages over graded tokens only,
    at slots where the reference word is itself substantive; see train.register_easy_penalty)."""
    out = {}
    for band in bands:
        L = TARGET_GRADE[band]
        out[band] = beta_down * (L - token_grades).clamp(min=0) + alpha_up * (token_grades - (L + tol_up)).clamp(min=0)
    return out


def h6_level_cost(text: str, lang: str, band: str, wg: dict, exclude=None,
                  beta_down=H6_BETA_DOWN, alpha_up=H6_ALPHA_UP, tol_up=H6_TOL_UP):
    """Reply-level version of the H6 cost for evaluation: mean per-content-word cost (same formula)."""
    words = content_words(text, lang, exclude)
    if not words or band not in TARGET_GRADE:
        return None
    L = TARGET_GRADE[band]
    gs = [word_grade(w, lang, wg) for w in words]
    return sum(beta_down * max(0.0, L - g) + alpha_up * max(0.0, g - L - tol_up) for g in gs) / len(gs)
