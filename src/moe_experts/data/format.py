"""Processed-data format, rendering and token labels.

One JSON record per document/conversation (data/processed/{train,val,test}.jsonl):
{
  "id": str, "source": str, "synthetic": bool,
  "scenario": "family" | "clinic" | "none",
  "domain":   "conversation" | "general" | "medical" | "finance" | "paralegal",
  "register": "simple" | "intermediate" | "advanced" | null,
  "turns": [{"speaker": "A", "role": "grandmother", "pref": "es" | null,
             "lang": "en" | "es" | "zh" | "mixed", "text": "..."}]
}
A plain (non-dialogue) text is one turn with speaker "doc" and role "text".
"""
from __future__ import annotations

import torch

AXES = {
    "lang": ["en", "es", "zh"],
    "register": ["simple", "intermediate", "advanced"],
    "domain": ["conversation", "general", "medical", "finance", "paralegal"],
}


def label_id(axis: str, value) -> int:
    vals = AXES[axis]
    return vals.index(value) if value in vals else -1


def turn_header(turn: dict, level: str | None = None) -> str:
    """AI turns name their addressee and, when known, the comprehension level to write at
    (level=simple|intermediate|advanced) — the control signal for reading level."""
    if turn.get("speaker") == "doc":
        return ""
    pref = f" pref={turn['pref']}" if turn.get("pref") else ""
    to = f" to={turn['addressee']}" if turn.get("addressee") else ""
    lvl = f" level={level}" if (level and turn.get("addressee")) else ""
    return f"[speaker={turn['speaker']} role={turn.get('role', 'person')}{pref}{to}{lvl}]: "


def encode_record(rec: dict, tok, max_tokens: int | None = None) -> dict:
    """Tokenize a record. Returns input_ids plus per-token label ids for each axis.
    Header (speaker tag) tokens get language label -1 so they never steer routing."""
    ids, lang, is_header, turn_idx, reg = [], [], [], [], []
    # per-listener levels (H5): AI turns carry the addressee's "level"; only those turns are level-labeled
    mixed = any("level" in t for t in rec["turns"])
    rec_reg = label_id("register", rec.get("register"))
    for t_i, turn in enumerate(rec["turns"]):
        lvl = turn.get("level") if mixed else rec.get("register")
        r_id = label_id("register", turn.get("level")) if mixed else rec_reg
        head = turn_header(turn, None if rec.get("hide_level") else lvl)   # H11: level is a router target only, never input
        if head:
            h = tok(head, add_special_tokens=False)["input_ids"]
            ids += h; lang += [-1] * len(h); is_header += [1] * len(h); turn_idx += [t_i] * len(h); reg += [r_id] * len(h)
        body = tok(turn["text"].strip() + "\n", add_special_tokens=False)["input_ids"]
        ids += body; lang += [label_id("lang", turn.get("lang"))] * len(body)
        is_header += [0] * len(body); turn_idx += [t_i] * len(body); reg += [r_id] * len(body)
    if tok.eos_token_id is not None:
        ids.append(tok.eos_token_id); lang.append(-1); is_header.append(1); turn_idx.append(turn_idx[-1] if turn_idx else 0)
        reg.append(reg[-1] if (mixed and reg) else rec_reg)
    n = len(ids)
    dom = [label_id("domain", rec.get("domain"))] * n
    out = {"input_ids": ids, "lang": lang, "register": reg, "domain": dom,
           "is_header": is_header, "turn": turn_idx}
    if max_tokens:
        out = {k: v[:max_tokens] for k, v in out.items()}
    return out


def windows(enc: dict, seq_len: int, stride: int | None = None):
    """Split an encoded record into training windows of at most seq_len tokens."""
    stride = stride or seq_len
    n = len(enc["input_ids"])
    for s in range(0, max(n - 1, 1), stride):
        w = {k: v[s:s + seq_len] for k, v in enc.items()}
        if len(w["input_ids"]) >= 8:
            yield w


def collate(batch: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    L = max(len(b["input_ids"]) for b in batch)
    out = {}
    for k in batch[0]:
        fill = pad_id if k == "input_ids" else -1
        out[k] = torch.tensor([b[k] + [fill] * (L - len(b[k])) for b in batch], dtype=torch.long)
    out["attention_mask"] = (torch.arange(L)[None, :] < torch.tensor([len(b["input_ids"]) for b in batch])[:, None]).long()
    labels = out["input_ids"].clone()
    labels[out["attention_mask"] == 0] = -100
    out["labels"] = labels
    return out
