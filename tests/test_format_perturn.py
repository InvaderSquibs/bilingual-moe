"""Per-listener levels (H5): AI turns with their own "level" get that level in the header and in the
register labels of their tokens; other turns in such a record are unlabeled (-1)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from moe_experts.data.format import encode_record, label_id


class CharTok:
    eos_token_id = 0
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}
    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def test_mixed_levels_per_turn():
    rec = {"register": "mixed", "domain": "medical", "turns": [
        {"speaker": "Ana", "role": "child", "pref": "es", "lang": "es", "text": "hola"},
        {"speaker": "AI", "role": "assistant", "lang": "es", "addressee": "Ana", "level": "simple", "text": "hola Ana"},
        {"speaker": "AI", "role": "assistant", "lang": "en", "addressee": "Dr. Lee", "level": "advanced", "text": "Dr. Lee, note"}]}
    tok = CharTok()
    enc = encode_record(rec, tok)
    text = tok.decode(enc["input_ids"])
    assert "to=Ana level=simple]" in text and "to=Dr. Lee level=advanced]" in text
    by_turn = {}
    for t, r in zip(enc["turn"], enc["register"]):
        by_turn.setdefault(t, set()).add(r)
    assert by_turn[0] == {-1}
    assert by_turn[1] == {label_id("register", "simple")}
    assert by_turn[2] == {label_id("register", "advanced")}


def test_single_level_record_unchanged():
    rec = {"register": "advanced", "domain": "general", "turns": [
        {"speaker": "Ana", "role": "mother", "pref": "es", "lang": "es", "text": "hola"},
        {"speaker": "AI", "role": "assistant", "lang": "es", "addressee": "Ana", "text": "hola Ana"}]}
    enc = encode_record(rec, CharTok())
    assert set(enc["register"]) == {label_id("register", "advanced")}
    assert "to=Ana level=advanced]" in CharTok().decode(enc["input_ids"])
