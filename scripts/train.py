#!/usr/bin/env python3
"""Pipeline step 2: python scripts/train.py configs/<run>.yaml [key=value overrides, e.g. training.max_steps=50]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import yaml
from moe_experts.train import train


def set_path(d, dotted, val):
    *head, last = dotted.split(".")
    for h in head:
        d = d.setdefault(h, {})
    d[last] = yaml.safe_load(val)


if __name__ == "__main__":
    cfg = yaml.safe_load(open(sys.argv[1]))
    for ov in sys.argv[2:]:
        k, v = ov.split("=", 1)
        set_path(cfg, k, v)
    train(cfg)
