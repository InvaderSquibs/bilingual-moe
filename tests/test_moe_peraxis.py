import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from moe_experts.model.moe import (upcycle, collect_aux_losses, set_route_targets, record_routing,
                                   build_route_target, moe_modules)


def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    return Qwen2ForCausalLM(cfg).eval()


def test_per_axis_supervision_reaches_every_axis():
    """Union supervision is satisfied by the language expert alone; per-axis must also feed the
    register expert."""
    torch.manual_seed(1)
    x = torch.randint(0, 128, (2, 16))
    lab = {"lang": torch.zeros(2, 16, dtype=torch.long), "register": torch.ones(2, 16, dtype=torch.long)}
    emap = {"lang": {0: [0]}, "register": {1: [3]}}
    m = upcycle(tiny(), num_experts=4, top_k=2, noise_std=0.01)
    tgt = build_route_target(lab, emap, 4, per_axis=True)
    opt = torch.optim.SGD([mm.router.weight for mm in moe_modules(m)], lr=2.0)
    for _ in range(60):
        set_route_targets(m, tgt, {"lang": 1.0, "register": 1.0})
        opt.zero_grad(); m(x); collect_aux_losses(m)["route_sup"].backward(); opt.step()
    set_route_targets(m, None)
    with torch.no_grad(), record_routing(m) as mods:
        m(x)
    sel = torch.cat([mm.last_topk.reshape(-1) for mm in mods])
    assert (sel == 3).float().mean().item() > 0.3
