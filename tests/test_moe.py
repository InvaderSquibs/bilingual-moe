import copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from moe_experts.model.moe import (upcycle, collect_aux_losses, set_route_targets,
                                   record_routing, build_route_target, moe_modules)


def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    return Qwen2ForCausalLM(cfg).eval()


def test_upcycle_is_function_preserving():
    dense = tiny(); moe = upcycle(copy.deepcopy(dense), num_experts=4, top_k=2, noise_std=0.0)
    x = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        a, b = dense(x).logits, moe(x).logits
    assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()


def test_layers_every_n():
    m = upcycle(tiny(), 4, 2, layers=2)
    assert [mm.layer_idx for mm in moe_modules(m)] == [1, 3]


def test_train_step_aux_and_supervision():
    m = upcycle(tiny(), num_experts=4, top_k=2, noise_std=0.01).train()
    x = torch.randint(0, 128, (2, 16))
    lab = {"lang": torch.tensor([[0]*16, [1]*16])}
    tgt = build_route_target(lab, {"lang": {0: [0, 1], 1: [2, 3]}}, 4)
    assert tgt.shape == (2, 16, 4) and tgt[0, 0].tolist() == [True, True, False, False]
    set_route_targets(m, tgt)
    out = m(x, labels=x)
    aux = collect_aux_losses(m)
    assert set(aux) == {"balance", "zloss", "route_sup"}
    loss = out.loss + 0.01 * aux["balance"] + 1e-3 * aux["zloss"] + 0.1 * aux["route_sup"]
    loss.backward()
    r = moe_modules(m)[0].router.weight
    assert r.grad is not None and torch.isfinite(r.grad).all() and r.grad.abs().sum() > 0
    opt = torch.optim.SGD([mm.router.weight for mm in moe_modules(m)], lr=1.0)
    first = None
    for _ in range(20):
        opt.zero_grad(); m(x); l = collect_aux_losses(m)["route_sup"]; l.backward(); opt.step()
        first = first if first is not None else l.item()
    assert l.item() < first


def test_record_routing():
    m = upcycle(tiny(), 4, 2)
    x = torch.randint(0, 128, (2, 16))
    with torch.no_grad(), record_routing(m) as mods:
        m(x)
    assert mods[0].last_topk.shape == (2, 16, 2)
    assert not mods[0].record
