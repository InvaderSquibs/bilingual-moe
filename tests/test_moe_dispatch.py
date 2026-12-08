import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from moe_experts.model.moe import upcycle, moe_modules


def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    return Qwen2ForCausalLM(cfg).eval()


def test_dispatch_matches_reference_loop():
    m = upcycle(tiny(), num_experts=4, top_k=2, noise_std=0.05)
    mod = moe_modules(m)[0]
    x = torch.randn(3, 11, 32)
    out = mod(x)
    flat = x.reshape(-1, 32)
    probs = torch.nn.functional.linear(flat, mod.router.weight).softmax(-1)
    tp, ti = probs.topk(2, -1); tp = tp / tp.sum(-1, keepdim=True)
    ref = torch.zeros_like(flat)
    for e in range(4):
        tok, slot = (ti == e).nonzero(as_tuple=True)
        if tok.numel():
            ref.index_add_(0, tok, mod.experts[e](flat[tok]) * tp[tok, slot, None])
    assert torch.allclose(out.reshape(-1, 32), ref, atol=1e-5)
