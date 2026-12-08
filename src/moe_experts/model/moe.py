"""Sparse upcycling of a dense decoder (Qwen2-style) into a mixture-of-experts.

Each selected decoder layer's MLP is replaced by an UpcycledMoE: E copies of the
original MLP (lightly perturbed so they can diverge) plus a linear top-k router.

Aux losses (read after each forward with `collect_aux_losses`):
  * load balancing (Switch Transformer):  E * sum_i f_i * P_i
  * router z-loss (ST-MoE):               mean(logsumexp(logits)^2)
  * label supervision (ours, optional):   -log(sum of router prob on the experts
                                          assigned to the token's labels)
Routing can be recorded per token for the specialization / stickiness analyses.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F


class UpcycledMoE(nn.Module):
    def __init__(self, dense_mlp: nn.Module, hidden_size: int, num_experts: int,
                 top_k: int, noise_std: float = 0.0, layer_idx: int = -1):
        super().__init__()
        self.num_experts, self.top_k, self.layer_idx = num_experts, top_k, layer_idx
        self.experts = nn.ModuleList(copy.deepcopy(dense_mlp) for _ in range(num_experts))
        if noise_std > 0:  # break symmetry between the copies
            with torch.no_grad():
                for e in self.experts:
                    for p in e.parameters():
                        p.add_(torch.randn_like(p) * noise_std * p.float().std().to(p.dtype))
        w = next(dense_mlp.parameters())
        self.router = nn.Linear(hidden_size, num_experts, bias=False, device=w.device, dtype=torch.float32)
        nn.init.normal_(self.router.weight, std=0.02)
        # per-forward state
        self.route_target = None   # (B, T, E) bool union mask, or {axis: mask}; set by set_route_targets
        self.route_weights: dict[str, float] = {}
        self.record = False
        self.last_topk: torch.Tensor | None = None     # (B, T, k) int16 when recording
        self.aux: dict[str, torch.Tensor] = {}
        self.logit_bias: torch.Tensor | None = None  # (E,) inference-time intervention (steer/knock out)
        self.bias_decode_only = False   # apply logit_bias only to single-token (generation) steps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, H = x.shape
        flat = x.reshape(-1, H)
        logits = F.linear(flat.float(), self.router.weight.float())  # (N, E), fp32 router
        if self.logit_bias is not None and not (self.bias_decode_only and T > 1):
            # (E,) for every token, (B, T, E) per token, or (B, 1, E) per sequence at decode steps
            lb = self.logit_bias.to(logits.device)
            logits = logits + (lb.reshape(-1, lb.shape[-1]) if lb.dim() == 3 else lb)
        probs = logits.softmax(-1)
        top_p, top_i = probs.topk(self.top_k, dim=-1)            # (N, k)
        top_p = top_p / top_p.sum(-1, keepdim=True)

        # dispatch: sort the N*k (token, expert) assignments by expert, one host sync per layer
        # (the per-expert .nonzero() loop it replaces synced E times per layer and was ~2.5x slower)
        k = self.top_k
        flat_e = top_i.reshape(-1)                                # (N*k,)
        order = torch.argsort(flat_e, stable=True)
        tok_idx = order // k                                      # token of each sorted assignment
        w = top_p.reshape(-1)[order]
        counts = torch.bincount(flat_e, minlength=self.num_experts).tolist()
        xs = flat.index_select(0, tok_idx).split(counts)
        ys = [self.experts[e](xs[e]) if counts[e] else xs[e] for e in range(self.num_experts)]
        y = torch.cat(ys) * w[:, None].to(ys[0].dtype)
        out = torch.zeros_like(flat)
        out.index_add_(0, tok_idx, y.to(out.dtype))               # autocast-safe

        # aux losses
        E = self.num_experts
        frac = F.one_hot(top_i, E).float().sum(1).mean(0) / self.top_k   # f_i
        self.aux = {
            "balance": E * (frac * probs.mean(0)).sum(),
            "zloss": torch.logsumexp(logits, -1).pow(2).mean(),
        }
        if isinstance(self.route_target, dict):
            # per-axis supervision: every labeled axis must get router mass on ITS experts
            # (the union form below can be satisfied by the language experts alone)
            terms = []
            for axis, tgt in self.route_target.items():
                tgt = tgt.reshape(-1, E).to(probs.device)
                has = tgt.any(-1)
                if has.any():
                    mass = (probs * tgt.float()).sum(-1).clamp_min(1e-9)
                    terms.append(self.route_weights.get(axis, 1.0) * -(mass[has].log()).mean())
            if terms:
                self.aux["route_sup"] = torch.stack(terms).sum()
        elif self.route_target is not None:
            tgt = self.route_target.reshape(-1, E).to(probs.device)
            has = tgt.any(-1)
            if has.any():
                mass = (probs * tgt.float()).sum(-1).clamp_min(1e-9)
                self.aux["route_sup"] = -(mass[has].log()).mean()
        if self.record:
            self.last_topk = top_i.reshape(B, T, self.top_k).to(torch.int16).detach().cpu()
        return out.reshape(B, T, H)


def set_logit_bias(model, bias):
    """Add a fixed (E,) bias to every MoE router's logits (None clears it). Inference-only causal tests:
    +b on one expert steers tokens toward it; -inf (use -1e9) knocks an expert out."""
    for m in moe_modules(model):
        b = bias.get(m.layer_idx) if isinstance(bias, dict) else bias   # dict: per-layer bias
        m.logit_bias = None if b is None else torch.as_tensor(b, dtype=torch.float32)


def _decoder_layers(model):
    return model.model.layers  # Qwen2 / Llama style


def upcycle(model, num_experts: int = 8, top_k: int = 2, layers="all",
            noise_std: float = 0.01):
    """Replace MLPs of the chosen layers with UpcycledMoE in place. Returns model."""
    dec = _decoder_layers(model)
    if layers == "all":
        idx = list(range(len(dec)))
    elif isinstance(layers, int):            # every n-th layer, ending at the last one
        idx = list(range(len(dec) - 1, -1, -layers))[::-1]
    else:
        idx = list(layers)
    H = model.config.hidden_size
    for i in idx:
        dec[i].mlp = UpcycledMoE(dec[i].mlp, H, num_experts, top_k, noise_std, layer_idx=i)
    model.config.moe = {"num_experts": num_experts, "top_k": top_k, "layers": idx}
    return model


def moe_modules(model):
    return [m for m in model.modules() if isinstance(m, UpcycledMoE)]


def collect_aux_losses(model) -> dict[str, torch.Tensor]:
    mods = moe_modules(model)
    tot: dict[str, torch.Tensor] = {}
    for m in mods:
        for k, v in m.aux.items():
            tot[k] = tot.get(k, 0) + v
    return {k: v / len(mods) for k, v in tot.items()}


def set_route_targets(model, target, weights: dict | None = None):
    """target: (B, T, E) bool union mask, or {axis: (B, T, E) mask} for per-axis supervision, or None."""
    for m in moe_modules(model):
        m.route_target = target
        if weights is not None:
            m.route_weights = weights


@contextmanager
def record_routing(model):
    """Inside the block, each MoE layer keeps last_topk (B, T, k) after forward."""
    mods = moe_modules(model)
    for m in mods:
        m.record = True
    try:
        yield mods
    finally:
        for m in mods:
            m.record = False


def build_route_target(token_labels: dict[str, torch.Tensor], expert_map: dict[str, dict[int, list[int]]],
                       num_experts: int, per_axis: bool = False):
    """token_labels: axis -> (B, T) long label ids (-1 = unknown).
    expert_map: axis -> {label_id: [expert ids]}. Returns a (B, T, E) bool union mask, or with
    per_axis=True a dict {axis: (B, T, E) mask} (axes with no mapped labels are omitted)."""
    first = next(iter(token_labels.values()))
    masks = {}
    for axis, lab in token_labels.items():
        m = torch.zeros(*first.shape, num_experts, dtype=torch.bool, device=first.device)
        for lid, experts in expert_map.get(axis, {}).items():
            sel = lab == lid
            if sel.any():
                for e in experts:
                    m[..., e] |= sel
        if m.any():
            masks[axis] = m
    if per_axis:
        return masks
    union = torch.zeros(*first.shape, num_experts, dtype=torch.bool, device=first.device)
    for m in masks.values():
        union |= m
    return union


def _flat(mod):
    return torch.cat([p.detach().float().reshape(-1) for p in mod.parameters()])


def expert_reference(model):
    """Snapshot (CPU, bf16) of every expert's weights at init: {layer: (E, P)}."""
    return {m.layer_idx: torch.stack([_flat(e).to(torch.bfloat16).cpu() for e in m.experts]) for m in moe_modules(model)}


@torch.no_grad()
def expert_divergence(model, ref):
    """Mean over MoE layers of
      rel_dist_from_init   ||W_e(t) - W_e(0)|| / ||W_e(0)||      (how far experts moved)
      between_experts      mean_{i<j} ||W_i - W_j|| / ||W(0)||   (how different experts are now)
      update_dissimilarity 1 - mean pairwise cosine of the updates W_e(t) - W_e(0)
                           (0 = all moved the same way; ~1 = unrelated directions)."""
    rel, btw, dis = [], [], []
    for m in moe_modules(model):
        dev = next(m.parameters()).device
        W0 = ref[m.layer_idx].to(dev).float()
        W = torch.stack([_flat(e) for e in m.experts])
        d = W - W0
        n0 = W0.norm(dim=1).mean()
        rel.append((d.norm(dim=1) / W0.norm(dim=1)).mean().item())
        off = ~torch.eye(len(W), dtype=torch.bool, device=dev)
        btw.append((torch.cdist(W, W)[off].mean() / n0).item())
        if d.norm(dim=1).min() > 0:
            u = torch.nn.functional.normalize(d, dim=1)
            dis.append(1 - (u @ u.T)[off].mean().item())
    f = lambda v: sum(v) / len(v) if v else 0.0
    return {"rel_dist_from_init": f(rel), "between_experts": f(btw), "update_dissimilarity": f(dis)}


def build_model(config: dict):
    """Entry point used by train.py. config['model'] keys: name, moe (bool),
    num_experts, top_k, moe_layers, noise_std, dtype."""
    from transformers import AutoModelForCausalLM
    mc = config["model"]
    dtype = getattr(torch, mc.get("dtype", "bfloat16"))
    model = AutoModelForCausalLM.from_pretrained(mc["name"], dtype=dtype)
    if mc.get("moe", False):
        upcycle(model, mc.get("num_experts", 8), mc.get("top_k", 2),
                mc.get("moe_layers", "all"), mc.get("noise_std", 0.01))
    return model
