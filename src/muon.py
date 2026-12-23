# Copyright 2026 ModernBERT authors
# SPDX-License-Identifier: Apache-2.0

"""Muon optimizer for FlexBERT pretraining.

Muon ("MomentUm Orthogonalized by Newton-schulz") is applied to the 2D weight matrices inside the
transformer blocks (attention Wqkv/Wo, MLP Wi/Wo, and the MLM head's dense layer). Everything else
(token embeddings / tied decoder, norms, biases) is updated with StableAdamW, using exactly the same
code path as the `decoupled_stableadamw` baseline, so the only difference between a baseline run and a
Muon run is how the hidden matrices are updated.

Both kinds of parameters live in one torch Optimizer (distinguished by the `use_muon` flag on each
param group) so that Composer's LR schedulers, checkpointing and LR monitor work unchanged.

References:
  - K. Jordan et al., "Muon: An optimizer for hidden layers in neural networks" (2024).
    https://kellerjordan.github.io/posts/muon/
  - J. Liu et al., "Muon is Scalable for LLM Training" (Moonshot AI, 2025). arXiv:2502.16982
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Callable, Iterable, Optional

import torch
from torch import Tensor, nn

from src.optimizer import stableadamw

__all__ = [
    "MuonStableAdamW",
    "assign_param_groups",
    "build_muon_optimizer",
    "orthogonalize",
    "zeropower_via_newtonschulz5",
]

UPDATE_SCALES = ("match_adamw", "spectral", "none")


def zeropower_via_newtonschulz5(G: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Approximately orthogonalize G, i.e. replace its singular values with ~1 (U S V^T -> U V^T).

    Quintic Newton-Schulz iteration from Keller Jordan's reference implementation. The coefficients
    are tuned for speed rather than exact convergence, so the resulting singular values land roughly
    in [0.7, 1.2]; this is fine in practice. Runs in bfloat16 and supports batches of matrices
    (all leading dimensions are treated as batch dimensions).
    """
    assert G.ndim >= 2, f"Expected a matrix (or batch of matrices), got shape {tuple(G.shape)}"
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    # Scale so the spectral norm is at most 1 (Frobenius norm >= spectral norm).
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


def update_scale_factor(mode: str, rows: int, cols: int) -> float:
    """Multiplier applied to an orthogonalized update of shape (rows, cols).

    - "match_adamw": 0.2 * sqrt(max(rows, cols)) (Moonshot). An orthogonalized matrix has RMS
      ~1/sqrt(max(rows, cols)), so this makes the update RMS ~0.2, similar to a typical AdamW update.
      This lets Muon reuse AdamW-scale learning rates and weight decay (e.g. lr ~ 1e-3).
    - "spectral": sqrt(max(1, rows / cols)) (Keller Jordan's original). Typical lr ~ 0.02.
    - "none": no scaling.
    """
    if mode == "match_adamw":
        return 0.2 * math.sqrt(max(rows, cols))
    if mode == "spectral":
        return math.sqrt(max(1.0, rows / cols))
    if mode == "none":
        return 1.0
    raise ValueError(f"Unknown Muon update_scale {mode!r}; expected one of {UPDATE_SCALES}")


def orthogonalize(update: Tensor, num_splits: int = 1, ns_steps: int = 5, scale_mode: str = "match_adamw") -> Tensor:
    """Orthogonalize a 2D update, optionally treating it as `num_splits` stacked blocks along dim 0.

    Splitting is for fused weights: e.g. attention Wqkv has shape (3 * hidden, hidden) with Q, K and V
    stacked along the output dimension, so `num_splits=3` orthogonalizes Q, K and V separately.
    The scale factor is computed from the shape of each block.
    """
    assert update.ndim == 2, f"Muon expects 2D parameters, got shape {tuple(update.shape)}"
    rows, cols = update.shape
    if rows % num_splits != 0:
        raise ValueError(f"Cannot split a ({rows}, {cols}) matrix into {num_splits} blocks along dim 0")
    block_rows = rows // num_splits
    X = update.reshape(num_splits, block_rows, cols)
    O = zeropower_via_newtonschulz5(X, steps=ns_steps).to(update.dtype)
    O = O * update_scale_factor(scale_mode, block_rows, cols)
    return O.reshape(rows, cols)


class MuonStableAdamW(torch.optim.Optimizer):
    """Muon for hidden-layer matrices + StableAdamW for everything else, in a single optimizer.

    Every param group must set `use_muon`. Use `build_muon_optimizer` to construct this from a model
    and config; it sets up the param groups and all hyperparameters.

    Muon group keys: lr, weight_decay, max_lr, momentum, nesterov, ns_steps, update_scale, num_splits.
    Adam group keys: lr, weight_decay, max_lr, beta1, beta2, eps, decouple_lr.

    Weight decay is "fully decoupled" in both kinds of groups (same convention as the
    `decoupled_stableadamw` baseline): each step multiplies weights by (1 - weight_decay * lr / max_lr),
    where max_lr is the peak learning rate. So weight decay follows the LR schedule but its size does
    not depend on the LR value, which makes it possible to sweep lr and weight_decay independently.

    Like the repo's StableAdamW, this exposes `self.grad_norms` (L1 and L2 norm of all gradients) for
    the `log_grad_norm` callback. This assumes DDP (full gradients on every rank), not FSDP.
    """

    MUON_KEYS = ("lr", "weight_decay", "max_lr", "momentum", "nesterov", "ns_steps", "update_scale", "num_splits")
    ADAM_KEYS = ("lr", "weight_decay", "max_lr", "beta1", "beta2", "eps", "decouple_lr")

    def __init__(self, param_groups: Iterable[dict], return_norms: bool = True):
        param_groups = [dict(g) for g in param_groups]
        for group in param_groups:
            if "use_muon" not in group:
                raise ValueError("Every param group passed to MuonStableAdamW must set `use_muon`.")
            group.setdefault("max_lr", group.get("lr"))
            required = self.MUON_KEYS if group["use_muon"] else self.ADAM_KEYS
            missing = [k for k in required if k not in group]
            if missing:
                raise ValueError(f"Param group {group.get('name', '?')!r} is missing keys: {missing}")
            if group["use_muon"]:
                if group["update_scale"] not in UPDATE_SCALES:
                    raise ValueError(f"Unknown update_scale {group['update_scale']!r}")
                for p in group["params"]:
                    if p.ndim != 2:
                        raise ValueError(f"Muon only supports 2D parameters, got shape {tuple(p.shape)}")
            if group["weight_decay"] != 0 and not group["max_lr"]:
                raise ValueError("Fully decoupled weight decay needs a positive max_lr")
        super().__init__(param_groups, defaults={})
        self.return_norms = return_norms
        self.grad_norms: dict[str, Tensor] = {}

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        l1_norms, l2_norms = [], []
        for group in self.param_groups:
            norms = self._muon_step(group) if group["use_muon"] else self._adam_step(group)
            if norms is not None and norms[0] is not None:
                l1_norms.append(norms[0])
                l2_norms.append(norms[1])

        if self.return_norms and l1_norms:
            self.grad_norms["l1_norm"] = torch.stack(l1_norms).sum()
            self.grad_norms["l2_norm"] = torch.stack(l2_norms).square().sum().sqrt()
        return loss

    def _muon_step(self, group: dict) -> Optional[tuple[Tensor, Tensor]]:
        params = [p for p in group["params"] if p.grad is not None]
        if not params:
            return None
        grads = [p.grad for p in params]

        norms = None
        if self.return_norms:
            # Computed before the update below overwrites the gradient buffers.
            l1 = torch.stack(torch._foreach_norm(grads, 1)).sum()
            l2 = torch.stack(torch._foreach_norm(grads, 2)).square().sum().sqrt()
            norms = (l1, l2)

        lr, beta = group["lr"], group["momentum"]
        decay = 1 - group["weight_decay"] * lr / group["max_lr"] if group["weight_decay"] != 0 else None
        for p, g in zip(params, grads):
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            buf = state["momentum_buffer"]
            # EMA momentum; its overall scale doesn't matter because orthogonalization normalizes it.
            buf.lerp_(g, 1 - beta)
            update = g.lerp_(buf, beta) if group["nesterov"] else buf
            update = orthogonalize(update, group["num_splits"], group["ns_steps"], group["update_scale"])
            if decay is not None:
                p.mul_(decay)
            p.add_(update.to(p.dtype), alpha=-lr)
        return norms

    def _adam_step(self, group: dict) -> Optional[tuple[Tensor, Tensor]]:
        # Mirrors src.optimizer.StableAdamW (foreach path) so non-Muon params are updated exactly as in
        # the `decoupled_stableadamw` baseline.
        params, grads, exp_avgs, exp_avg_sqs, eps_sqs, kahan_comps = [], [], [], [], [], []
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if "exp_avg" not in state:
                state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["eps_sq"] = torch.tensor(group["eps"] ** 2, dtype=p.dtype, device=p.device)
                low_precision = p.dtype in (torch.float16, torch.bfloat16)
                state["kahan_comp"] = torch.zeros_like(p) if low_precision else None
            params.append(p)
            grads.append(p.grad)
            exp_avgs.append(state["exp_avg"])
            exp_avg_sqs.append(state["exp_avg_sq"])
            eps_sqs.append(state["eps_sq"])
            kahan_comps.append(state["kahan_comp"])
        if not params:
            return None
        if "step" not in group:
            group["step"] = torch.tensor(0, dtype=torch.int32)

        return stableadamw(
            params=params,
            grads=grads,
            exp_avgs=exp_avgs,
            exp_avg_sqs=exp_avg_sqs,
            eps_sqs=eps_sqs,
            kahan_comps=kahan_comps,
            lr=group["lr"],
            beta1=group["beta1"],
            beta2=group["beta2"],
            weight_decay=group["weight_decay"],
            eps=group["eps"],
            step=group["step"],
            decouple_lr=group["decouple_lr"],
            max_lr=group["max_lr"],
            kahan_sum=any(k is not None for k in kahan_comps),
            return_norms=self.return_norms,
        )


def assign_param_groups(
    model: nn.Module,
    muon_exclude: Iterable[str] = ("embeddings", "decoder"),
    filter_bias_norm_wd: bool = True,
) -> dict[str, list[tuple[str, nn.Parameter]]]:
    """Decide which optimizer (and which Muon split) each parameter gets.

    Returns a dict mapping group name -> list of (param_name, param). Group names:
      muon_qkv      fused attention Wqkv weights (Q, K, V stacked along dim 0)
      muon_glu_in   fused GLU Wi weights (input and gate stacked along dim 0)
      muon          all other 2D hidden-layer weights
      adam          embeddings / decoder (and other excluded or >2D weights): weight decay on
      adam_no_wd    1D params (norms, biases): no weight decay if filter_bias_norm_wd
    """
    muon_exclude = tuple(muon_exclude)
    qkv_ids, glu_ids = set(), set()
    for module in model.modules():
        wqkv = getattr(module, "Wqkv", None)
        if isinstance(wqkv, nn.Linear):
            qkv_ids.add(id(wqkv.weight))
        wi = getattr(module, "Wi", None)
        if isinstance(wi, nn.Linear) and "GLU" in type(module).__name__:
            glu_ids.add(id(wi.weight))

    groups: dict[str, list[tuple[str, nn.Parameter]]] = defaultdict(list)
    for name, p in model.named_parameters():  # tied params (decoder.weight) are only listed once
        if not p.requires_grad:
            continue
        if p.ndim == 2 and not any(pattern in name for pattern in muon_exclude):
            if id(p) in qkv_ids:
                groups["muon_qkv"].append((name, p))
            elif id(p) in glu_ids:
                groups["muon_glu_in"].append((name, p))
            else:
                groups["muon"].append((name, p))
        elif filter_bias_norm_wd and (p.ndim <= 1 or name.endswith(".bias")):
            groups["adam_no_wd"].append((name, p))
        else:
            groups["adam"].append((name, p))
    return dict(groups)


def build_muon_optimizer(model: nn.Module, cfg, verbose: bool = True) -> MuonStableAdamW:
    """Build MuonStableAdamW from an `optimizer` config section.

    Shared keys (same meaning as for `decoupled_stableadamw`; for Muon they apply to the non-Muon
    params, i.e. embeddings, norms and biases):
        lr, betas, eps, weight_decay, filter_bias_norm_wd, log_grad_norm
    Muon keys (all optional):
        muon_lr (default: lr), muon_weight_decay (default: weight_decay), muon_momentum (0.95),
        muon_nesterov (true), muon_ns_steps (5), muon_update_scale ("match_adamw"),
        muon_split_qkv (false), muon_split_glu (false), muon_exclude (["embeddings", "decoder"])
    """
    get = cfg.get
    filter_bias_norm_wd = get("filter_bias_norm_wd", False)
    split_qkv = get("muon_split_qkv", False)
    split_glu = get("muon_split_glu", False)
    assigned = assign_param_groups(
        model,
        muon_exclude=list(get("muon_exclude", ["embeddings", "decoder"])),
        filter_bias_norm_wd=filter_bias_norm_wd,
    )

    betas = list(get("betas", [0.9, 0.99]))
    muon = dict(
        use_muon=True,
        lr=get("muon_lr", cfg.lr),
        weight_decay=get("muon_weight_decay", cfg.weight_decay),
        momentum=get("muon_momentum", 0.95),
        nesterov=get("muon_nesterov", True),
        ns_steps=get("muon_ns_steps", 5),
        update_scale=get("muon_update_scale", "match_adamw"),
    )
    adam = dict(
        use_muon=False,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        beta1=betas[0],
        beta2=betas[1],
        eps=get("eps", 1e-6),
        decouple_lr=True,
    )
    group_settings = {
        "muon_qkv": dict(muon, num_splits=3 if split_qkv else 1),
        "muon_glu_in": dict(muon, num_splits=2 if split_glu else 1),
        "muon": dict(muon, num_splits=1),
        "adam": dict(adam),
        "adam_no_wd": dict(adam, weight_decay=0.0),
    }

    param_groups = []
    for group_name, settings in group_settings.items():
        named = assigned.get(group_name, [])
        if named:
            param_groups.append(dict(settings, name=group_name, params=[p for _, p in named]))

    if verbose:
        _print_assignment(assigned, param_groups)
    return MuonStableAdamW(param_groups, return_norms=get("log_grad_norm", True))


def _print_assignment(assigned: dict, param_groups: list[dict]) -> None:
    try:
        from composer.utils import dist

        if dist.get_global_rank() != 0:
            return
    except Exception:
        pass
    print("MuonStableAdamW parameter groups:")
    for group in param_groups:
        named = assigned[group["name"]]
        n_params = sum(p.numel() for _, p in named)
        patterns = sorted({re.sub(r"\.\d+\.", ".*.", n) for n, _ in named})
        hp = {k: group[k] for k in ("lr", "weight_decay", "num_splits", "update_scale") if k in group}
        print(f"  [{group['name']}] {len(named)} tensors, {n_params / 1e6:.1f}M params, {hp}")
        for pattern in patterns:
            print(f"      {pattern}")
