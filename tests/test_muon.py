# Copyright 2026 ModernBERT authors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the Muon optimizer (src/muon.py) and the holdout / fixed-mask eval data utilities.

Run with: python -m pytest tests/test_muon.py -q
"""

import copy
import os
import sys

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf as om

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import build_optimizer, param_groups_weight_decay  # noqa: E402
from src.bert_layers.configuration_bert import FlexBertConfig  # noqa: E402
from src.bert_layers.model import FlexBertForMaskedLM  # noqa: E402
from src.muon import (  # noqa: E402
    MuonStableAdamW,
    assign_param_groups,
    build_muon_optimizer,
    orthogonalize,
    zeropower_via_newtonschulz5,
)
from src.optimizer import StableAdamW  # noqa: E402
from src.text_data import FixedMaskMLMDataset, HoldoutIndexMap, pad_mlm_collate  # noqa: E402

BASE_OPT_CFG = dict(
    lr=1e-3,
    betas=[0.9, 0.95],
    eps=1e-8,
    weight_decay=1e-2,
    filter_bias_norm_wd=True,
    log_grad_norm=True,
)


def tiny_flexbert(seed: int = 0) -> FlexBertForMaskedLM:
    """A 2-layer FlexBERT with the same structure as the real model (fused Wqkv, GLU, tied decoder)."""
    torch.manual_seed(seed)
    config = FlexBertConfig(
        vocab_size=128,
        hidden_size=32,
        num_attention_heads=4,
        num_hidden_layers=2,
        intermediate_size=48,
        mlp_layer="glu",
        attention_layer="base",
        padding="padded",
        bert_layer="prenorm",
        embedding_layer="sans_pos",
        loss_function="cross_entropy",
        normalization="layernorm",
        final_norm=True,
        embed_norm=True,
        skip_first_prenorm=True,
        norm_kwargs={"eps": 1e-5, "bias": False},
        attn_qkv_bias=False,
        attn_out_bias=False,
        mlp_in_bias=False,
        mlp_out_bias=False,
        head_pred_act="gelu",
        hidden_act="gelu",
        init_method="full_megatron",
        tie_word_embeddings=True,
        masked_prediction=False,
        unpad_embeddings=False,
        sliding_window=-1,
        global_attn_every_n_layers=-1,
        max_position_embeddings=64,
        attention_probs_dropout_prob=0.0,
        attn_out_dropout_prob=0.0,
    )
    return FlexBertForMaskedLM(config)


def mlm_loss(model, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(5, 128, (4, 16), generator=g)
    labels = torch.where(torch.rand(ids.shape, generator=g) < 0.3, ids, torch.full_like(ids, -100))
    return model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss


def train_steps(model, optimizer, n_steps: int, start_seed: int = 0) -> list[float]:
    losses = []
    for step in range(n_steps):
        optimizer.zero_grad(set_to_none=True)
        loss = mlm_loss(model, start_seed + step)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


# ---------------------------------------------------------------- Newton-Schulz / orthogonalization


@pytest.mark.parametrize("shape", [(768, 2304), (2304, 768), (768, 768), (3, 64, 48)])
def test_newton_schulz_singular_values_near_one(shape):
    G = torch.randn(*shape)
    X = zeropower_via_newtonschulz5(G, steps=5).float()
    s = torch.linalg.svdvals(X)
    # The quintic coefficients trade exactness for speed: singular values land roughly in [0.7, 1.2].
    # (Random square matrices have a few near-zero singular values that 5 steps can't fully inflate.)
    assert s.max() < 1.3, s.max().item()
    assert (s > 0.5).float().mean() > 0.95, s.min().item()


def test_newton_schulz_preserves_singular_vectors():
    G = torch.randn(64, 32)
    X = zeropower_via_newtonschulz5(G, steps=5).float()
    U, _, Vh = torch.linalg.svd(G, full_matrices=False)
    cos = torch.nn.functional.cosine_similarity(X.flatten(), (U @ Vh).flatten(), dim=0)
    assert cos > 0.98


def test_orthogonalize_split_matches_blockwise():
    W = torch.randn(3 * 32, 32)
    split = orthogonalize(W, num_splits=3, scale_mode="none")
    blockwise = torch.cat([orthogonalize(b, num_splits=1, scale_mode="none") for b in W.chunk(3, dim=0)])
    torch.testing.assert_close(split, blockwise)
    fused = orthogonalize(W, num_splits=1, scale_mode="none")
    assert not torch.allclose(split, fused, atol=1e-2)


@pytest.mark.parametrize("shape", [(2304, 768), (768, 1152)])
def test_match_adamw_scale_gives_rms_near_0p2(shape):
    update = orthogonalize(torch.randn(*shape), scale_mode="match_adamw")
    rms = update.float().pow(2).mean().sqrt().item()
    assert 0.15 < rms < 0.25, rms


def test_zero_gradient_is_safe():
    assert torch.isfinite(orthogonalize(torch.zeros(16, 8))).all()


# ---------------------------------------------------------------- parameter assignment


def test_assign_param_groups_on_flexbert():
    model = tiny_flexbert()
    groups = {k: [n for n, _ in v] for k, v in assign_param_groups(model).items()}
    assert groups["muon_qkv"] == [f"bert.encoder.layers.{i}.attn.Wqkv.weight" for i in range(2)]
    assert groups["muon_glu_in"] == [f"bert.encoder.layers.{i}.mlp.Wi.weight" for i in range(2)]
    assert sorted(groups["muon"]) == sorted(
        [f"bert.encoder.layers.{i}.attn.Wo.weight" for i in range(2)]
        + [f"bert.encoder.layers.{i}.mlp.Wo.weight" for i in range(2)]
        + ["head.dense.weight"]
    )
    # tied embedding / decoder weight is listed once and stays on Adam
    assert groups["adam"] == ["bert.embeddings.tok_embeddings.weight"]
    assert "decoder.bias" in groups["adam_no_wd"]
    assert all("norm" in n or n.endswith("bias") for n in groups["adam_no_wd"])
    # every parameter is assigned exactly once
    all_assigned = [n for names in groups.values() for n in names]
    assert sorted(all_assigned) == sorted(n for n, _ in model.named_parameters())


def test_build_optimizer_from_config():
    model = tiny_flexbert()
    cfg = om.create(dict(BASE_OPT_CFG, name="muon", muon_lr=0.02, muon_split_qkv=True, muon_update_scale="spectral"))
    opt = build_optimizer(cfg, model)
    assert isinstance(opt, MuonStableAdamW)
    by_name = {g["name"]: g for g in opt.param_groups}
    assert set(by_name) == {"muon_qkv", "muon_glu_in", "muon", "adam", "adam_no_wd"}
    assert by_name["muon_qkv"]["num_splits"] == 3 and by_name["muon_glu_in"]["num_splits"] == 1
    assert by_name["muon"]["lr"] == 0.02 and by_name["muon"]["update_scale"] == "spectral"
    assert by_name["adam"]["lr"] == 1e-3 and by_name["adam_no_wd"]["weight_decay"] == 0.0
    assert by_name["muon"]["weight_decay"] == BASE_OPT_CFG["weight_decay"]  # defaults to weight_decay


# ---------------------------------------------------------------- optimizer behavior


def test_adam_groups_match_baseline_stableadamw_exactly():
    """With Muon disabled for every param, MuonStableAdamW must reproduce decoupled_stableadamw."""
    model_a, model_b = tiny_flexbert(), tiny_flexbert()
    cfg = om.create(dict(BASE_OPT_CFG, name="muon", muon_exclude=[""]))  # "" matches every name
    opt_a = build_muon_optimizer(model_a, cfg, verbose=False)
    assert not any(g["use_muon"] for g in opt_a.param_groups)
    opt_b = StableAdamW(
        param_groups_weight_decay(model_b, weight_decay=cfg.weight_decay),
        lr=cfg.lr,
        betas=list(cfg.betas),
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
        decouple_lr=True,
    )
    train_steps(model_a, opt_a, 5)
    train_steps(model_b, opt_b, 5)
    for (name, pa), (_, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
        torch.testing.assert_close(pa, pb, rtol=0, atol=0, msg=name)


def test_muon_reduces_training_loss():
    model = tiny_flexbert()
    cfg = om.create(dict(BASE_OPT_CFG, name="muon", muon_lr=3e-3, weight_decay=0.0))
    opt = build_muon_optimizer(model, cfg, verbose=False)
    g = torch.Generator().manual_seed(123)
    ids = torch.randint(5, 128, (4, 16), generator=g)
    labels = torch.where(torch.rand(ids.shape, generator=g) < 0.3, ids, torch.full_like(ids, -100))
    losses = []
    for _ in range(30):  # overfit a single batch
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.8 * losses[0], losses
    assert all(b < a for a, b in zip(losses, losses[1:])), losses
    assert set(opt.grad_norms) == {"l1_norm", "l2_norm"} and torch.isfinite(opt.grad_norms["l2_norm"])


def test_muon_update_size_and_fully_decoupled_weight_decay():
    W = torch.nn.Parameter(torch.randn(64, 32))
    W0 = W.detach().clone()
    groups = [
        dict(
            params=[W], use_muon=True, lr=0.01, weight_decay=0.1, momentum=0.0, nesterov=False,
            ns_steps=5, update_scale="match_adamw", num_splits=1, name="m",
        )
    ]
    opt = MuonStableAdamW(groups)
    W.grad = torch.randn(64, 32)
    expected_update = orthogonalize(W.grad.clone(), 1, 5, "match_adamw")
    opt.step()
    # lr == max_lr at construction, so weights are multiplied by (1 - weight_decay)
    torch.testing.assert_close(W.detach(), W0 * (1 - 0.1) - 0.01 * expected_update)
    # Halving lr (as a scheduler would) halves the weight decay too
    W1 = W.detach().clone()
    opt.param_groups[0]["lr"] = 0.005
    W.grad = torch.zeros(64, 32)
    opt.step()
    torch.testing.assert_close(W.detach(), W1 * (1 - 0.1 * 0.5))


def test_lr_zero_step_is_noop():
    """torch.distributed.checkpoint initializes optimizer state by stepping with lr=0 and zero grads."""
    model = tiny_flexbert()
    opt = build_muon_optimizer(model, om.create(dict(BASE_OPT_CFG, name="muon")), verbose=False)
    before = copy.deepcopy(model.state_dict())
    for g in opt.param_groups:
        g["lr"] = 0.0
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, before[k], rtol=0, atol=0, msg=k)


def test_state_dict_roundtrip_resumes_identically():
    cfg = om.create(dict(BASE_OPT_CFG, name="muon", muon_split_qkv=True, muon_split_glu=True))
    model = tiny_flexbert()
    opt = build_muon_optimizer(model, cfg, verbose=False)
    train_steps(model, opt, 3)

    model2 = copy.deepcopy(model)
    opt2 = build_muon_optimizer(model2, cfg, verbose=False)
    opt2.load_state_dict(copy.deepcopy(opt.state_dict()))

    train_steps(model, opt, 3, start_seed=100)
    train_steps(model2, opt2, 3, start_seed=100)
    for (name, p1), (_, p2) in zip(model.named_parameters(), model2.named_parameters()):
        torch.testing.assert_close(p1, p2, rtol=0, atol=0, msg=name)


def test_composer_scheduler_scales_all_groups():
    model = tiny_flexbert()
    cfg = om.create(dict(BASE_OPT_CFG, name="muon", muon_lr=0.02))
    opt = build_muon_optimizer(model, cfg, verbose=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 0.5)
    for g in opt.param_groups:
        assert g["lr"] == pytest.approx(0.5 * g["max_lr"])
    del sched


# ---------------------------------------------------------------- holdout split / fixed eval masking


@pytest.mark.parametrize(
    "n,holdout,block", [(10_000, 100, 1), (10_000, 100, 10), (10_007, 96, 8), (1_234_567, 8192, 64), (500, 50, 7)]
)
def test_holdout_partitions_dataset(n, holdout, block):
    train = HoldoutIndexMap(n, holdout, block, "train")
    val = HoldoutIndexMap(n, holdout, block, "val")
    train_idx = [train.raw_index(i) for i in range(len(train))]
    val_idx = [val.raw_index(i) for i in range(len(val))]
    assert len(val) >= holdout
    assert len(train) + len(val) == n
    assert set(train_idx).isdisjoint(val_idx)
    assert sorted(train_idx + val_idx) == list(range(n))
    # held-out blocks are spread across the whole dataset
    assert max(val_idx) > 0.9 * n * (1 - 1 / val.num_blocks)
    with pytest.raises(IndexError):
        val.raw_index(len(val))


def test_holdout_rejects_bad_config():
    with pytest.raises(ValueError):
        HoldoutIndexMap(100, 80, 1, "val")
    with pytest.raises(ValueError):
        HoldoutIndexMap(1000, 10, 1, "test")


class _ToyTokenDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, i):
        n = 10 + i
        ids = np.arange(5, 5 + n, dtype=np.int64)
        mask = np.ones(16 + 8, dtype=np.int64)
        mask[n:] = 0
        padded = np.zeros(16 + 8, dtype=np.int64)
        padded[:n] = ids
        return {"input_ids": padded, "attention_mask": mask}


def test_fixed_mask_dataset_is_deterministic_and_drops_padding():
    ds = FixedMaskMLMDataset(_ToyTokenDataset(), mlm_probability=0.3, mask_token_id=4, pad_token_id=0, seed=0)
    a, b = ds[3], ds[3]
    np.testing.assert_array_equal(a["input_ids"], b["input_ids"])
    np.testing.assert_array_equal(a["labels"], b["labels"])
    assert len(a["input_ids"]) == 13  # padding removed
    other_seed = FixedMaskMLMDataset(_ToyTokenDataset(), 0.3, 4, 0, seed=1)[3]
    assert not np.array_equal(a["labels"], other_seed["labels"])

    batch = pad_mlm_collate([ds[0], ds[5]], pad_token_id=0)
    assert batch["input_ids"].shape == (2, 15)
    assert batch["attention_mask"][0].sum() == 10 and batch["attention_mask"][1].sum() == 15
    assert (batch["labels"][0, 10:] == -100).all()
