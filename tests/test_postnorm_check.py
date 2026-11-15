"""Хуки scripts/postnorm_check.py на маленькой случайной Gemma-2: до post-norm v протекает в поток,
после post-norm выход каждого блока ортогонален v."""
import importlib.util
import pathlib

import pytest
import torch

transformers = pytest.importorskip("transformers")
spec = importlib.util.spec_from_file_location(
    "postnorm_check", pathlib.Path(__file__).parents[1] / "scripts" / "postnorm_check.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)


def leak(mode):
    torch.manual_seed(0)
    cfg = transformers.Gemma2Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                                    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                    attn_implementation="eager")
    m = transformers.Gemma2ForCausalLM(cfg).eval()
    for n, p in m.named_parameters():
        if "norm" in n:
            p.data.normal_(0, 0.5)              # веса RMSNorm не нулевые, как у обученной модели
    v = torch.nn.functional.normalize(torch.randn(64), dim=0)
    ids, mask = torch.randint(0, 128, (2, 5)), torch.ones(2, 5)
    with torch.no_grad(), pc.hooks(m, v, mode), pc.probe(m, v, mask) as st:
        m(input_ids=ids, attention_mask=mask)
    return [st[f"L{i}"][0] / st[f"L{i}"][3] for i in range(3)]


def test_hooks_before_post_norm_leak():
    assert max(leak("attn_mlp")) > 1e-3


def test_hooks_after_post_norm_are_exact():
    assert max(leak("post_norm")) < 1e-5
