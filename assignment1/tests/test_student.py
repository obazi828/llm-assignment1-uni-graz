"""Three additional behaviour tests for the University of Graz LLM Assignment 1."""
import sys
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from model import Block, Config, GPT
from train import make_targets


def test_next_token_targets_preserve_order_dtype_and_device():
    """Each target must be the token exactly one position after its input."""
    window = torch.tensor([[7, 11, 13, 17], [2, 3, 5, 8]], dtype=torch.long)
    before = window.clone()
    x, y = make_targets(window)
    assert torch.equal(x, torch.tensor([[7, 11, 13], [2, 3, 5]]))
    assert torch.equal(y, torch.tensor([[11, 13, 17], [3, 5, 8]]))
    assert x.shape == y.shape == (2, 3)
    assert x.dtype == y.dtype == window.dtype
    assert x.device == y.device == window.device
    assert torch.equal(window, before)


def test_causal_mask_prevents_future_leakage():
    """Changing future tokens cannot alter logits at earlier positions."""
    torch.manual_seed(0)
    model = GPT(Config(vocab_size=64, context=8, layers=1, heads=2, width=16))
    model.eval()
    earlier = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    changed_future = torch.tensor([[1, 2, 55, 56]], dtype=torch.long)
    with torch.no_grad():
        first, _ = model(earlier)
        second, _ = model(changed_future)
    torch.testing.assert_close(first[:, :2, :], second[:, :2, :], atol=1e-6, rtol=1e-6)


def test_gelu_activation_matches_explicit_gated_formula():
    """GELU must actually be used by the modified transformer block."""
    torch.manual_seed(0)
    cfg = Config(vocab_size=64, context=4, layers=1, heads=2, width=16, activation='gelu')
    block = Block(cfg)
    block.eval()
    x = torch.randn(2, 4, 16)
    head_half = cfg.width // cfg.heads // 2
    cos = torch.ones(cfg.context, head_half)
    sin = torch.zeros(cfg.context, head_half)
    with torch.no_grad():
        x_attn = x + block.attn(block.attn_norm(x), cos, sin)
        h = block.ffn_norm(x_attn)
        expected = x_attn + block.down(F.gelu(block.gate(h)) * block.up(h))
        actual = block(x, cos, sin)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
