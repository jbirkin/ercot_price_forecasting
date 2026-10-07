"""Unit tests for weighted_mse_loss (src/torch_lstm.py).

This function was hand-verified during development by running snippets at the REPL,
not by an automated test — and that process caught three real bugs along the way
(Python's max() on a multi-element tensor, .mean() applied before weighting instead
of after, and alpha silently unused). None of those bugs would raise an exception;
they would just silently train on the wrong loss. Locking the intended behaviour down
here means a future refactor can't reintroduce any of them without a red test.
"""

from __future__ import annotations

import torch

from src.torch_lstm import weighted_mse_loss


def test_alpha_zero_matches_plain_mse():
    """With alpha=0 every hour has weight 1, so this must equal plain MSE exactly —
    a spike-weighted model trained with alpha=0 should be identical to an unweighted
    one, which is what run_models.py relies on for its default (spike_alpha=0.0)."""
    pred = torch.tensor([0.5, -1.2, 2.0, 0.0])
    target = torch.tensor([0.6, -1.0, 1.5, 0.1])
    price_mean, price_std, threshold = 40.0, 20.0, 67.2

    got = weighted_mse_loss(pred, target, price_mean, price_std, threshold, alpha=0.0)
    want = torch.nn.functional.mse_loss(pred, target)
    assert torch.isclose(got, want)


def test_clamp_min():
    pred = torch.tensor([0.6, 15.9, 3.7, 10.2, 12.3])
    target = torch.tensor([0.75, 12.0, 3.5, 12.1, 10.2])
    price_mean, price_std, threshold = 0, 1, 40.1

    got = weighted_mse_loss(pred, target, price_mean, price_std, threshold, alpha=0.05)
    want = torch.nn.functional.mse_loss(target, pred)
    assert torch.isclose(got, want)


def test_alpha_changes_loss():
    pred = torch.tensor([0.5, -1.2, 2.0, 0.0])
    target = torch.tensor([0.6, -1.0, 1.5, 0.1])
    price_mean, price_std, threshold = 40.0, 20.0, 67.2

    got1 = weighted_mse_loss(pred, target, price_mean, price_std, threshold, alpha=0.05)
    got2 = weighted_mse_loss(pred, target, price_mean, price_std, threshold, alpha=0.1)
    assert not torch.isclose(got1, got2)


def test_weight_applied_before_mean():
    pred = torch.tensor([0.6, 15.9, 3.7, 10.2, 12.3])
    target = torch.tensor([0.75, 12.0, 3.5, 12.1, 10.2])
    price_mean, price_std, threshold = 0, 1, 10.0
    alpha = 0.05

    got = weighted_mse_loss(pred, target, price_mean, price_std, threshold, alpha=alpha)
    want = torch.tensor(5.04733)
    assert torch.isclose(got, want)
