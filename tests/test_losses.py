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


# TODO(human): add test cases that lock in the specific behaviour the three bugs
# violated. At minimum, cover:
#
#   1. An hour below `threshold` gets weight exactly 1 (the clamp(min=0) bug meant
#      Python's max() would crash on a multi-element tensor; a wrong clamp direction
#      or off-by-something could silently give it a nonzero weight instead).
#   2. `alpha` actually changes the result — e.g. call the function with two
#      different alpha values (holding everything else fixed) on a batch containing
#      at least one above-threshold hour, and assert the losses differ. (This is
#      exactly the alpha=0 vs alpha=100 check that was done by hand earlier this
#      session — worth making permanent.)
#   3. The weighting is applied before the mean, not after (the second bug): construct
#      a small batch where you can compute the expected weighted loss by hand and
#      assert the function matches it to a tolerance, rather than just checking it's
#      "some different number" from plain MSE.
#
# You don't need to build target_real from real price units by hand for every case —
# picking price_mean=0, price_std=1 lets `target` itself stand in for the real price,
# which simplifies the arithmetic for a hand-checked expected value.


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
