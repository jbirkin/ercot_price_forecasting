"""Periodic-refit wrapper for expensive forecasters.

The walk-forward harness asks `forecaster_factory()` for a *fresh* model at every
origin, which is the right default: it guarantees no state leaks across folds. For the
neural models that is also ruinous — ~300 origins x a minute of CPU training each.

`PeriodicRefit` keeps the guarantee while cutting the cost: it trains a model at origin
T and reuses it for the next `refit_every - 1` origins, re-fitting the *input window*
each time so the model always forecasts from the latest observed history.

Why this is still leakage-free: the model's weights were fit on data strictly before
origin T, and it is only ever applied at origins >= T. Its parameters have seen less
information than a per-origin refit would have, never more. That makes it a
conservative choice, not an optimistic one — the reported skill is if anything a slight
understatement of what per-origin refitting would give.

This mirrors production practice: nobody retrains a network every single day; they
retrain on a schedule and re-run inference against fresh inputs in between.
"""

from __future__ import annotations

import pandas as pd


class PeriodicRefit:
    """Wrap a forecaster factory so the underlying model trains only every N origins.

    Usage with the harness:

        factory = PeriodicRefit.factory(
            lambda: TorchLSTMForecaster(...), refit_every=14, horizon=24
        )
        walk_forward(df, forecaster_factory=factory, ...)

    The returned callable hands back the *same* wrapper object every call, so state
    persists across origins by design. `walk_forward` only ever calls `.fit(history)`
    then `.predict(horizon)`, which is exactly the interface this intercepts.
    """

    def __init__(self, make_model, refit_every: int = 14, horizon: int = 24):
        if refit_every < 1:
            raise ValueError("refit_every must be >= 1")
        self.make_model = make_model
        self.refit_every = refit_every
        self.horizon = horizon
        self._model = None
        self._calls = 0
        self.n_fits = 0

    @classmethod
    def factory(cls, make_model, refit_every: int = 14, horizon: int = 24):
        """Return a zero-arg callable suitable for `walk_forward`'s factory slot."""
        shared = cls(make_model, refit_every=refit_every, horizon=horizon)
        return lambda: shared

    def fit(self, history: pd.DataFrame) -> "PeriodicRefit":
        needs_refit = self._model is None or (self._calls % self.refit_every == 0)
        self._calls += 1

        if needs_refit:
            model = self.make_model()
            # Both DL forecasters read `_horizon` at fit time to size their output head.
            setattr(model, "_horizon", self.horizon)
            model.fit(history)
            self._model = model
            self.n_fits += 1
        else:
            # Reuse the trained weights, but refresh the inference window so the model
            # forecasts from the most recent observed hours rather than stale ones.
            self._refresh_inputs(history)
        return self

    def _refresh_inputs(self, history: pd.DataFrame) -> None:
        """Recompute the model's inference window from the latest history.

        Uses the scalers already fitted at the last refit — deliberately. The network's
        weights were learned in the units those scalers define, and so refitting on
        newer history would change what a given price or load value maps to. Therefore
        the same weights would be applied to inputs on a shifted scale. This is a
        train/inference consistency requirement.
        """
        import numpy as np

        from .windowing import build_channels

        model = self._model
        lookback = getattr(model, "lookback", None)
        scalers = getattr(model, "_scalers", None)
        if lookback is None or scalers is None:
            return  # not a windowed DL model; nothing to refresh

        exog = getattr(model, "exog", ())
        channels = build_channels(
            history, price_col=getattr(model, "price_col", "price"), exog=exog
        )
        scaled = channels.copy()
        for i in range(len(scalers)):
            scaled[:, i] = scalers[i].transform(channels[:, i])

        window = scaled[-lookback:][None, ...].astype(np.float32)

        if hasattr(model, "net"):  # torch
            import torch

            model._infer_window = torch.from_numpy(window)
        else:  # keras
            model._infer_window = window

        # The horizon calendar is rebuilt from this, so it must move with the window
        model._last_history_ts = history.index[-1]

    def predict(self, horizon: int, known_future=None):
        # Forwarded rather than swallowed: a model fitted with a known-ahead block
        # needs it on every origin, not just the ones where it was refitted.
        if known_future is None:
            return self._model.predict(horizon)
        return self._model.predict(horizon, known_future=known_future)

    @property
    def inner(self):
        """The currently-trained underlying model (for inspecting training curves)."""
        return self._model
