"""Phase 3a: PyTorch sequence-to-sequence LSTM.

Architecture: an LSTM encoder reads a `lookback`-hour window of (price + calendar)
channels; the final hidden state goes through a small MLP head that emits all 24
future hours at once (direct multi-horizon, no autoregressive feedback).

Why direct rather than autoregressive: feeding predictions back in compounds error
across the 24-hour curve and makes the leakage story harder to defend. Emitting the
whole block in one shot keeps every input strictly historical.

This model is *not* assumed to win. The point of the project is an honest comparison
against seasonal-naive and gradient boosting under the identical walk-forward harness;
if the GBM wins, that is the result to report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import PRICE_COL
from .windowing import prepare_training_arrays

DEFAULT_LOOKBACK = 168  # one week of hourly history


def weighted_mse_loss(
    pred, target, price_mean: float, price_std: float, threshold: float, alpha: float
):
    """Squared error, upweighted on hours where the true price is a spike.

    `pred`/`target` are in the model's own scaled units (mean 0, std 1); `threshold`
    is a real-dollar cutoff, so `target` must be converted back to dollars before it
    can be compared to it. `alpha` controls how much extra weight a spike gets: an
    hour right at `threshold` gets a weight of 1 (same as unweighted MSE), and the
    weight grows as the true price rises further above it.
    """
    target_real = (target * price_std) + price_mean
    above_threshold = (target_real - threshold).clamp(min=0)
    weight = 1 + alpha * above_threshold
    return (weight * (pred - target) ** 2).mean()


class _LSTMNet:
    """Lazily-constructed torch module. Torch is imported inside the class so the
    rest of the package (and the Phase 1-2 backtests) run without it installed."""

    def __new__(
        cls,
        n_channels: int,
        hidden: int,
        layers: int,
        horizon: int,
        dropout: float,
        n_future_channels: int = 0,
        future_dim: int | None = None,
    ):
        import torch
        import torch.nn as nn

        class LSTMForecastNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size=n_channels,
                    hidden_size=hidden,
                    num_layers=layers,
                    batch_first=True,
                    dropout=dropout if layers > 1 else 0.0,
                )
                # The known-ahead block is flattened and concatenated onto the
                # encoder's final hidden state, so the head sees "what the past week
                # taught me" beside "what is already known about the next 24 hours".
                # `future_dim` overrides the per-hour layout when the block has been
                # summarised before it gets here (future_calendar="compact").
                head_in = hidden + (
                    future_dim
                    if future_dim is not None
                    else horizon * n_future_channels
                )
                self.head = nn.Sequential(
                    nn.Linear(head_in, hidden),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, horizon),
                )

            def forward(self, x, x_future=None):
                out, _ = self.lstm(x)
                h = out[:, -1, :]  # last timestep summarises the lookback
                if x_future is not None:
                    h = torch.cat([h, x_future.flatten(1)], dim=1)
                return self.head(h)

        return LSTMForecastNet()


class TorchLSTMForecaster:
    """Seq2seq LSTM implementing the `Forecaster` protocol.

    Refitting this at every one of ~300 walk-forward origins is prohibitively slow on
    CPU, so it is normally wrapped in `src.refit.PeriodicRefit`, which reuses a model
    across a fixed number of origins. That is still leakage-free: a model fit on data
    up to origin T only ever sees the past, whether it is used at T or T+3.
    """

    def __init__(
        self,
        lookback: int = DEFAULT_LOOKBACK,
        hidden: int = 64,
        layers: int = 2,
        dropout: float = 0.1,
        epochs: int = 60,
        batch_size: int = 64,
        lr: float = 1e-3,
        patience: int = 8,
        val_frac: float = 0.15,
        price_col: str = PRICE_COL,
        exog: tuple[str, ...] = (),
        future_exog: tuple[str, ...] = (),
        future_calendar: str = "full",
        spike_alpha: float = 0.0,
        spike_quantile: float = 0.95,
        seed: int = 0,
        verbose: bool = False,
    ):
        self.lookback = lookback
        self.hidden = hidden
        self.layers = layers
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.val_frac = val_frac
        self.price_col = price_col
        self.exog = exog
        self.future_exog = future_exog
        if future_calendar not in ("full", "compact"):
            raise ValueError(f"future_calendar must be 'full' or 'compact', got {future_calendar!r}")
        self.future_calendar = future_calendar
        self.spike_alpha = spike_alpha
        self.spike_quantile = spike_quantile
        self.seed = seed
        self.verbose = verbose
        self.history_: dict = {}

    def fit(self, history: pd.DataFrame) -> "TorchLSTMForecaster":
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        # Horizon is fixed at fit time by the window construction; the harness always
        # asks for the same horizon it was configured with.
        horizon = getattr(self, "_horizon", 24)
        prep = prepare_training_arrays(
            history,
            lookback=self.lookback,
            horizon=horizon,
            val_frac=self.val_frac,
            price_col=self.price_col,
            exog=self.exog,
            future_exog=self.future_exog,
        )
        self._scaler = prep["scaler"]
        self._scalers = prep["scalers"]
        self._infer_window = torch.from_numpy(prep["infer_window"])
        self._future_scalers = prep["future_scalers"]
        self._n_future_calendar = prep["n_future_calendar"]
        # The horizon is always the hours immediately after history ends, so its
        # calendar can be rebuilt without the harness supplying anything.
        self._last_history_ts = history.index[-1]
        self._freq = history.index[1] - history.index[0]

        price_mean, price_std = self._scaler.mean_, self._scaler.std_
        train_prices_raw = prep["y_train"] * price_std + price_mean
        spike_threshold = float(np.quantile(train_prices_raw, self.spike_quantile))

        # "full" hands the head every forecast hour's calendar row; "compact" hands it
        # a per-window summary, which carries the same information in far fewer inputs.
        X_future_train, X_future_val_np = prep["X_future_train"], prep["X_future_val"]
        future_dim = None
        if self.future_calendar == "compact":
            from .windowing import flatten_future_block

            X_future_train = flatten_future_block(
                X_future_train, self._n_future_calendar, compact=True
            )
            X_future_val_np = flatten_future_block(
                X_future_val_np, self._n_future_calendar, compact=True
            )
            future_dim = X_future_train.shape[1]

        ds = TensorDataset(
            torch.from_numpy(prep["X_train"]),
            torch.from_numpy(X_future_train),
            torch.from_numpy(prep["y_train"]),
        )
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True, drop_last=False)
        X_val = torch.from_numpy(prep["X_val"])
        X_future_val = torch.from_numpy(X_future_val_np)
        y_val = torch.from_numpy(prep["y_val"])

        self.net = _LSTMNet(
            n_channels=prep["n_channels"],
            n_future_channels=prep["n_future_channels"],
            future_dim=future_dim,
            hidden=self.hidden,
            layers=self.layers,
            horizon=horizon,
            dropout=self.dropout,
        )
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        lossf = torch.nn.MSELoss()

        best_val = float("inf")
        best_state = None
        bad_epochs = 0
        train_curve, val_curve = [], []

        for epoch in range(self.epochs):
            self.net.train()
            epoch_loss = 0.0
            for xb, fb, yb in dl:
                opt.zero_grad()
                pred = self.net(xb, fb)
                if self.spike_alpha > 0:
                    loss = weighted_mse_loss(
                        pred,
                        yb,
                        price_mean,
                        price_std,
                        spike_threshold,
                        self.spike_alpha,
                    )
                else:
                    loss = lossf(pred, yb)
                loss.backward()
                # Exploding gradients are a real risk on spiky price data.
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                epoch_loss += loss.item() * xb.shape[0]
            epoch_loss /= len(ds)

            self.net.eval()
            with torch.no_grad():
                val_loss = lossf(self.net(X_val, X_future_val), y_val).item()
            train_curve.append(epoch_loss)
            val_curve.append(val_loss)

            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_state = {
                    k: v.detach().clone() for k, v in self.net.state_dict().items()
                }
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

            if self.verbose and epoch % 10 == 0:
                print(f"  epoch {epoch:3d}  train {epoch_loss:.4f}  val {val_loss:.4f}")

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.history_ = {
            "train_loss": train_curve,
            "val_loss": val_curve,
            "best_val": best_val,
            "epochs_run": len(train_curve),
        }
        return self

    def predict(self, horizon: int, known_future=None) -> np.ndarray:
        """Forecast the next `horizon` hours from this origin.

        `known_future` is the whitelisted slice of the horizon rows the harness is
        willing to share -- calendar is rebuilt from its index, and any `future_exog`
        columns are scaled with the statistics fitted during training. It is the only
        route by which this model learns anything about the hours it is predicting,
        and the harness decides what may travel it.
        """
        import torch

        from .windowing import build_future_channels

        # Calendar is always part of the block, and is derivable here without help:
        # the horizon is by definition the hours after history ended. Only published
        # forecasts have to arrive from the harness.
        if known_future is not None:
            future_frame = known_future
        else:
            if self.future_exog:
                raise ValueError(
                    f"model was fitted with future_exog={self.future_exog} but the "
                    "harness passed no known_future; set known_future_cols on "
                    "walk_forward to include those columns"
                )
            future_frame = pd.DataFrame(
                index=pd.date_range(
                    self._last_history_ts + self._freq,
                    periods=horizon,
                    freq=self._freq,
                )
            )
        missing = [c for c in self.future_exog if c not in future_frame.columns]
        if missing:
            raise ValueError(
                f"known_future is missing {missing}; these must be whitelisted in "
                "walk_forward's known_future_cols"
            )

        block = build_future_channels(future_frame, future_exog=self.future_exog)
        # Scale the published-forecast columns with the statistics training used;
        # calendar columns sit before n_future_calendar and are left alone.
        for i, scaler in enumerate(self._future_scalers):
            block[:, self._n_future_calendar + i] = scaler.transform(
                block[:, self._n_future_calendar + i]
            )
        block = block[None, ...].astype(np.float32)
        if self.future_calendar == "compact":
            from .windowing import flatten_future_block

            block = flatten_future_block(block, self._n_future_calendar, compact=True)
        x_future = torch.from_numpy(block)

        self.net.eval()
        with torch.no_grad():
            scaled = self.net(self._infer_window, x_future).numpy().ravel()
        preds = self._scaler.inverse_transform(scaled)
        if preds.shape[0] != horizon:
            raise ValueError(
                f"model emits {preds.shape[0]} hours but harness asked for {horizon}; "
                "set _horizon before fit"
            )
        return preds
