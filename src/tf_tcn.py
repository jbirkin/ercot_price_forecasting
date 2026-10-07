"""Phase 3b: TensorFlow/Keras dilated temporal convolutional network.

Architecture: stacked *causal* 1-D convolutions with exponentially increasing dilation
(1, 2, 4, 8, ...), residual connections, then global pooling into a dense head emitting
all `horizon` hours at once.

Why a TCN alongside the LSTM: with dilation d over k layers the receptive field grows
as O(2^k), so a week of hourly history is covered by a handful of layers, and the
convolutions parallelise across timesteps where an LSTM must step sequentially. On CPU
that difference is large. It is also a genuinely different inductive bias, which makes
the comparison informative rather than decorative.

`padding="causal"` is what keeps this honest: each output position sees only positions
at or before it, so no future hour can influence an earlier prediction.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .data import PRICE_COL
from .windowing import prepare_training_arrays


# Quieten TF's C++ logging before the first import in any child process.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

DEFAULT_LOOKBACK = 168


def _build_tcn(
    lookback: int,
    n_channels: int,
    horizon: int,
    filters: int,
    kernel_size: int,
    n_blocks: int,
    dropout: float,
):
    """Construct the Keras model. Imported lazily so the package works without TF."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    inp = keras.Input(shape=(lookback, n_channels))
    x = layers.Conv1D(filters, 1, padding="same")(inp)  # project channels

    for block in range(n_blocks):
        dilation = 2 ** block
        residual = x
        y = layers.Conv1D(
            filters,
            kernel_size,
            padding="causal",
            dilation_rate=dilation,
            activation="relu",
        )(x)
        y = layers.LayerNormalization()(y)
        y = layers.Dropout(dropout)(y)
        y = layers.Conv1D(
            filters,
            kernel_size,
            padding="causal",
            dilation_rate=dilation,
            activation="relu",
        )(y)
        y = layers.LayerNormalization()(y)
        y = layers.Dropout(dropout)(y)
        x = layers.Add()([residual, y])

    # Take the final timestep's representation (it has seen the whole window through
    # the dilated stack) alongside a global average, then predict the block.
    last = layers.Lambda(lambda t: t[:, -1, :])(x)
    pooled = layers.GlobalAveragePooling1D()(x)
    h = layers.Concatenate()([last, pooled])
    h = layers.Dense(filters, activation="relu")(h)
    h = layers.Dropout(dropout)(h)
    out = layers.Dense(horizon)(h)

    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return model


class TFTemporalCNNForecaster:
    """Dilated causal TCN implementing the `Forecaster` protocol.

    Like the LSTM, this is intended to be wrapped in `src.refit.PeriodicRefit` for
    walk-forward runs — refitting a network at every origin is not the interesting
    part and dominates the runtime.
    """

    def __init__(
        self,
        lookback: int = DEFAULT_LOOKBACK,
        filters: int = 48,
        kernel_size: int = 3,
        n_blocks: int = 5,          # receptive field ~ 2^5 * (k-1) ≈ covers a week
        dropout: float = 0.1,
        epochs: int = 80,
        batch_size: int = 64,
        patience: int = 8,
        val_frac: float = 0.15,
        price_col: str = PRICE_COL,
        exog: tuple[str, ...] = (),
        seed: int = 0,
        verbose: bool = False,
    ):
        self.lookback = lookback
        self.filters = filters
        self.kernel_size = kernel_size
        self.n_blocks = n_blocks
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.val_frac = val_frac
        self.price_col = price_col
        self.exog = exog
        self.seed = seed
        self.verbose = verbose
        self.history_: dict = {}

    def fit(self, history: pd.DataFrame) -> "TFTemporalCNNForecaster":
        import tensorflow as tf
        from tensorflow import keras

        # tf.random.set_seed alone is NOT sufficient for reproducibility on CPU, unlike
        # torch.manual_seed. It seeds the graph-level RNG but leaves op-level
        # nondeterminism in place: multithreaded float reductions accumulate in
        # whatever order threads happen to finish, and floating-point addition is not
        # associative. On 2026-09-15 a re-run of an identical configuration produced a
        # different model -- MAE 14.159 -> 13.973, capture 0.398 -> 0.345, and fit time
        # roughly halved because early stopping fired at a different epoch. Every other
        # model in the project reproduced bit-for-bit.
        tf.keras.utils.set_random_seed(self.seed)  # seeds python, numpy and tf together
        tf.config.experimental.enable_op_determinism()

        horizon = getattr(self, "_horizon", 24)
        prep = prepare_training_arrays(
            history,
            lookback=self.lookback,
            horizon=horizon,
            val_frac=self.val_frac,
            price_col=self.price_col,
            exog=self.exog,
        )
        self._scaler = prep["scaler"]
        self._scalers = prep["scalers"]
        self._infer_window = prep["infer_window"]

        self.model = _build_tcn(
            lookback=self.lookback,
            n_channels=prep["n_channels"],
            horizon=horizon,
            filters=self.filters,
            kernel_size=self.kernel_size,
            n_blocks=self.n_blocks,
            dropout=self.dropout,
        )

        cb = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=self.patience,
                restore_best_weights=True,
            )
        ]
        hist = self.model.fit(
            prep["X_train"],
            prep["y_train"],
            validation_data=(prep["X_val"], prep["y_val"]),
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=cb,
            verbose=1 if self.verbose else 0,
        )
        self.history_ = {
            "train_loss": [float(v) for v in hist.history.get("loss", [])],
            "val_loss": [float(v) for v in hist.history.get("val_loss", [])],
            "epochs_run": len(hist.history.get("loss", [])),
        }
        return self

    def predict(self, horizon: int) -> np.ndarray:
        scaled = self.model.predict(self._infer_window, verbose=0).ravel()
        preds = self._scaler.inverse_transform(scaled)
        if preds.shape[0] != horizon:
            raise ValueError(
                f"model emits {preds.shape[0]} hours but harness asked for {horizon}"
            )
        return preds
