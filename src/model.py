import numpy as np
import torch

from lightning.pytorch import Trainer
from pytorch_forecasting import (
    TimeSeriesDataSet,
    TemporalFusionTransformer
)
from pytorch_forecasting.metrics import QuantileLoss

from .config import (
    ENCODER_LENGTH,
    PREDICTION_LENGTH,
    BATCH_SIZE,
    EPOCHS
)

def train_pipeline(df):

    max_idx = df["time_idx"].max()
    train_df = df[df.time_idx <= max_idx - 30]
    val_df   = df.copy()

    training = TimeSeriesDataSet(
        train_df,
        time_idx="time_idx",
        target="target",
        group_ids=["ticker"],

        max_encoder_length=ENCODER_LENGTH,
        max_prediction_length=PREDICTION_LENGTH,

        static_categoricals=["ticker"],

        time_varying_known_reals=["time_idx"],

        time_varying_unknown_reals=[
            "Close",
            "Volume",
            "return_1d",
            "ma_5",
            "ma_20",
            "vol_20",
            "momentum_20"
        ]
    )

    validation = TimeSeriesDataSet.from_dataset(
        training,
        val_df
    )

    train_loader = training.to_dataloader(
        train=True,
        batch_size=BATCH_SIZE
    )

    val_loader = validation.to_dataloader(
        train=False,
        batch_size=BATCH_SIZE
    )

    model = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=0.001,
        hidden_size=16,
        attention_head_size=2,
        dropout=0.1,
        hidden_continuous_size=8,
        output_size=7,
        loss=QuantileLoss()
    )

    trainer = Trainer(
        max_epochs=EPOCHS,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False
    )

    trainer.fit(model, train_loader, val_loader)

    preds = model.predict(val_loader).numpy()
    pred = preds[:, 3]

    actual = []

    for batch in val_loader:
        y = batch[1][0].numpy()
        actual.extend(y[:,0])

    actual = np.array(actual[:len(pred)])

    latest = df.groupby("ticker").tail(1)[
        ["ticker", "momentum_20", "vol_20"]
    ].copy()

    latest["alpha_score"] = (
        latest["momentum_20"] - latest["vol_20"]
    )

    ranking = latest.sort_values(
        "alpha_score",
        ascending=False
    )

    return actual, pred, ranking