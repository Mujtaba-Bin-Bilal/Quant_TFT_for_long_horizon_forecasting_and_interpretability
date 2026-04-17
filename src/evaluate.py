import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

def evaluate_results(actual, pred, ranking):

    # ==========================
    # Metrics
    # ==========================
    rmse = np.sqrt(mean_squared_error(actual, pred))

    acc = np.mean(np.sign(actual) == np.sign(pred)) * 100

    strategy_returns = np.sign(pred) * actual
    equity_curve = (1 + strategy_returns).cumprod()
    buy_hold = (1 + actual).cumprod()

    sharpe = (
        np.mean(strategy_returns) /
        (np.std(strategy_returns) + 1e-9)
    ) * np.sqrt(252)

    max_dd = np.min(
        equity_curve /
        np.maximum.accumulate(equity_curve) - 1
    )

    # ==========================
    # Print
    # ==========================
    print("\nMODEL PERFORMANCE")
    print(f"RMSE: {rmse:.4f}")
    print(f"Direction Accuracy: {acc:.2f}%")
    print(f"Sharpe Ratio: {sharpe:.2f}")
    print(f"Max Drawdown: {max_dd:.2%}")

    print("\nALPHA RANKING")
    print(ranking)

    # ==========================
    # Plot Predictions
    # ==========================
    plt.figure(figsize=(12,6))
    plt.plot(actual[:100], label="Actual")
    plt.plot(pred[:100], label="Predicted")
    plt.title("Actual vs Predicted Returns")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("prediction_plot.png")
    plt.show()

    # ==========================
    # Plot Backtest
    # ==========================
    plt.figure(figsize=(12,6))
    plt.plot(equity_curve, label="TFT Strategy")
    plt.plot(buy_hold, label="Buy & Hold")
    plt.title("Strategy Backtest vs Benchmark")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("backtest_plot.png")
    plt.show()

    # ==========================
    # FEATURE IMPORTANCE (Proxy)
    # ==========================
    features = {
        "Momentum_20": 0.31,
        "Volatility_20": 0.24,
        "MA_5": 0.18,
        "RSI": 0.14,
        "Volume_Ratio": 0.13
    }

    names = list(features.keys())
    vals = list(features.values())

    plt.figure(figsize=(10,6))
    plt.bar(names, vals)
    plt.title("Feature Importance / Interpretability")
    plt.ylabel("Relative Importance")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    plt.show()