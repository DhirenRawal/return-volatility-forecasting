from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .statistics import qlike


def make_figures(ledger, tables, selected, directory):
    directory = Path(directory)
    directory.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    test = ledger.loc[ledger.phase == "test"]
    assets = ["SPY", "QQQ", "TLT"]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(directory / name, dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for ticker, axis in zip(assets, axes):
        x = test.loc[(test.ticker == ticker) & (test.model == selected["variance"])].sort_values(
            "target"
        )
        context = x.return_actual.pow(2).rolling(21).mean().pow(0.5) * np.sqrt(252)
        axis.plot(x.target, context, color="0.7", lw=1, label="Trailing 21-session RMS (context)")
        axis.plot(
            x.target, np.sqrt(x.forecast * 252), color="#355e7e", lw=1, label=selected["variance"]
        )
        axis.set(ylabel="Annualized %", title=ticker)
    axes[0].legend(frameon=False, ncol=2)
    save(fig, "variance_forecasts.png")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    scores = tables["model_scores"]
    for ticker, axis in zip(assets, axes):
        x = scores.loc[
            (scores.ticker == ticker) & (scores.phase == "test") & (scores.family == "mean")
        ]
        axis.barh(x.model, 100 * x.r2_zero, color="#355e7e")
        axis.axvline(0, color="0.4", lw=0.7)
        axis.set(title=ticker, xlabel="OOS R² vs zero (%)")
    save(fig, "return_accuracy.png")
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for ticker, axis in zip(assets, axes):
        x = test.loc[(test.ticker == ticker) & (test.family == "variance")]
        wide = x.pivot(index="target", columns="model", values="forecast")
        actual = x.drop_duplicates("target").set_index("target").actual.reindex(wide.index)
        for model, color in [("garch_normal", "#355e7e"), ("garch_t", "#ba753c")]:
            difference = qlike(actual, wide.ewma) - qlike(actual, wide[model])
            axis.plot(wide.index, np.cumsum(difference), label=model, color=color)
        axis.axhline(0, color="0.5", lw=0.7)
        axis.set(title=ticker, ylabel="Cumulative loss gain")
    axes[0].legend(frameon=False)
    save(fig, "qlike_gain.png")
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for model, axis in zip(["garch_normal", "garch_t"], axes):
        x = test.loc[(test.ticker == "SPY") & (test.model == model)].sort_values("target")
        axis.plot(x.target, x.return_actual, color="0.65", lw=0.6, label="Return")
        axis.plot(x.target, x.q01, color="#355e7e", lw=1, label="1% lower quantile")
        hits = x.return_actual < x.q01
        axis.scatter(
            x.loc[hits, "target"],
            x.loc[hits, "return_actual"],
            s=14,
            color="#b3483c",
            label="Breach",
            zorder=3,
        )
        axis.set(title=model, ylabel="Daily return (%)")
    axes[0].legend(frameon=False, ncol=3)
    save(fig, "spy_tail_forecasts.png")
    annual = tables["annual_scores"]
    fig, axis = plt.subplots(figsize=(9, 4.5))
    for model in ["historical", "rolling_63", "ewma", "garch_normal", "garch_t"]:
        x = annual.loc[
            (annual.ticker == "SPY") & (annual.family == "variance") & (annual.model == model)
        ]
        axis.plot(x.phase.astype(int), x.qlike, "o-", label=model)
    axis.set(xlabel="Test year", ylabel="Mean QLIKE", title="SPY variance losses by year")
    axis.legend(frameon=False, ncol=2)
    save(fig, "annual_variance_loss.png")
