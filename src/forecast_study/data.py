import hashlib
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_prices(frame, tickers, start, end):
    required = {"date", "ticker", "close", "adj_close", "volume", "dividends", "splits"}
    if not required <= set(frame):
        raise ValueError("missing price columns")
    if set(frame.ticker) != set(tickers) or frame.duplicated(["date", "ticker"]).any():
        raise ValueError("ticker mismatch or duplicate dates")
    calendar = xcals.get_calendar(
        "XNYS",
        start=pd.Timestamp(start) - pd.Timedelta(days=7),
        end=pd.Timestamp(end) + pd.Timedelta(days=7),
    )
    expected = calendar.sessions_in_range(start, end).tz_localize(None)
    for ticker, sample in frame.groupby("ticker"):
        dates = pd.DatetimeIndex(sample.date).sort_values()
        if not dates.equals(expected):
            raise ValueError(f"{ticker}: missing or unexpected exchange sessions")
        values = sample[["close", "adj_close", "volume", "dividends", "splits"]].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"{ticker}: missing or nonfinite values")
        if (sample[["close", "adj_close"]] <= 0).any().any() or (sample.volume < 0).any():
            raise ValueError(f"{ticker}: invalid prices or volume")
    return frame.sort_values(["ticker", "date"]).reset_index(drop=True)


def download_snapshot(config, destination):
    import yfinance as yf

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    frames = []
    end = (pd.Timestamp(config["sample_end"]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    for ticker in config["tickers"]:
        raw = yf.Ticker(ticker).history(
            start=config["download_start"],
            end=end,
            auto_adjust=False,
            actions=True,
            keepna=True,
            repair=False,
        )
        if raw.empty:
            raise RuntimeError(f"provider returned no observations for {ticker}")
        raw.index = raw.index.tz_localize(None).normalize()
        raw.index.name = "date"
        raw.to_csv(destination / f"{ticker}_provider.csv", float_format="%.17g")
        sample = raw.reset_index().rename(
            columns={
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
                "Dividends": "dividends",
                "Stock Splits": "splits",
            }
        )
        sample["ticker"] = ticker
        frames.append(
            sample[["date", "ticker", "close", "adj_close", "volume", "dividends", "splits"]]
        )
    prices = validate_prices(
        pd.concat(frames), config["tickers"], config["download_start"], config["sample_end"]
    )
    prices.to_parquet(destination / "prices.parquet", index=False)
    manifest = {
        "provider": "Yahoo Finance via yfinance",
        "yfinance": importlib.metadata.version("yfinance"),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "request": {
            "start": config["download_start"],
            "end_exclusive": end,
            "auto_adjust": False,
            "repair": False,
            "actions": True,
        },
        "rows": len(prices),
        "tickers": config["tickers"],
        "files": {p.name: sha256(p) for p in sorted(destination.glob("*_provider.csv"))},
        "prices_sha256": sha256(destination / "prices.parquet"),
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return prices


def load_returns(config, directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if sha256(directory / "prices.parquet") != manifest["prices_sha256"]:
        raise ValueError("price snapshot hash mismatch")
    for name, digest in manifest["files"].items():
        if sha256(directory / name) != digest:
            raise ValueError(f"provider file hash mismatch: {name}")
    prices = validate_prices(
        pd.read_parquet(directory / "prices.parquet"),
        config["tickers"],
        config["download_start"],
        config["sample_end"],
    )
    prices["return_pct"] = prices.groupby("ticker").adj_close.transform(
        lambda x: 100 * np.log(x).diff()
    )
    sample = prices.loc[prices.date.between(config["sample_start"], config["sample_end"])].copy()
    if not np.isfinite(sample.return_pct).all():
        raise ValueError("invalid return values")
    return sample
