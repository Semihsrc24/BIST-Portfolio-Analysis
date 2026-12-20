"""Causal OHLCV transformations shared by training and inference."""
import numpy as np
import pandas as pd

from .quality import OHLCV, clean_prices

HORIZON = 5
DOWN, UP = -0.03, 0.02
LABELS = ["SAT", "TUT", "AL"]
BASE_FEATURES = [
    "return_1d", "return_3d", "return_5d", "return_10d", "return_20d",
    "volatility_5d", "volatility_20d", "volatility_60d",
    "price_vs_sma10", "price_vs_sma50", "price_vs_sma200",
    "rsi14", "macd_hist", "volume_ratio", "range_pct", "gap",
    "intraday", "close_location", "drawdown_60d", "atr_pct",
]

FEATURES = BASE_FEATURES + [
    "log_vol_20", "log_vol_120", "relative_vol", "log_range_60",
    "quiet_share_60", "quiet_share_180", "absolute_gap_20", "body_20",
    "return_60d", "return_120d", "momentum_z", "downside_20",
    "volume_surprise", "range_position_60",
]


def features(history: pd.DataFrame) -> pd.DataFrame:
    """Input must contain a single symbol. Never backfill from later sessions."""
    if "symbol" in history and history.symbol.nunique() > 1:
        raise ValueError("Expected a single symbol")
    df = history[["date", *OHLCV]].copy()
    df["date"] = pd.to_datetime(df.date).dt.normalize()
    if df.date.isna().any() or df.date.duplicated().any():
        raise ValueError("Missing or duplicate trading date")
    df = df.sort_values("date").reset_index(drop=True)
    df[OHLCV] = df[OHLCV].astype(float)
    if not np.isfinite(df[OHLCV]).all().all() or (df[OHLCV[:-1]] <= 0).any().any() or (df.volume < 0).any():
        raise ValueError("Invalid prices or volume")

    df = df.loc[df.volume > 0].reset_index(drop=True)
    close = df.close
    for period in (1, 3, 5, 10, 20):
        df[f"return_{period}d"] = close.pct_change(period)
    for period in (5, 20, 60):
        df[f"volatility_{period}d"] = df.return_1d.rolling(period).std()
    for period in (10, 50, 200):
        df[f"price_vs_sma{period}"] = close / close.rolling(period).mean() - 1

    delta = close.diff()
    gains = delta.clip(lower=0).rolling(14).sum()
    movement = delta.abs().rolling(14).sum()
    df["rsi14"] = (100 * gains / movement).mask(movement == 0, 50)
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    df["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close
    df["volume_ratio"] = df.volume / df.volume.rolling(20).mean()
    spread = df.high - df.low
    df["range_pct"] = spread / close
    df["gap"] = df.open / close.shift() - 1
    df["intraday"] = close / df.open - 1
    df["close_location"] = ((close - df.low) / spread).mask(spread == 0, 0.5)
    df["drawdown_60d"] = close / close.rolling(60).max() - 1
    true_range = np.maximum(df.high, close.shift()) - np.minimum(df.low, close.shift())
    df["atr_pct"] = true_range.rolling(14).mean() / close
    # Every rolling statistic ends at the close available to the prediction.
    daily = df.return_1d
    vol120 = daily.rolling(120).std()
    df["log_vol_20"] = np.log(df.volatility_20d.clip(lower=1e-6))
    df["log_vol_120"] = np.log(vol120.clip(lower=1e-6))
    df["relative_vol"] = df.volatility_20d / vol120.clip(lower=1e-6)
    df["log_range_60"] = np.log(df.range_pct.rolling(60).median().clip(lower=1e-6))
    trailing = df.return_5d.round(10)
    quiet = ((trailing > DOWN) & (trailing < UP)).astype(float).where(trailing.notna())
    # At t only returns which have already ended are used for local frequencies.
    sell = (trailing <= DOWN).astype(float).where(trailing.notna())
    buy = (trailing >= UP).astype(float).where(trailing.notna())
    for window in (60, 120, 180):
        df[f"sell_share_{window}"] = sell.rolling(window).mean()
        df[f"buy_share_{window}"] = buy.rolling(window).mean()
        df[f"quiet_share_{window}"] = quiet.rolling(window).mean()
    df["absolute_gap_20"] = df.gap.abs().rolling(20).mean()
    df["body_20"] = df.intraday.abs().rolling(20).mean()
    df["return_60d"] = close.pct_change(60)
    df["return_120d"] = close.pct_change(120)
    df["momentum_z"] = df.return_5d / (np.sqrt(5) * df.volatility_20d.clip(lower=1e-6))
    df["downside_20"] = np.sqrt(daily.clip(upper=0).pow(2).rolling(20).mean())
    df["volume_surprise"] = np.log(df.volume / df.volume.rolling(60).median())
    floor = df.low.rolling(60).min()
    width = df.high.rolling(60).max() - floor
    df["range_position_60"] = ((close - floor) / width).mask(width == 0, 0.5)
    return df.replace([np.inf, -np.inf], np.nan)


def training_frame(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty or 'symbol' not in raw:
        raise ValueError("Expected OHLCV rows with symbols")
    raw, _ = clean_prices(raw)
    if raw.empty:
        raise ValueError("No valid observations")
    sessions = pd.Index(sorted(raw.date.unique()))
    parts = []
    for symbol, history in raw.groupby("symbol"):
        df = features(history)
        df["symbol"] = symbol
        df["target_date"] = df.date.shift(-HORIZON)
        future = (df.close.shift(-HORIZON) / df.close - 1).round(10)
        df["target"] = np.select([future <= DOWN, future >= UP], [0, 2], default=1)
        # A stock missing a session must not use a later close as its five-day target.
        positions = pd.Series(sessions.get_indexer(df.date), index=df.index)
        complete = (positions.shift(-HORIZON) - positions == HORIZON)
        parts.append(df.loc[complete].dropna(subset=["target_date", *FEATURES]))
    shares = [col for col in parts[0] if "_share_" in col and col not in FEATURES]
    result = pd.concat(parts)[["symbol", "date", *FEATURES, *shares, "target_date", "target"]]
    if result.empty:
        raise ValueError("Need at least 205 trading days per symbol")
    return result.sort_values(["date", "symbol"]).reset_index(drop=True)
