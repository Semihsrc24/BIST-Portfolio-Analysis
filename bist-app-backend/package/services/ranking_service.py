"""Serving layer for V4 (primary 2-week cross-sectional ranker) and V3 (experimental 60-min ranker).

Both models verify SHA-256 hashes from policy.json before scoring and run without PyTorch/CatBoost.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from threading import Lock

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..fundamentals import lookup
from ..routers.market import BIST30_SYMBOLS
from ..symbols import resolve
from ..v3 import (DATA as V3_DATA, LIQUID as V3_LIQUID, MODEL as V3_MODEL,
                  side_cost as v3_side_cost)
from ..v4 import (CALENDAR, LIQUID as V4_LIQUID, MODEL as V4_MODEL, TRADING_ENABLED as V4_TRADING_ENABLED,
                  SOURCE as V4_SOURCE, features as v4_features, panel as v4_panel)


class RankingUnavailable(Exception):
    pass


_V4_LOCK = Lock()
_V3_LOCK = Lock()


def _load_booster(folder: Path):
    policy_path = folder / "policy.json"
    model_path = folder / "model.txt"
    if not policy_path.is_file() or not model_path.is_file():
        raise RankingUnavailable(f"Model dosyaları eksik: {folder.name}")
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    expected = policy.get("sha256", {}).get("model.txt")
    actual = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if not expected or actual != expected:
        raise RankingUnavailable(f"Model SHA-256 doğrulaması başarısız: {folder.name}")
    return lgb.Booster(model_file=str(model_path)), policy


@lru_cache(maxsize=1)
def load_v4_assets():
    return _load_booster(V4_MODEL)


@lru_cache(maxsize=1)
def load_v3_assets():
    return _load_booster(V3_MODEL)


@lru_cache(maxsize=1)
def _v4_archive_snapshot_cached():
    """Score the latest completed session in the local daily archive (fast, ~1s, cached)."""
    booster, policy = load_v4_assets()
    if not V4_SOURCE.is_file() or not CALENDAR.is_file():
        raise RankingUnavailable("Günlük fiyat arşivi (data/v2/prices.csv.gz) bulunamadı")
    cal = pd.read_csv(CALENDAR, parse_dates=["date"]).date.sort_values().reset_index(drop=True)
    start_day = cal.iloc[max(0, len(cal) - 310)]
    prices = pd.read_csv(V4_SOURCE, parse_dates=["date"])
    prices = prices[prices["date"] >= start_day].copy()
    codes, days, g = v4_panel(prices, cal[cal >= start_day])
    names, f = v4_features(g)
    if names != policy["columns"]:
        raise RankingUnavailable("V4 özellik sözleşmesi uyuşmuyor")

    last_t = len(days) - 1
    as_of = str(days[last_t].date())
    active = np.isfinite(g["close"][:, last_t]) & (g["close"][:, last_t] > 0)
    x_last = np.column_stack([f[k][:, last_t] for k in names]).astype(np.float32)
    scores = booster.predict(x_last, num_threads=2)

    df = pd.DataFrame(dict(
        symbol=[c.removesuffix(".IS") for c in codes],
        active=active,
        price=g["close"][:, last_t],
        ret_1d_pct=f["ret_1d"][:, last_t] * 100.0,
        ret_5d_pct=f["ret_5d"][:, last_t] * 100.0,
        ret_60d_pct=f["ret_60d"][:, last_t] * 100.0,
        vol_60d_pct=f["vol_60d"][:, last_t] * 100.0,
        log_turnover_20=f["log_turnover_20"][:, last_t],
        score_bps=scores * 1e4,
    ))
    df = df[df["active"] & np.isfinite(df["score_bps"])].copy()
    df["liq_rank"] = df["log_turnover_20"].rank(ascending=False, method="first")
    df["in_liquid_100"] = np.isfinite(df["liq_rank"]) & (df["liq_rank"] <= V4_LIQUID)

    # Cross-sectional ranks: overall active and within Liquid-100
    df = df.sort_values("score_bps", ascending=False).reset_index(drop=True)
    df["all_rank"] = np.arange(1, len(df) + 1)

    liq_idx = df.index[df["in_liquid_100"]]
    df["liquid_rank"] = np.nan
    df.loc[liq_idx, "liquid_rank"] = np.arange(1, len(liq_idx) + 1)

    top_n = int(policy["top"])
    keep_n = int(policy["keep"])

    def tier_for(row):
        if row["in_liquid_100"] and np.isfinite(row["liquid_rank"]):
            if row["liquid_rank"] <= top_n:
                return "TOP_10"
            if row["liquid_rank"] <= keep_n:
                return "KEEP_20"
            return "LIQUID_WATCH"
        return "NON_LIQUID"

    df["tier"] = df.apply(tier_for, axis=1)
    return dict(as_of=as_of, source="archive", policy=policy, frame=df)


def _v4_archive_snapshot():
    with _V4_LOCK:
        return _v4_archive_snapshot_cached()


def _clean_float(val, digits=4):
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), digits)


def _v4_item(row, rank_val, count):
    # The percentile and rank must refer to the same universe, before top-N filtering.
    percentile = (count - rank_val) * 100.0 / (count - 1) if count > 1 else None
    return dict(
        rank=int(rank_val),
        symbol=str(row["symbol"]),
        price=_clean_float(row["price"], 4),
        score_bps=_clean_float(row["score_bps"], 2),
        percentile=_clean_float(percentile, 1),
        tier=str(row["tier"]),
        in_liquid_100=bool(row["in_liquid_100"]),
        ret_1d_pct=_clean_float(row["ret_1d_pct"], 2),
        ret_5d_pct=_clean_float(row["ret_5d_pct"], 2),
        ret_60d_pct=_clean_float(row["ret_60d_pct"], 2),
        vol_60d_pct=_clean_float(row["vol_60d_pct"], 2),
    )


def get_v4_rankings(top: int = 20, universe: str = "liquid"):
    snap = _v4_archive_snapshot()
    policy = snap["policy"]
    df = snap["frame"]
    if universe == "liquid":
        sub = df[df["in_liquid_100"]].sort_values("liquid_rank")
        rank_col = "liquid_rank"
    elif universe == "bist30":
        sub = df[df["symbol"].isin(BIST30_SYMBOLS)].sort_values("all_rank").reset_index(drop=True)
        sub["b30_rank"] = np.arange(1, len(sub) + 1)
        rank_col = "b30_rank"
    elif universe == "all":
        sub = df.sort_values("all_rank")
        rank_col = "all_rank"
    else:
        raise ValueError("universe 'liquid', 'bist30' veya 'all' olmalıdır")

    chosen = sub.head(max(1, min(int(top), len(sub))))
    items = [_v4_item(row, row[rank_col], len(sub)) for _, row in chosen.iterrows()]
    return dict(
        variant="v4",
        model=policy["model"],
        status="primary_research",
        trade_enabled=V4_TRADING_ENABLED,
        horizon_label=f"{policy['horizon']} seans (~2 hafta)",
        as_of=snap["as_of"],
        source=snap["source"],
        universe=universe,
        universe_size=int(len(sub)),
        policy_top=int(policy["top"]),
        policy_keep=int(policy["keep"]),
        disclaimer="Göreceli sıralama araştırma amaçlıdır. Otomatik işlem kapalıdır. Yatırım tavsiyesi değildir.",
        items=items,
    )


def get_v4_symbol_ranking(symbol: str):
    code = resolve(symbol)
    snap = _v4_archive_snapshot()
    df = snap["frame"]
    match = df[df["symbol"] == code]
    if match.empty:
        raise ValueError("Sembol V4 arşivinde bulunamadı")
    row = match.iloc[0]
    liquid_rank = int(row["liquid_rank"]) if row["in_liquid_100"] else None
    liquid_count = int(df["in_liquid_100"].sum())
    all_rank = int(row["all_rank"])
    return dict(
        variant="v4",
        model=snap["policy"]["model"],
        trade_enabled=V4_TRADING_ENABLED,
        as_of=snap["as_of"],
        source=snap["source"],
        horizon_sessions=int(snap["policy"]["horizon"]),
        policy_top=int(snap["policy"]["top"]),
        policy_keep=int(snap["policy"]["keep"]),
        all_rank=all_rank,
        all_count=len(df),
        liquid_rank=liquid_rank,
        liquid_count=liquid_count,
        universe="liquid" if liquid_rank is not None else "all",
        item=_v4_item(row, liquid_rank or all_rank, liquid_count if liquid_rank is not None else len(df)),
    )


def v4_analyze_symbol(symbol: str) -> dict:
    """Expose the same ranks as /rankings/v4/{symbol}, without simulated class probabilities."""
    ranking = get_v4_symbol_ranking(symbol)
    item = ranking["item"]
    ticker = item["symbol"] + ".IS"
    try:
        _, kap = lookup(ticker, pd.Timestamp(ranking["as_of"]), None, enable=False)
    except (OSError, ValueError, KeyError):
        kap = None

    return {
        "model_mode": "ranking",
        "model_variant": "v4",
        "trade_enabled": ranking["trade_enabled"],
        "symbol": ticker,
        "as_of": ranking["as_of"],
        "source": ranking["source"],
        "horizon_days": ranking["horizon_sessions"],
        "all_rank": ranking["all_rank"],
        "all_count": ranking["all_count"],
        "liquid_rank": ranking["liquid_rank"],
        "liquid_count": ranking["liquid_count"],
        "score_bps": item["score_bps"],
        "tier": item["tier"],
        "current_price": item["price"],
        "change_percent": item["ret_1d_pct"],
        "ret_5d_pct": item["ret_5d_pct"],
        "ret_60d_pct": item["ret_60d_pct"],
        "vol_60d_pct": item["vol_60d_pct"],
        "news_status": "not_used_in_v4",
        "kap": kap,
    }


@lru_cache(maxsize=1)
def _v3_archive_snapshot_cached():
    """Score the latest bar in data/intraday/v3 (experimental 60-minute cost-adjusted ranker)."""
    booster, policy = load_v3_assets()
    x_path = V3_DATA / "x.npy"
    rows_path = V3_DATA / "rows.npz"
    cols_path = V3_DATA / "columns.json"
    codes_path = V3_DATA / "codes.json"
    if not all(p.is_file() for p in (x_path, rows_path, cols_path, codes_path)):
        raise RankingUnavailable("V3 5-dakikalık veri matrisi bulunamadı")
    names = json.loads(cols_path.read_text(encoding="utf-8"))
    if names != policy["columns"]:
        raise RankingUnavailable("V3 özellik sözleşmesi uyuşmuyor")
    codes = json.loads(codes_path.read_text(encoding="utf-8"))
    rows = dict(np.load(rows_path))
    x = np.load(x_path, mmap_mode="r")

    last_t = int(rows["t"].max())
    idx = np.flatnonzero(rows["t"] == last_t)
    x_bar = np.asarray(x[idx])
    raw = booster.predict(x_bar, num_threads=2)
    prices = rows["price"][idx].astype(float)
    rt_cost = 2.0 * v3_side_cost(prices)
    net = raw - rt_cost if policy.get("mode") == "net_of_cost" else raw

    day = pd.Timestamp(rows["date"][idx[0]].astype("datetime64[D]"))
    slot = int(rows["slot"][idx[0]])
    bar_ts = day + pd.Timedelta(minutes=600 + 5 * slot)

    gates = policy.get("gates", {})
    q90 = float(gates.get("q90", np.inf))
    q95 = float(gates.get("q95", np.inf))

    df = pd.DataFrame(dict(
        symbol=[codes[int(s)] for s in rows["s"][idx]],
        price=prices,
        turnover=rows["turnover"][idx].astype(float),
        raw_score_bps=raw * 1e4,
        cost_bps=rt_cost * 1e4,
        net_score_bps=net * 1e4,
        passes_q90=net >= q90,
        passes_q95=net >= q95,
        ret_60m_pct=x_bar[:, names.index("ret_12")] * 100.0,
        since_open_pct=x_bar[:, names.index("since_open")] * 100.0,
    ))
    df = df[np.isfinite(df["turnover"]) & np.isfinite(df["net_score_bps"])].copy()
    df["liq_rank"] = df["turnover"].rank(ascending=False, method="first")
    df["in_liquid_150"] = df["liq_rank"] <= V3_LIQUID
    df = df.sort_values("net_score_bps", ascending=False).reset_index(drop=True)
    df["all_rank"] = np.arange(1, len(df) + 1)
    liq_idx = df.index[df["in_liquid_150"]]
    df["liquid_rank"] = np.nan
    df.loc[liq_idx, "liquid_rank"] = np.arange(1, len(liq_idx) + 1)
    return dict(as_of=bar_ts.isoformat(), source="archive", policy=policy, frame=df)


def _v3_archive_snapshot():
    with _V3_LOCK:
        return _v3_archive_snapshot_cached()


def get_v3_rankings(top: int = 15, universe: str = "liquid"):
    snap = _v3_archive_snapshot()
    policy = snap["policy"]
    df = snap["frame"]
    if universe == "liquid":
        sub = df[df["in_liquid_150"]].sort_values("liquid_rank")
        rank_col = "liquid_rank"
    elif universe == "bist30":
        sub = df[df["symbol"].isin(set(BIST30_SYMBOLS))].sort_values("net_score_bps", ascending=False).reset_index(drop=True)
        sub["b30_rank"] = np.arange(1, len(sub) + 1)
        rank_col = "b30_rank"
    elif universe == "all":
        sub = df.sort_values("all_rank")
        rank_col = "all_rank"
    else:
        raise ValueError("universe 'liquid', 'bist30' veya 'all' olmalıdır")

    chosen = sub.head(max(1, min(int(top), len(sub))))
    items = [
        dict(
            rank=int(row[rank_col]),
            symbol=str(row["symbol"]),
            price=_clean_float(row["price"], 4),
            score_bps=_clean_float(row["net_score_bps"], 2),
            raw_score_bps=_clean_float(row["raw_score_bps"], 2),
            cost_bps=_clean_float(row["cost_bps"], 2),
            passes_q90=bool(row["passes_q90"]),
            passes_q95=bool(row["passes_q95"]),
            in_liquid_150=bool(row["in_liquid_150"]),
            ret_60m_pct=_clean_float(row["ret_60m_pct"], 2),
            since_open_pct=_clean_float(row["since_open_pct"], 2),
        )
        for _, row in chosen.iterrows()
    ]
    return dict(
        variant="v3",
        model=policy["model"],
        status="experimental_60m",
        trade_enabled=bool(policy["trade"]),
        horizon_label="60 dakika (seans içi, deneysel)",
        as_of=snap["as_of"],
        source=snap["source"],
        universe=universe,
        universe_size=int(len(sub)),
        policy_top=int(policy["top"]),
        policy_keep=None,
        disclaimer="Deneysel 60 dk sıralama: maliyet sonrası net negatif olduğu için trade_enabled=false. Yatırım tavsiyesi değildir.",
        items=items,
    )


def get_models_status():
    from ..ensemble import serving_variant
    out = dict(active_variant=serving_variant(), models={})
    for key, loader in (("v4", load_v4_assets), ("v3", load_v3_assets)):
        try:
            _, pol = loader()
            out["models"][key] = dict(
                available=True,
                model=pol["model"],
                trade_enabled=V4_TRADING_ENABLED if key == "v4" else bool(pol["trade"]),
                top=int(pol["top"]),
                keep=pol.get("keep"),
                sha256=pol["sha256"]["model.txt"],
            )
        except RankingUnavailable as exc:
            out["models"][key] = dict(available=False, error=str(exc))
    return out


def clear_caches():
    load_v4_assets.cache_clear()
    load_v3_assets.cache_clear()
    _v4_archive_snapshot_cached.cache_clear()
    _v3_archive_snapshot_cached.cache_clear()
