"""Aggregate price & valuation data to compute dashboard metrics."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

try:
    from .common import DATA_ROOT, clean_isolated_spikes, ensure_data_dir, load_indices
except ImportError:  # pragma: no cover - direct execution fallback
    import sys

    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from scripts.common import DATA_ROOT, clean_isolated_spikes, ensure_data_dir, load_indices  # type: ignore


PRICE_DIRS = {
    "CN_CSI": DATA_ROOT / "raw" / "cn_csi",
    "HK_HSI": DATA_ROOT / "raw" / "hk_hsi",
    "US_INDEX": DATA_ROOT / "raw" / "us_index",
}

DJEVA_DIR = DATA_ROOT / "raw" / "djeva"
PROCESSED_DIR = ensure_data_dir("processed")
METRICS_FILE = PROCESSED_DIR / "metrics.csv"
QUOTES_FILE = PROCESSED_DIR / "quotes.csv"


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["date"])


def _ten_year_window(series: pd.Series) -> pd.Series:
    if series.empty:
        return series
    series = series.sort_index()
    last_date = series.index.max()
    cutoff = last_date - pd.DateOffset(years=10)
    window = series[series.index >= cutoff]
    return window if not window.empty else series


def _percentile(series: pd.Series) -> Optional[float]:
    series = series.dropna()
    if series.empty:
        return None
    series = series.sort_index()
    window = _ten_year_window(series)
    current = window.iloc[-1]
    percentile = (window <= current).sum() / len(window) * 100.0
    return float(np.clip(percentile, 0.0, 100.0))


def _current(series: pd.Series) -> Optional[float]:
    series = series.dropna()
    if series.empty:
        return None
    series = series.sort_index()
    value = series.iloc[-1]
    return float(value)


def _load_quotes() -> dict[str, float]:
    """读取 fetch_global_quotes.py 生成的港美股最新点位。"""
    if not QUOTES_FILE.exists():
        return {}
    df = pd.read_csv(QUOTES_FILE, dtype={"code": str})
    if "code" not in df.columns or "close" not in df.columns:
        return {}
    return {
        str(code): float(close)
        for code, close in zip(df["code"], df["close"])
        if pd.notna(close)
    }


def _drawdown(price: pd.Series) -> Optional[float]:
    price = price.dropna()
    if price.empty:
        return None
    price = price.sort_index()
    window = _ten_year_window(price)
    rolling_max = window.cummax()
    dd = 1.0 - window / rolling_max
    return float(np.clip(dd.iloc[-1], 0.0, 1.0))


def _load_price(cfg: dict[str, object]) -> pd.DataFrame:
    market = cfg.get("class")
    if market not in PRICE_DIRS:
        raise ValueError(f"未知市场分类: {market}")
    path = PRICE_DIRS[market] / f"{cfg['code']}_price.csv"
    df = _read_csv(path)
    if not df.empty:
        df = df.sort_values("date")
        # Repair isolated ETF split/dividend spikes before any metric is derived,
        # so drawdown/Pain scores reflect real trends. Raw CSV stays untouched.
        if "close" in df.columns:
            cleaned = clean_isolated_spikes(df["close"].tolist())
            df["close"] = cleaned
        df.set_index("date", inplace=True, drop=False)
    return df


def _load_valuation(cfg: dict[str, object]) -> pd.DataFrame:
    path = DJEVA_DIR / f"{cfg['code']}_valuation.csv"
    df = _read_csv(path)
    if df.empty:
        return df
    df = df.sort_values("date")
    df.set_index("date", inplace=True, drop=False)
    numeric_cols = [
        "pe",
        "pb",
        "pe_percentile",
        "pb_percentile",
        "dividend_yield",
        "roe",
        "bond_yield",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _refresh_quotes() -> None:
    """刷新真实点位快照。

    A 股点位整体拉取失败时不再静默沿用旧快照（否则 run 绿但页面是上周五的
    点位，2026-12-15 事故），而是让本次任务失败，避免提交过期数据。
    """
    try:
        try:
            from . import fetch_global_quotes as quotes_feed
        except ImportError:  # 直接执行脚本时
            import sys

            sys.path.append(str(Path(__file__).resolve().parent.parent))
            from scripts import fetch_global_quotes as quotes_feed  # type: ignore
        ok, total = quotes_feed.refresh()
        print(f"[metrics] 点位快照刷新 {ok} 条，共 {total} 条")
    except Exception as exc:  # noqa: BLE001
        print(f"::error::[metrics] 点位刷新失败，中止本次更新：{exc}")
        raise


def main() -> None:
    _refresh_quotes()
    indices = load_indices()
    quotes = _load_quotes()
    records: list[dict[str, object]] = []

    for cfg in indices:
        code = cfg["code"]
        valuation = _load_valuation(cfg)
        prices = _load_price(cfg)

        if valuation.empty:
            print(f"[metrics] 缺少估值数据: {code}")
        if prices.empty:
            print(f"[metrics] 缺少行情数据: {code}")

        pe_pct = None
        if "pe_percentile" in valuation.columns:
            pe_pct = _current(valuation.get("pe_percentile", pd.Series(dtype=float)))
            if pe_pct is not None:
                pe_pct = float(pe_pct) * 100.0
        if pe_pct is None:
            pe_pct = _percentile(valuation.get("pe", pd.Series(dtype=float)))

        pb_pct = None
        if "pb_percentile" in valuation.columns:
            pb_pct = _current(valuation.get("pb_percentile", pd.Series(dtype=float)))
            if pb_pct is not None:
                pb_pct = float(pb_pct) * 100.0
        if pb_pct is None:
            pb_pct = _percentile(valuation.get("pb", pd.Series(dtype=float)))

        price_series = prices.get("close", pd.Series(dtype=float))
        drawdown = _drawdown(price_series)
        price_latest = _current(price_series)
        # 指数点位优先取 quotes.csv（港美股为官方指数点位），
        # 本地行情文件只作为回退；这样用 ETF 历史近似回撤时不会把 ETF 价格当点位。
        quote_value = quotes.get(code)
        index_value = quote_value if quote_value is not None else price_latest

        pe_current = _current(valuation.get("pe", pd.Series(dtype=float)))
        pb_current = _current(valuation.get("pb", pd.Series(dtype=float)))
        div_current = _current(valuation.get("dividend_yield", pd.Series(dtype=float)))
        roe_current = _current(valuation.get("roe", pd.Series(dtype=float)))

        eva_type = None
        eva_type_int = None
        bond_yield = None
        if not valuation.empty:
            last = valuation.iloc[-1]
            eva_type = last.get("eva_type")
            eva_type_int = last.get("eva_type_int")
            bond_yield = last.get("bond_yield")

        records.append(
            {
                "index_code": code,
                "pe_pct": pe_pct,
                "pb_pct": pb_pct,
                "drawdown": drawdown,
                "index_value": index_value,
                "pe_current": pe_current,
                "pb_current": pb_current,
                "dividend_current": div_current,
                "roe_current": roe_current,
                "eva_type": eva_type,
                "eva_type_int": eva_type_int,
                "bond_yield": bond_yield,
            }
        )

    metrics = pd.DataFrame(records)
    metrics.to_csv(METRICS_FILE, index=False)
    print(f"指标文件已生成: {METRICS_FILE} ({len(metrics)} 条记录)")


if __name__ == "__main__":
    main()
