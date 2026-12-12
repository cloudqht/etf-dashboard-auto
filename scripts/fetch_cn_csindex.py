"""Fetch CSI index daily prices via akshare/yfinance."""

from __future__ import annotations

import datetime as dt
from math import gcd
from pathlib import Path
from typing import Iterable, List

import akshare as ak
import pandas as pd
import yfinance as yf

try:
    from .common import ensure_data_dir, load_indices
except ImportError:  # pragma: no cover - direct execution fallback
    import sys

    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from scripts.common import ensure_data_dir, load_indices  # type: ignore


RAW_DIR = ensure_data_dir("raw", "cn_csi")
PRICE_FILENAME = "{code}_price.csv"


def _akshare_symbol(symbol: str) -> str:
    return symbol.lower()


def _fetch_via_akshare(symbol: str, start: dt.date) -> pd.DataFrame:
    # akshare 1.20.44 起 stock_zh_index_daily_em 更名为 index_zh_daily_em，
    # 两个版本都兼容，CI（旧版）与本地（新版）均可运行。
    fn = getattr(ak, "index_zh_daily_em", None) or getattr(ak, "stock_zh_index_daily_em")
    df = fn(symbol=_akshare_symbol(symbol))
    if df.empty:
        raise RuntimeError("akshare 返回空结果")
    df = df.rename(columns={"date": "date", "close": "close"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.loc[df["date"] >= pd.Timestamp(start)].sort_values("date")
    return df[["date", "close"]]


def _fetch_via_yfinance(symbols: Iterable[str], start: dt.date) -> pd.DataFrame:
    for symbol in symbols:
        if not symbol:
            continue
        try:
            df = yf.download(symbol, start=start.isoformat(), progress=False, auto_adjust=False)
            if df.empty:
                continue
            frame = df.reset_index()[["Date", "Close"]]
            frame.columns = ["date", "close"]
            frame["date"] = pd.to_datetime(frame["date"])
            frame = frame.loc[frame["date"] >= pd.Timestamp(start)].dropna(subset=["close"])
            if not frame.empty:
                frame = frame.sort_values("date")
                return frame
        except Exception:
            continue
    raise RuntimeError("yfinance 兜底失败")


def _candidate_proxies(raw: Iterable[str]) -> List[str]:
    return [symbol for symbol in raw if isinstance(symbol, str) and symbol]


def _rotate_for_today(
    items: List[dict],
    total: int | None = None,
    today: dt.date | None = None,
) -> List[dict]:
    """按日期轮转抓取顺序。

    东财 push2 在连续请求接近 30 次时会临时限流，被卡住的总是排在末尾的几个。
    固定顺序会让同一批指数长期拿不到新数据，这里按日期轮转起始位置：步长取
    ceil(n/5) 并保证与 n 互质，约 3 周即可把每个指数轮过一次末尾。
    """
    total = total if total else len(items)
    if total <= 1 or not items:
        return items

    step = max(1, (total + 4) // 5)
    while gcd(step, total) != 1:
        step += 1

    day = today or dt.date.today()
    offset = (day.toordinal() * step) % total
    return items[offset:] + items[:offset]


def main() -> None:
    indices = _rotate_for_today(
        [cfg for cfg in load_indices() if cfg.get("class") == "CN_CSI"]
    )
    if not indices:
        raise SystemExit("config/indices.yaml 未配置任何 CN_CSI 指数")
    print(f"[CN_CSI] 今日起点 {indices[0].get('code')}（按日期轮转，末尾限流位置每天后移）")

    start_date = dt.date.today() - dt.timedelta(days=365 * 15)
    ok = 0

    for cfg in indices:
        code = cfg["code"]
        price_symbol = str(cfg.get("price_symbol") or code)
        proxies = _candidate_proxies(cfg.get("etf_proxies", []))

        print(f"[CN_CSI] {code} -> {price_symbol}")
        try:
            try:
                price_df = _fetch_via_akshare(price_symbol, start_date)
                source = "akshare"
            except Exception as exc:  # noqa: BLE001
                print(f"  akshare 失败: {exc}")
                price_df = _fetch_via_yfinance([price_symbol, *proxies], start_date)
                source = "yfinance"
        except Exception as exc:  # noqa: BLE001
            # 行情源被限流时保留已有历史文件，不中断整条数据管线。
            print(f"  行情获取失败，沿用已有数据：{exc}")
            continue

        path = RAW_DIR / PRICE_FILENAME.format(code=code)
        price_df.to_csv(path, index=False)
        ok += 1
        print(f"  行情 {len(price_df)} 条，来源 {source}")

    print(f"[CN_CSI] 完成，成功 {ok}/{len(indices)}")


if __name__ == "__main__":
    main()
