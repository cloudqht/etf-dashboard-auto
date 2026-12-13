"""Fetch CSI index daily prices via akshare/yfinance."""

from __future__ import annotations

import datetime as dt
import time
from math import gcd
from pathlib import Path
from typing import Iterable, List

import akshare as ak
import pandas as pd
import requests
import yfinance as yf

try:
    from .common import ensure_data_dir, load_indices
except ImportError:  # pragma: no cover - direct execution fallback
    import sys

    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from scripts.common import ensure_data_dir, load_indices  # type: ignore


RAW_DIR = ensure_data_dir("raw", "cn_csi")
PRICE_FILENAME = "{code}_price.csv"

# 东财 push2 对连续高频请求会临时限流（约 30 次窗口）。相邻请求强制间隔，
# 失败时改用东财历史直连接口重试，两个东财源都失败才回退 yfinance。
REQUEST_INTERVAL = 1.5   # 相邻东财请求最小间隔（秒）
MAX_DIRECT_ATTEMPTS = 3  # 单只指数直连重试次数
BACKOFF = 2.0            # 直连重试退避基数（秒）
EASTMONEY_KLINE_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
_UA = {"User-Agent": "Mozilla/5.0", "Referer": "https://quote.eastmoney.com/"}
_last_request_ts = 0.0


def _throttle() -> None:
    global _last_request_ts
    wait = REQUEST_INTERVAL - (time.monotonic() - _last_request_ts)
    if wait > 0:
        time.sleep(wait)
    _last_request_ts = time.monotonic()


def _eastmoney_secid(code: str) -> str | None:
    if code.startswith("CSI"):
        return f"2.{code[3:]}"
    if code.startswith("SH"):
        return f"1.{code[2:]}"
    if code.startswith("SZ"):
        return f"0.{code[2:]}"
    return None


def _fetch_via_eastmoney_direct(code: str, start: dt.date) -> pd.DataFrame:
    """东财历史 K 线直连，作为 akshare 限流时的可控重试源。"""
    secid = _eastmoney_secid(code)
    if not secid:
        raise RuntimeError(f"无法映射到东财 secid: {code}")
    resp = requests.get(
        EASTMONEY_KLINE_URL,
        params={
            "secid": secid,
            "fields1": "f1,f2,f3",
            "fields2": "f51,f52,f53",
            "klt": "101",
            "fqt": "0",
            "beg": start.strftime("%Y%m%d"),
            "end": "20500101",
            "lmt": "10000",
        },
        headers=_UA,
        timeout=30,
    )
    resp.raise_for_status()
    klines = ((resp.json().get("data") or {}).get("klines")) or []
    if not klines:
        raise RuntimeError("东财历史接口返回空")
    rows = [
        {"date": pd.to_datetime(parts[0]), "close": float(parts[2])}
        for parts in (line.split(",") for line in klines)
    ]
    df = pd.DataFrame(rows).sort_values("date")
    return df[["date", "close"]]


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
                _throttle()
                price_df = _fetch_via_akshare(price_symbol, start_date)
                source = "akshare"
            except Exception as exc:  # noqa: BLE001
                print(f"  akshare 失败: {exc}")
                # 东财历史直连重试；SH000978 这类无 ETF 代理的指数靠它兜底。
                price_df = None
                for attempt in range(1, MAX_DIRECT_ATTEMPTS + 1):
                    try:
                        _throttle()
                        price_df = _fetch_via_eastmoney_direct(code, start_date)
                        source = "eastmoney-direct"
                        break
                    except Exception as direct_exc:  # noqa: BLE001
                        print(f"  东财直连第 {attempt}/{MAX_DIRECT_ATTEMPTS} 次失败: {direct_exc}")
                        if attempt < MAX_DIRECT_ATTEMPTS:
                            time.sleep(BACKOFF * attempt)
                if price_df is None:
                    print("  东财两源均失败，回退 yfinance ETF 代理")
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
