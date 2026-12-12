"""Fetch the *real* index level for every tracked index.

指数历史价格文件（data/raw/...）用于计算回撤，可能是 ETF 代理净值，不能当成
指数点位展示。本脚本单独维护一份真实点位快照：

- A 股 / 中证指数：东方财富批量行情接口（secid 映射见 _eastmoney_secid）
- 港股 / 海外指数：Yahoo chart 与腾讯行情的直接 HTTP 接口，避开 yfinance 限流

输出：
- data/raw/hk_hsi|us_index/<code>_price.csv  Yahoo 源近 10 年收盘价（算回撤用）
- data/processed/quotes.csv                 全部指数的真实点位，供 compute_metrics.py 展示
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Dict, Tuple
from urllib.parse import quote

import pandas as pd
import requests

try:
    from .common import DATA_ROOT, ensure_data_dir, load_indices
except ImportError:  # pragma: no cover - direct execution fallback
    import sys

    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from scripts.common import DATA_ROOT, ensure_data_dir, load_indices  # type: ignore


PRICE_DIRS = {
    "HK_HSI": ("raw", "hk_hsi"),
    "US_INDEX": ("raw", "us_index"),
}
QUOTES_PATH = DATA_ROOT / "processed" / "quotes.csv"

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
YAHOO_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    "?range=10y&interval=1d"
)
TENCENT_URL = "https://qt.gtimg.cn/q={symbol}"
EASTMONEY_URL = "https://push2.eastmoney.com/api/qt/ulist.np/get"
CN_TZ = dt.timezone(dt.timedelta(hours=8))


def _eastmoney_secid(code: str) -> str | None:
    """项目指数代码 → 东方财富 secid（市场.代码）。"""
    if code.startswith("CSI"):      # CSIH30533 / CSI931079 等中证自定义指数
        return f"2.{code[3:]}"
    if code.startswith("SH"):       # 上证 / 中证主指数
        return f"1.{code[2:]}"
    if code.startswith("SZ"):       # 深证 / 国证指数
        return f"0.{code[2:]}"
    return None


def _fetch_eastmoney(secids: Dict[str, str]) -> Dict[str, Tuple[float, str]]:
    """批量取真实指数点位，返回 {code: (点位, 日期)}。"""
    resp = requests.get(
        EASTMONEY_URL,
        params={"secids": ",".join(secids), "fields": "f2,f12,f13,f14,f124"},
        headers={"User-Agent": UA, "Referer": "https://quote.eastmoney.com/"},
        timeout=30,
    )
    resp.raise_for_status()
    diff = ((resp.json().get("data") or {}).get("diff") or [])

    levels: Dict[str, Tuple[float, str]] = {}
    for row in diff:
        secid = f"{row.get('f13')}.{row.get('f12')}"
        code = secids.get(secid)
        raw = row.get("f2")
        if not code or raw in (None, "-", "", 0):
            continue
        # 东财指数点位按 100 倍整数下发，例如 561042 → 5610.42
        close = round(float(raw) / 100, 2)
        ts = row.get("f124")
        as_of = (
            dt.datetime.fromtimestamp(float(ts), CN_TZ).date().isoformat()
            if ts else ""
        )
        levels[code] = (close, as_of)
    return levels


def _fetch_yahoo(symbol: str) -> pd.DataFrame:
    url = YAHOO_URL.format(symbol=quote(symbol, safe="^"))
    resp = requests.get(url, headers={"User-Agent": UA}, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    result = (payload.get("chart") or {}).get("result")
    if not result:
        raise ValueError("Yahoo 未返回 chart.result")

    data = result[0]
    timestamps = data.get("timestamp") or []
    quotes = ((data.get("indicators") or {}).get("quote") or [{}])[0]
    closes = quotes.get("close") or []

    rows = []
    for ts, close in zip(timestamps, closes):
        if close is None:
            continue
        date = dt.datetime.fromtimestamp(float(ts), dt.timezone.utc).date().isoformat()
        rows.append({"date": date, "close": round(float(close), 4)})

    if not rows:
        raise ValueError("Yahoo 返回空行情")

    frame = pd.DataFrame(rows)
    return frame.drop_duplicates(subset=["date"], keep="last").sort_values("date")


def _fetch_tencent(symbol: str) -> Tuple[float, str]:
    resp = requests.get(
        TENCENT_URL.format(symbol=symbol),
        headers={"User-Agent": UA, "Referer": "https://gu.qq.com"},
        timeout=30,
    )
    resp.raise_for_status()
    resp.encoding = "gbk"

    for part in resp.text.split(";"):
        if '="' not in part:
            continue
        body = part.split('="', 1)[1].rstrip('"')
        fields = body.split("~")
        if len(fields) < 31:
            continue
        try:
            close = float(fields[3])
        except (TypeError, ValueError):
            continue
        as_of = fields[30].strip().replace("/", "-").split(" ")[0]
        return round(close, 4), as_of
    raise ValueError("腾讯行情未返回有效数据")


def _load_existing() -> Dict[str, dict]:
    if not QUOTES_PATH.exists():
        return {}
    df = pd.read_csv(QUOTES_PATH, dtype={"code": str})
    return {
        str(row["code"]): {"close": row["close"], "as_of": row["as_of"]}
        for _, row in df.iterrows()
    }


def refresh() -> tuple[int, int]:
    """刷新点位快照，返回 (本次成功数, 快照总条数)。"""
    QUOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_existing()
    ok = 0

    # 1) 东方财富批量取 A 股 / 中证指数的真实点位（一次请求覆盖全部）。
    secids: Dict[str, str] = {}
    for cfg in load_indices():
        sid = _eastmoney_secid(str(cfg["code"]))
        if sid:
            secids[sid] = str(cfg["code"])
    try:
        for code, (close, as_of) in _fetch_eastmoney(secids).items():
            existing[code] = {"close": close, "as_of": as_of}
            print(f"[quotes] {code} {close} ({as_of}) 东财")
            ok += 1
    except Exception as exc:  # noqa: BLE001
        print(f"[quotes] 东财批量点位获取失败：{exc}")

    # 2) 港股 / 海外指数点位，并顺带落盘历史价格文件（算回撤用）。
    for cfg in load_indices():
        symbol = cfg.get("quote_symbol")
        if not symbol:
            continue

        code = str(cfg["code"])
        source = str(cfg.get("quote_source") or "yahoo").lower()
        try:
            if source == "yahoo":
                frame = _fetch_yahoo(str(symbol))
                segments = PRICE_DIRS.get(str(cfg.get("class")))
                if segments:
                    price_path = ensure_data_dir(*segments) / f"{code}_price.csv"
                    frame.to_csv(price_path, index=False)
                last = frame.iloc[-1]
                close = float(last["close"])
                as_of = str(last["date"])
            elif source == "tencent":
                close, as_of = _fetch_tencent(str(symbol))
                # 腾讯只提供最新点位；如配置了 history_symbol，用 Yahoo 的
                # ETF 历史近似补出回撤所需的收盘价序列。
                history_symbol = cfg.get("history_symbol")
                segments = PRICE_DIRS.get(str(cfg.get("class")))
                if history_symbol and segments:
                    try:
                        history = _fetch_yahoo(str(history_symbol))
                        history.to_csv(
                            ensure_data_dir(*segments) / f"{code}_price.csv", index=False
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"[quotes] {code} 历史行情回填失败：{exc}")
            else:
                raise ValueError(f"未知 quote_source: {source}")

            existing[code] = {"close": round(close, 4), "as_of": as_of}
            print(f"[quotes] {code} {close} ({as_of})")
            ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"[quotes] {code} 获取失败：{exc}")

    records = [
        {"code": code, "close": item["close"], "as_of": item["as_of"]}
        for code, item in sorted(existing.items())
    ]
    pd.DataFrame(records).to_csv(QUOTES_PATH, index=False)
    print(f"最新点位已写入 {QUOTES_PATH}（{len(records)} 条）")
    return ok, len(records)


def main() -> None:
    ok, total = refresh()
    if not ok and not total:
        raise SystemExit("未获取到任何行情，quotes.csv 未更新")


if __name__ == "__main__":
    main()
