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


def _fetch_batch_levels(indices: List[dict]) -> dict[str, tuple[float, str]]:
    """东财批量点位接口（GitHub 出口可用），返回 {code: (点位, 日期)}。

    这个接口一次请求覆盖全部指数，与会被断连的历史接口不同，用来在增量
    抓取失败时补一个真实当日点位，避免整段历史被 ETF 代理短序列覆盖。
    """
    secids: dict[str, str] = {}
    for cfg in indices:
        sid = _eastmoney_secid(str(cfg["code"]))
        if sid:
            secids[sid] = str(cfg["code"])
    if not secids:
        return {}
    resp = requests.get(
        "https://push2.eastmoney.com/api/qt/ulist.np/get",
        params={"secids": ",".join(secids), "fields": "f2,f12,f13,f124"},
        headers=_UA,
        timeout=30,
    )
    resp.raise_for_status()
    levels: dict[str, tuple[float, str]] = {}
    for row in (((resp.json().get("data") or {}).get("diff")) or []):
        sid = f"{row.get('f13')}.{row.get('f12')}"
        code = secids.get(sid)
        raw = row.get("f2")
        if not code or raw in (None, "-", "", 0):
            continue
        ts = row.get("f124")
        as_of = (
            dt.datetime.fromtimestamp(float(ts), dt.timezone(dt.timedelta(hours=8)))
            .date().isoformat()
            if ts else ""
        )
        levels[code] = (round(float(raw) / 100, 2), as_of)
    return levels


def _load_existing(path: Path) -> pd.DataFrame:
    """读取已有历史；不存在或格式异常时返回空表。"""
    if not path.exists():
        return pd.DataFrame(columns=["date", "close"])
    try:
        df = pd.read_csv(path, parse_dates=["date"])
        return df[["date", "close"]].dropna().sort_values("date")
    except Exception:  # noqa: BLE001
        return pd.DataFrame(columns=["date", "close"])


def _merge_prices(existing: pd.DataFrame, incoming: pd.DataFrame) -> pd.DataFrame:
    """把新数据并入已有历史，按日期去重（新值覆盖旧值），按日期排序。"""
    if existing.empty:
        base = incoming
    elif incoming.empty:
        base = existing
    else:
        base = pd.concat([existing, incoming], ignore_index=True)
    base = base.drop_duplicates(subset="date", keep="last").sort_values("date")
    return base[["date", "close"]].reset_index(drop=True)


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


# 已有历史最后日期距今天数 <= 此值则视为已覆盖最近交易日，跳过抓取。
# 周末/节假日不交易，用天数容差避免每天空跑并对历史接口发无谓请求。
FRESH_DAYS = 4


def main() -> None:
    indices = _rotate_for_today(
        [cfg for cfg in load_indices() if cfg.get("class") == "CN_CSI"]
    )
    if not indices:
        raise SystemExit("config/indices.yaml 未配置任何 CN_CSI 指数")
    print(f"[CN_CSI] 共 {len(indices)} 个指数（按日期轮转起点，避免固定末尾）")

    today = dt.date.today()
    full_start = today - dt.timedelta(days=365 * 15)
    # 批量真实点位只发一次请求，供增量失败时补当日点位。
    try:
        batch_levels = _fetch_batch_levels(indices)
        print(f"[CN_CSI] 批量真实点位 {len(batch_levels)}/{len(indices)} 条")
    except Exception as exc:  # noqa: BLE001
        print(f"[CN_CSI] 批量点位接口失败：{exc}")
        batch_levels = {}

    ok = 0
    for cfg in indices:
        code = str(cfg["code"])
        price_symbol = str(cfg.get("price_symbol") or code)
        proxies = _candidate_proxies(cfg.get("etf_proxies", []))
        path = RAW_DIR / PRICE_FILENAME.format(code=code)
        existing = _load_existing(path)

        # 已有历史且已覆盖最近交易日 → 跳过，零外部请求。
        if not existing.empty:
            last_date = existing["date"].max().date()
            if (today - last_date).days <= FRESH_DAYS:
                ok += 1
                print(f"[CN_CSI] {code} 已是最新（{last_date}），跳过")
                continue
            # 增量起点：已有最后日期的次日；历史缺失则走全量初始化。
            req_start = last_date + dt.timedelta(days=1)
        else:
            req_start = full_start

        print(f"[CN_CSI] {code} 增量起点 {req_start}")
        incoming = pd.DataFrame(columns=["date", "close"])
        source = ""
        try:
            try:
                _throttle()
                incoming = _fetch_via_akshare(price_symbol, req_start)
                source = "akshare"
            except Exception as exc:  # noqa: BLE001
                print(f"  akshare 失败: {exc}")
                # 东财历史直连重试；SH000978 这类无 ETF 代理的指数靠它兜底。
                for attempt in range(1, MAX_DIRECT_ATTEMPTS + 1):
                    try:
                        _throttle()
                        incoming = _fetch_via_eastmoney_direct(code, req_start)
                        source = "eastmoney-direct"
                        break
                    except Exception as direct_exc:  # noqa: BLE001
                        print(f"  东财直连第 {attempt}/{MAX_DIRECT_ATTEMPTS} 次失败: {direct_exc}")
                        if attempt < MAX_DIRECT_ATTEMPTS:
                            time.sleep(BACKOFF * attempt)
                if incoming.empty:
                    # 历史源全挂：用批量真实点位补当日一个点（不覆盖历史）。
                    level = batch_levels.get(code)
                    if level and level[1]:
                        incoming = pd.DataFrame(
                            [{"date": pd.to_datetime(level[1]), "close": level[0]}]
                        )
                        source = "batch-level"
                        print(f"  历史源失败，批量点位补当日 {level[1]} = {level[0]}")
                    elif proxies:
                        # 批量点位也没有时才用 ETF 代理，且只取增量区间。
                        # 不再试探 price_symbol：A 股指数代码在 Yahoo 上不存在，
                        # 只会产生 HTTP 404 / "possibly delisted" 噪音。
                        incoming = _fetch_via_yfinance(proxies, req_start)
                        source = "yfinance"
        except Exception as exc:  # noqa: BLE001
            # 所有源都失败时保留已有历史，不中断整条数据管线。
            print(f"  行情获取失败，沿用已有数据：{exc}")

        if incoming.empty:
            if existing.empty:
                print("  无历史且所有源失败，跳过")
            else:
                ok += 1
                print("  沿用已有历史（未新增数据）")
            continue

        merged = _merge_prices(existing, incoming)
        merged.to_csv(path, index=False)
        ok += 1
        added = len(merged) - len(existing)
        print(f"  行情 +{added} 条（共 {len(merged)}），来源 {source}")

    print(f"[CN_CSI] 完成，成功 {ok}/{len(indices)}")


if __name__ == "__main__":
    main()
