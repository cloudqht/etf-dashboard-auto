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
import json
import time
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
# fetch_cn_csindex.py 在同一轮里先跑，成功时把 29 个真实点位落盘；这里优先复用，
# 只有快照缺失/过期/不全时才自己请求东财，并带重试。
BATCH_LEVELS_PATH = DATA_ROOT / "processed" / "cn_batch_levels.json"
CN_HISTORY_DIR = DATA_ROOT / "raw" / "cn_csi"
SNAPSHOT_MAX_AGE_HOURS = 6
EASTMONEY_RETRIES = 3
# 真实指数点位量纲下限（ETF 未复权净值多为 0.3~9），用于识别脏历史。
HISTORY_LEVEL_MIN_CLOSE = 50.0
HISTORY_LEVEL_MAX_AGE_DAYS = 7

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
YAHOO_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    "?range=10y&interval=1d"
)
TENCENT_URL = "https://qt.gtimg.cn/q={symbol}"
TENCENT_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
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


def _fetch_eastmoney(
    secids: Dict[str, str], fields: str = "f2,f12,f13,f124"
) -> Dict[str, Tuple[float, str]]:
    """批量取真实指数点位，返回 {code: (点位, 日期)}。"""
    resp = requests.get(
        EASTMONEY_URL,
        params={"secids": ",".join(secids), "fields": fields},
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


def _fetch_eastmoney_with_retry(secids: Dict[str, str]) -> Dict[str, Tuple[float, str]]:
    """东财批量点位带重试；交替 fields 规避偶发 502（2026-12-15 实测）。"""
    last: Exception | None = None
    for attempt in range(EASTMONEY_RETRIES):
        try:
            # 带 f14 的长参数与不带 f14 的短参数各试一次，服务端网关抖动时可绕过。
            fields = "f2,f12,f13,f124" if attempt % 2 == 0 else "f2,f12,f13,f14,f124"
            return _fetch_eastmoney(secids, fields=fields)
        except Exception as exc:  # noqa: BLE001
            last = exc
            print(
                f"[quotes] 东财批量点位第 {attempt + 1}/{EASTMONEY_RETRIES} 次失败：{exc}"
            )
            if attempt < EASTMONEY_RETRIES - 1:
                time.sleep(2 * (attempt + 1))
    assert last is not None
    raise last


def _load_batch_snapshot() -> Dict[str, Tuple[float, str]]:
    """复用 fetch_cn_csindex.py 落盘的批量点位，过期或异常则忽略。"""
    if not BATCH_LEVELS_PATH.exists():
        return {}
    try:
        payload = json.loads(BATCH_LEVELS_PATH.read_text(encoding="utf-8"))
        fetched = dt.datetime.fromisoformat(payload["fetched_at"])
        age_hours = (
            dt.datetime.now(dt.timezone.utc) - fetched
        ).total_seconds() / 3600
        if age_hours > SNAPSHOT_MAX_AGE_HOURS:
            print(f"[quotes] 批量点位快照过期（{age_hours:.1f} 小时），忽略")
            return {}
        levels = {
            str(code): (float(item["close"]), str(item["as_of"]))
            for code, item in (payload.get("levels") or {}).items()
            if item.get("as_of")
        }
        print(f"[quotes] 复用本轮批量点位快照 {len(levels)} 条")
        return levels
    except Exception as exc:  # noqa: BLE001
        print(f"[quotes] 批量点位快照读取失败：{exc}")
        return {}


def _load_history_levels(codes: set[str]) -> Dict[str, Tuple[float, str]]:
    """兜底：从本轮刷新后的指数历史末行取真实点位。

    2026-12-16：东财批量点位接口 3 次重试全部 502，但 fetch_cn_csindex.py 已用
    腾讯/中证稳定源把 29 个指数全量覆盖，历史末行就是当日真实点位（量纲为
    数百~上万）。只接受点位量级正常且日期新鲜的文件，ETF 净值量纲的脏历史跳过。
    """
    today = dt.date.today()
    levels: Dict[str, Tuple[float, str]] = {}
    for code in sorted(codes):
        path = CN_HISTORY_DIR / f"{code}_price.csv"
        if not path.exists():
            continue
        try:
            frame = pd.read_csv(path)
            if frame.empty:
                continue
            last = frame.iloc[-1]
            close = float(last["close"])
            day = pd.to_datetime(last["date"]).date()
        except Exception:  # noqa: BLE001
            continue
        if close < HISTORY_LEVEL_MIN_CLOSE:
            continue
        if abs((today - day).days) > HISTORY_LEVEL_MAX_AGE_DAYS:
            continue
        levels[code] = (round(close, 4), day.isoformat())
    return levels


def _expected_trading_date() -> str:
    """北京时间下最近一个应已有收盘点位的交易日（周末回退、盘中回退一天）。"""
    now = dt.datetime.now(CN_TZ)
    day = now.date()
    # 收盘后（15:30 之后）才认为当日点位齐备
    if now.hour * 60 + now.minute < 15 * 60 + 30:
        day -= dt.timedelta(days=1)
    while day.weekday() >= 5:  # 5=周六, 6=周日
        day -= dt.timedelta(days=1)
    return day.isoformat()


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


def _fetch_tencent_kline(symbol: str, years: int = 10) -> pd.DataFrame:
    """腾讯日 K 线（港股指数如 hkHSTECH），4 年一段拼接真实指数点位。

    2026-12-16：恒生科技用 Yahoo 的 3032.HK ETF 近似（净值 3.5xx），图上看起来
    像被归一化过；腾讯直接提供 hkHSTECH 真实点位（与点位快照 3556.93 一致）。
    """
    end = dt.date.today()
    start = end - dt.timedelta(days=365 * years)
    rows: list[dict] = []
    seg_start = start
    while seg_start < end:
        seg_end = min(seg_start + dt.timedelta(days=365 * 4), end)
        resp = requests.get(
            TENCENT_KLINE_URL,
            params={"param": f"{symbol},day,{seg_start},{seg_end},1000,qfq"},
            headers={"User-Agent": UA},
            timeout=30,
        )
        resp.raise_for_status()
        node = ((resp.json().get("data") or {}).get(symbol)) or {}
        kline = node.get("day") or node.get("qfqday") or []
        for item in kline:
            rows.append({"date": pd.to_datetime(item[0]).date().isoformat(), "close": float(item[2])})
        seg_start = seg_end + dt.timedelta(days=1)
    if not rows:
        raise ValueError(f"腾讯 K 线 {symbol} 无数据")
    frame = pd.DataFrame(rows).drop_duplicates(subset=["date"], keep="last")
    return frame.sort_values("date").reset_index(drop=True)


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
    expected_cn = set(secids.values())
    cn_levels = _load_batch_snapshot()
    missing = {sid: code for sid, code in secids.items() if code not in cn_levels}
    if missing:
        try:
            cn_levels.update(_fetch_eastmoney_with_retry(missing))
        except Exception as exc:  # noqa: BLE001
            print(f"[quotes] 东财批量点位重试后仍失败：{exc}")
            missing_codes = set(secids.values()) - set(cn_levels)
            fallback = _load_history_levels(missing_codes)
            if fallback:
                cn_levels.update(fallback)
                print(
                    f"[quotes] 改用指数历史末行兜底 {len(fallback)}/{len(missing_codes)} 条"
                )
    for code, (close, as_of) in cn_levels.items():
        if code not in expected_cn or not as_of:
            continue
        existing[code] = {"close": close, "as_of": as_of}
        print(f"[quotes] {code} {close} ({as_of}) 东财")
        ok += 1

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
                    price_path = ensure_data_dir(*segments) / f"{code}_price.csv"
                    try:
                        if str(cfg.get("history_source") or "yahoo").lower() == "tencent":
                            history = _fetch_tencent_kline(str(history_symbol))
                        else:
                            history = _fetch_yahoo(str(history_symbol))
                        history.to_csv(price_path, index=False)
                    except Exception as exc:  # noqa: BLE001
                        print(f"[quotes] {code} 历史行情回填失败：{exc}")
            else:
                raise ValueError(f"未知 quote_source: {source}")

            existing[code] = {"close": round(close, 4), "as_of": as_of}
            print(f"[quotes] {code} {close} ({as_of})")
            ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"[quotes] {code} 获取失败：{exc}")

    # 新鲜度守卫：本轮一个 A 股点位都没拿到时，绝不能让流水线"绿着"沿用旧点位。
    # 2026-12-15 事故：东财 502 → 29 条停在 12-11（周五），页面却显示任务成功。
    if not cn_levels:
        msg = (
            "::error::[quotes] 本轮未获取到任何 A 股/中证真实点位，"
            "沿用旧快照会造成页面显示过期点位，本次更新中止"
        )
        print(msg)
        raise RuntimeError(msg)
    dates = [d for _, d in cn_levels.values() if d]
    if dates:
        reference = max(set(dates), key=dates.count)
        mixed = sum(1 for d in dates if d != reference)
        if mixed:
            print(
                f"::warning::[quotes] {mixed}/{len(cn_levels)} 条点位日期"
                f"与本轮主流日期 {reference} 不一致"
            )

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
