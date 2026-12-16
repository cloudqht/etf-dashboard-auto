"""Fetch CSI index daily prices: full refresh first, incremental fallback.

策略（2026-12-13 改）：
- 全量优先：拿到 15 年完整真实指数点位就整表覆盖，可修复此前被 ETF 代理
  净值污染的短历史，并统一单位（点位）。
- 增量兜底：东财历史源不可用时保留已有历史，只补当日真实点位，绝不整表覆盖。
- 本轮探测：每天按日期轮转起点，第一个指数先探测东财是否可用；可用则整轮
  全量，不可用则整轮退增量，避免每个指数都去撞限流墙。
- 本机修复：设 ETF_FORCE_FULL=1 可强制每个指数都走全量（无节流）。
- 量纲守卫（2026-12-15）：批量真实点位与历史末值量纲不一致时，不追加
  当日点（会形成永久台阶、毁掉回撤），改用同量纲的 ETF 代理增量。
- 稳定源（2026-12-15）：全量优先顺序为 腾讯日K（SH/SZ）→ 中证官网
  （CSI 自定义）→ akshare → 东财直连；前两者不受东财限流影响，用于把
  仍是 ETF 未复权净值的历史洗净成真实指数点位，走势图才能每天真实更新。
"""

from __future__ import annotations

import datetime as dt
import json
import os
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
PROCESSED_DIR = ensure_data_dir("processed")
PRICE_FILENAME = "{code}_price.csv"
# 批量真实点位落盘，供 compute_metrics/fetch_global_quotes 复用，避免同一轮里
# 对东财 ulist.np 发第二次请求（2026-12-15 第二次请求 502，导致 29 个点位停在周五）。
BATCH_LEVELS_PATH = PROCESSED_DIR / "cn_batch_levels.json"


def _save_batch_levels(levels: dict[str, tuple[float, str]]) -> None:
    if not levels:
        return
    payload = {
        "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "levels": {
            code: {"close": close, "as_of": as_of}
            for code, (close, as_of) in levels.items()
            if as_of
        },
    }
    BATCH_LEVELS_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[CN_CSI] 批量点位快照已落盘 {BATCH_LEVELS_PATH.name}（{len(payload['levels'])} 条）")

# 已有历史最后日期距今天数 <= 此值则视为已覆盖最近交易日（周末/节假日容差）。
FRESH_DAYS = 4
# 全量数据至少要有这么多行才允许整表覆盖，防止残缺结果毁掉长历史。
MIN_FULL_ROWS = 800
# 本机修复入口：强制每个指数走全量（本机 IP 通常干净）。
FORCE_FULL = os.environ.get("ETF_FORCE_FULL", "") == "1"

EASTMONEY_KLINE_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
TENCENT_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
CSINDEX_PERF_URL = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
_UA = {"User-Agent": "Mozilla/5.0", "Referer": "https://quote.eastmoney.com/"}
_UA_TX = {"User-Agent": "Mozilla/5.0", "Referer": "https://gu.qq.com"}
_UA_CSI = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.csindex.com.cn/"}


def _eastmoney_secid(code: str) -> str | None:
    if code.startswith("CSI"):
        return f"2.{code[3:]}"
    if code.startswith("SH"):
        return f"1.{code[2:]}"
    if code.startswith("SZ"):
        return f"0.{code[2:]}"
    return None


def _fetch_via_eastmoney_direct(code: str, start: dt.date) -> pd.DataFrame:
    """东财历史 K 线直连，返回 15 年真实指数点位。"""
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


def _fetch_via_tencent(code: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    "腾讯日 K 线（SH/SZ 指数），4 年一段拼接 15 年真实指数点位。"
    sym = code.lower()
    if not (sym.startswith("sh") or sym.startswith("sz")):
        raise RuntimeError(f"腾讯源不支持代码 {code}")
    rows: list[dict] = []
    seg_start = start
    while seg_start < end:
        seg_end = min(seg_start + dt.timedelta(days=365 * 4), end)
        resp = requests.get(
            TENCENT_KLINE_URL,
            params={"param": f"{sym},day,{seg_start},{seg_end},1000,qfq"},
            headers=_UA_TX,
            timeout=30,
        )
        resp.raise_for_status()
        node = ((resp.json().get("data") or {}).get(sym)) or {}
        kline = node.get("day") or node.get("qfqday") or []
        # 指数发布日期晚于段起点时该段为空（如中证医疗 2015-09 才发布），跳过即可。
        for item in kline:
            rows.append({"date": pd.to_datetime(item[0]), "close": float(item[2])})
        seg_start = seg_end + dt.timedelta(days=1)
    if not rows:
        raise RuntimeError(f"腾讯源 {code} 全区间无数据")
    df = pd.DataFrame(rows)
    return (
        df.drop_duplicates(subset="date", keep="last")
        .sort_values("date")[["date", "close"]]
    )


def _fetch_via_csindex(code: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    "中证指数官网历史行情，覆盖腾讯/东财都不支持的中证自定义指数。"
    if code.startswith("CSI"):
        raw = code[3:]          # CSI931079 -> 931079, CSIH30533 -> H30533
    elif code.startswith(("SH", "SZ")):
        raw = code[2:]          # SH000978 -> 000978, SZ399989 -> 399989
    else:
        raw = code
    resp = requests.get(
        CSINDEX_PERF_URL,
        params={
            "indexCode": raw,
            "startDate": start.strftime("%Y%m%d"),
            "endDate": end.strftime("%Y%m%d"),
        },
        headers=_UA_CSI,
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json().get("data") or []
    if not data:
        raise RuntimeError(f"中证官网 {code} 返回空")
    rows = [
        {"date": pd.to_datetime(str(item["tradeDate"])), "close": float(item["close"])}
        for item in data
        if item.get("close") not in (None, "-", "")
    ]
    if not rows:
        raise RuntimeError(f"中证官网 {code} 无有效收盘价")
    return pd.DataFrame(rows).sort_values("date")[["date", "close"]]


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
    """按日期轮转抓取顺序，让"探测东财是否可用"的指数每天不同。"""
    total = total if total else len(items)
    if total <= 1 or not items:
        return items

    step = max(1, (total + 4) // 5)
    while gcd(step, total) != 1:
        step += 1

    day = today or dt.date.today()
    offset = (day.toordinal() * step) % total
    return items[offset:] + items[:offset]


def _is_full_good(df: pd.DataFrame, existing: pd.DataFrame) -> bool:
    """全量结果是否好到可以整表覆盖：够长、起点不晚于现有、行数不缩水。"""
    if df.empty or len(df) < MIN_FULL_ROWS:
        return False
    if not existing.empty:
        if df["date"].min() > existing["date"].min():
            return False
        if len(df) < len(existing) * 0.8:
            return False
    return True


def main() -> None:
    indices = _rotate_for_today(
        [cfg for cfg in load_indices() if cfg.get("class") == "CN_CSI"]
    )
    if not indices:
        raise SystemExit("config/indices.yaml 未配置任何 CN_CSI 指数")
    print(f"[CN_CSI] 共 {len(indices)} 个指数（按日期轮转起点）")
    if FORCE_FULL:
        print("[CN_CSI] ETF_FORCE_FULL=1，强制全量模式")

    today = dt.date.today()
    full_start = today - dt.timedelta(days=365 * 15)

    # 批量真实点位只发一次请求，供增量兜底时补当日点位。
    try:
        batch_levels = _fetch_batch_levels(indices)
        print(f"[CN_CSI] 批量真实点位 {len(batch_levels)}/{len(indices)} 条")
        _save_batch_levels(batch_levels)
    except Exception as exc:  # noqa: BLE001
        print(f"[CN_CSI] 批量点位接口失败：{exc}")
        batch_levels = {}

    # 只控制东财系两源（akshare/东财直连）是否还值得再试；
    # 腾讯/中证是独立稳定源，任何指数失败都不影响其它指数尝试它们。
    eastmoney_usable = True
    stats = {"full": 0, "incremental": 0, "skip": 0, "stale": 0}
    # 2026-12-16：东财批量点位接口整轮 502 时，本轮全量覆盖（腾讯/中证）拿到的
    # 历史末行本身就是当日真实点位，用它补齐快照，避免下游再次请求东财失败。
    history_levels: dict[str, tuple[float, str]] = {}

    for cfg in indices:
        code = str(cfg["code"])
        price_symbol = str(cfg.get("price_symbol") or code)
        proxies = _candidate_proxies(cfg.get("etf_proxies", []))
        path = RAW_DIR / PRICE_FILENAME.format(code=code)
        existing = _load_existing(path)

        # ---- 阶段 1：全量优先（每个指数独立尝试，稳定源不受东财失败牵连）----
        if True:
            candidates: list[tuple[str, object]] = []
            if code.startswith(("SH", "SZ")):
                candidates.append(
                    ("tencent-full", lambda: _fetch_via_tencent(code, full_start, today))
                )
            # 中证官网对 SH/SZ/CSI 都有效（都是中证系指数），作为腾讯失败后的
            # 第二道保险：2026-12-15 SH000978 腾讯判定未通过、东财限流，就是它救场。
            candidates.append(
                ("csindex-full", lambda: _fetch_via_csindex(code, full_start, today))
            )
            candidates.append(
                ("akshare-full", lambda: _fetch_via_akshare(price_symbol, full_start))
            )
            candidates.append(
                ("eastmoney-full", lambda: _fetch_via_eastmoney_direct(code, full_start))
            )
            full_df: pd.DataFrame | None = None
            full_source = ""
            for source, fetch in candidates:
                try:
                    df = fetch()  # type: ignore[operator]
                except Exception as exc:  # noqa: BLE001
                    print(f"[CN_CSI] {code} {source} 全量失败: {exc}")
                    # 东财系（akshare/直连）整体失效才跳过它们，腾讯/中证照常继续。
                    if source in ("akshare-full", "eastmoney-full"):
                        eastmoney_usable = False
                    continue
                good = _is_full_good(df, existing)
                if not good and source in ("tencent-full", "csindex-full"):
                    # 稳定源给的是真实指数点位，量纲正确；即使起点稍晚或行数略少，
                    # 也比 ETF 未复权净值序列有价值。只要求够长且终点不倒退。
                    good = (
                        len(df) >= MIN_FULL_ROWS
                        and (existing.empty or df["date"].max() >= existing["date"].max())
                    )
                if not good:
                    d0 = df["date"].min().date() if not df.empty else "-"
                    e0 = existing["date"].min().date() if not existing.empty else "-"
                    print(
                        f"[CN_CSI] {code} {source} 全量数据未达标"
                        f"（{len(df)} 条，起点 {d0}；现有 {len(existing)} 条，起点 {e0}）"
                    )
                    continue
                full_df, full_source = df, source
                break
            if full_df is not None:
                full_df.to_csv(path, index=False)
                stats["full"] += 1
                last_row = full_df.iloc[-1]
                history_levels[code] = (
                    round(float(last_row["close"]), 4),
                    pd.Timestamp(last_row["date"]).date().isoformat(),
                )
                print(f"[CN_CSI] {code} 全量覆盖 {len(full_df)} 条（来源 {full_source}）")
                continue
            if full_df is None:
                print(f"[CN_CSI] {code} 全量源均不可用，进入增量兜底")

        # ---- 阶段 2：增量兜底 ----
        if not existing.empty:
            last_date = existing["date"].max().date()
            if (today - last_date).days <= FRESH_DAYS:
                stats["skip"] += 1
                print(f"[CN_CSI] {code} 已是最新（{last_date}），跳过")
                continue
            req_start = last_date + dt.timedelta(days=1)
        else:
            req_start = full_start

        incoming = pd.DataFrame(columns=["date", "close"])
        source = ""
        level = batch_levels.get(code)
        # 量纲守卫：历史主体可能是 ETF 未复权净值（0.3~9），批量点位是真实
        # 指数点位（数百~上万）。直接追加会造成永久台阶；clean_isolated_spikes
        # 只处理有前后邻居的内点，末行台阶不会被清洗，回撤会被算成 0%、
        # 归一化净值图被压平。量纲不一致时退回同量纲的 ETF 代理增量。
        if level and level[1] and not existing.empty:
            last_close = float(existing["close"].iloc[-1])
            ratio = level[0] / last_close if last_close > 0 else float("inf")
            if not (0.5 <= ratio <= 2.0):
                print(
                    f"[CN_CSI] {code} 量纲不匹配（历史末值 {last_close:.4f} vs "
                    f"当日点位 {level[0]:.2f}，比值 {ratio:.1f}），改用同量纲代理增量"
                )
                level = None
        if level and level[1]:
            # 东财历史不可用：用批量真实点位补当日一个点，不整表覆盖。
            incoming = pd.DataFrame([{"date": pd.to_datetime(level[1]), "close": level[0]}])
            source = "batch-level"
        elif proxies:
            # 批量点位也没有时才用 ETF 代理；不试探 price_symbol（Yahoo 上不存在）。
            try:
                incoming = _fetch_via_yfinance(proxies, req_start)
                source = "yfinance"
            except Exception as exc:  # noqa: BLE001
                print(f"[CN_CSI] {code} yfinance 兜底失败: {exc}")

        if incoming.empty:
            stats["stale"] += 1
            print(f"[CN_CSI] {code} 所有源失败，沿用已有历史")
            continue

        merged = _merge_prices(existing, incoming)
        merged.to_csv(path, index=False)
        stats["incremental"] += 1
        added = len(merged) - len(existing)
        last_row = merged.iloc[-1]
        history_levels[code] = (
            round(float(last_row["close"]), 4),
            pd.Timestamp(last_row["date"]).date().isoformat(),
        )
        print(f"[CN_CSI] {code} 增量 +{added} 条（共 {len(merged)}），来源 {source}")

    # 补齐快照：东财批量点位为准，缺失的用本轮历史末行（稳定源真实点位）补上。
    snapshot = dict(history_levels)
    snapshot.update(batch_levels)
    if snapshot:
        _save_batch_levels(snapshot)
        if not batch_levels:
            print(
                f"[CN_CSI] 东财批量点位不可用，改用历史末行兜底写入快照 "
                f"（{len(snapshot)} 条）"
            )

    print(
        f"[CN_CSI] 完成：全量 {stats['full']}，增量 {stats['incremental']}，"
        f"跳过 {stats['skip']}，沿用 {stats['stale']}，共 {len(indices)}"
    )


if __name__ == "__main__":
    main()
