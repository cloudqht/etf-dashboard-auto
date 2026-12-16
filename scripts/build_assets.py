"""Transform metrics into docs/assets.csv for the dashboard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

try:
    from .common import DATA_ROOT, PROJECT_ROOT, load_indices
except ImportError:  # pragma: no cover - direct execution fallback
    import sys

    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from scripts.common import DATA_ROOT, PROJECT_ROOT, load_indices  # type: ignore


METRICS_PATH = DATA_ROOT / "processed" / "metrics.csv"
DOCS_DIR = PROJECT_ROOT / "docs"
TARGET_CSV = DOCS_DIR / "assets.csv"


def _format_etfs(cfg: dict[str, object]) -> str:
    display = cfg.get("etf_display")
    if isinstance(display, list) and display:
        return "; ".join(str(item) for item in display)
    proxies = cfg.get("etf_proxies") or []
    if isinstance(proxies, list):
        return "; ".join(str(item) for item in proxies)
    return ""


def _safe(value, default: float | None = None, digits: int = 4) -> float | None:
    if value is None:
        return default
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return default


def main() -> None:
    if not METRICS_PATH.exists():
        raise SystemExit("缺少指标文件 metrics.csv，请先运行 compute_metrics.py")

    metrics_df = pd.read_csv(METRICS_PATH)
    if "index_code" not in metrics_df.columns:
        raise SystemExit("指标文件缺少 index_code 列")
    metrics_df.set_index("index_code", inplace=True)

    rows: list[dict[str, object]] = []
    for cfg in load_indices():
        code = cfg["code"]
        metrics = metrics_df.loc[code] if code in metrics_df.index else {}

        rows.append(
            {
                "index_name": cfg["name"],
                "index_code": code,
                "etfs": _format_etfs(cfg),
                "pe": _safe(metrics.get("pe_current"), None, 2),
                "pe_pct": _safe(metrics.get("pe_pct"), 100.0, 2),
                "pb": _safe(metrics.get("pb_current"), None, 2),
                "pb_pct": _safe(metrics.get("pb_pct"), 100.0, 2),
                "dividend": _safe(metrics.get("dividend_current"), None, 4),
                "roe": _safe(metrics.get("roe_current"), None, 4),
                "drawdown": _safe(metrics.get("drawdown"), 0.0, 4),
                "index_value": _safe(metrics.get("index_value"), None, 2),
                "eva_type": metrics.get("eva_type") if isinstance(metrics, pd.Series) else None,
            }
        )

    assets_df = pd.DataFrame(rows)

    # 与前端默认排序保持一致：综合评分（价值分 + 回撤分）由高到低。
    # 评分口径与 docs/index.html 的 calculateScore() 相同：
    #   valueScore = clamp(round((100 - max(pe_pct, pb_pct)) / 8), 0, 12)
    #   painScore  = clamp(round(drawdown * 16), 0, 8)
    def _score(row: pd.Series) -> float:
        pe_pct = float(row.get("pe_pct") if pd.notna(row.get("pe_pct")) else 100.0)
        pb_pct = float(row.get("pb_pct") if pd.notna(row.get("pb_pct")) else 100.0)
        drawdown = float(row.get("drawdown") if pd.notna(row.get("drawdown")) else 0.0)
        value_score = min(12.0, max(0.0, round((100.0 - max(pe_pct, pb_pct)) / 8)))
        pain_score = min(8.0, max(0.0, round(drawdown * 16)))
        return value_score + pain_score

    assets_df["_score"] = assets_df.apply(_score, axis=1)
    assets_df = assets_df.sort_values("_score", ascending=False).drop(columns="_score").reset_index(drop=True)
    assets_df.to_csv(TARGET_CSV, index=False)
    print(f"仪表盘数据已写入 {TARGET_CSV} ({len(assets_df)} 条记录)")
    _publish_price_csv()


def _publish_price_csv() -> None:
    """把历史价格 CSV 复制到 docs/data/，与页面同源提供。

    之前前端直连 raw.githubusercontent.com，在部分网络环境下 Failed to fetch。
    放到 GitHub Pages 同源目录后无需跨域、不依赖 raw 域名可达性。
    """
    import shutil

    raw_root = DATA_ROOT / "raw"
    target_root = DOCS_DIR / "data"
    count = 0
    for sub in ("cn_csi", "hk_hsi", "us_index"):
        src_dir = raw_root / sub
        if not src_dir.exists():
            continue
        dst_dir = target_root / sub
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src in src_dir.glob("*_price.csv"):
            shutil.copy2(src, dst_dir / src.name)
            count += 1
    print(f"图表历史数据已同步到 {target_root}（{count} 个文件）")


if __name__ == "__main__":
    main()
