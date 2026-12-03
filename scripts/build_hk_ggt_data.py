import json
import os
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import akshare as ak
import exchange_calendars as xcals
import numpy as np
import pandas as pd
import yfinance as yf

HKT = ZoneInfo("Asia/Hong_Kong")
DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = DATA_DIR / "ggt_universe_cache.json"
OUTPUT_PATH = DATA_DIR / "hk_ggt_data.json"

# 代表性港股板塊追蹤標的（用於穩定計算 RRG，避免對 500+ 隻股份逐一呼叫 yfinance .info 被封鎖）
SECTOR_PROXIES = {
    "科技互聯網": ["0700.HK", "9988.HK", "3690.HK", "1810.HK", "9618.HK", "9888.HK"],
    "內銀金融": ["0939.HK", "1398.HK", "3988.HK", "2318.HK", "1299.HK", "0388.HK"],
    "黃金有色": ["2899.HK", "1818.HK", "1787.HK", "3993.HK", "1378.HK"],
    "半導體AI": ["0981.HK", "1347.HK", "0020.HK", "9880.HK"],
    "新能源車": ["1211.HK", "2015.HK", "9868.HK", "0175.HK", "9863.HK"],
    "高息電訊能源": ["0941.HK", "0883.HK", "0857.HK", "1088.HK", "0728.HK"],
    "醫藥生物": ["1177.HK", "2269.HK", "1801.HK", "6160.HK", "1093.HK"],
    "消費內需": ["9992.HK", "2020.HK", "9633.HK", "0291.HK", "1929.HK"],
}


def is_hk_trading_day() -> bool:
    if os.getenv("FORCE_RUN", "false").lower() == "true":
        return True
    cal = xcals.get_calendar("XHKG")
    today_hkt = pd.Timestamp(datetime.now(HKT).date())
    return bool(cal.is_session(today_hkt))


def to_yf_ticker(code: str) -> str:
    digits = "".join(ch for ch in str(code) if ch.isdigit())
    return f"{int(digits):04d}.HK"


def fetch_ggt_universe() -> list[dict]:
    """取得全量港股通成分股名單，失敗時自動降級使用本地快取。"""
    try:
        df = ak.stock_hk_ggt_components_em()
        code_col = "代码" if "代码" in df.columns else df.columns[1]
        name_col = "名称" if "名称" in df.columns else df.columns[2]

        universe = []
        seen = set()
        for _, row in df.iterrows():
            yf_code = to_yf_ticker(row[code_col])
            if yf_code in seen:
                continue
            seen.add(yf_code)
            universe.append({
                "code": yf_code,
                "raw_code": str(row[code_col]).zfill(5),
                "name": str(row[name_col]).strip(),
            })

        if len(universe) >= 300:
            CACHE_PATH.write_text(
                json.dumps(universe, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"成功從 AKShare 取得 {len(universe)} 隻港股通標的並更新快取。")
            return universe
    except Exception as exc:
        print(f"AKShare 港股通名單抓取失敗 ({exc})，改用本地快取...")

    if CACHE_PATH.exists():
        cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        print(f"已從快取載入 {len(cached)} 隻港股通標的。")
        return cached

    raise RuntimeError("無法取得港股通名單，且本地無快取檔案。")


def download_ohlcv_batches(tickers: list[str], batch_size: int = 80) -> dict[str, pd.DataFrame]:
    """分批下載日線 OHLCV，避免 Yahoo Finance 限流。"""
    data_map: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        print(f"下載行情批次 {i // batch_size + 1}/{(len(tickers) - 1) // batch_size + 1} ({len(batch)} 隻)...")
        try:
            raw = yf.download(
                tickers=batch,
                period="15mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception as exc:
            print(f"批次下載異常: {exc}")
            continue

        if raw.empty:
            continue

        if isinstance(raw.columns, pd.MultiIndex):
            top_levels = set(raw.columns.get_level_values(0))
            for t in batch:
                if t in top_levels:
                    sub = raw[t].dropna(subset=["Close"])
                    if len(sub) >= 60:
                        data_map[t] = sub
        elif len(batch) == 1:
            sub = raw.dropna(subset=["Close"])
            if len(sub) >= 60:
                data_map[batch[0]] = sub

        time.sleep(1.0)
    return data_map


def fetch_southbound_flow_30d() -> list[dict]:
    """抓取最近 30 個交易日南向資金淨流入（億港元），失敗時回傳空列表。"""
    try:
        df = ak.stock_hsgt_hist_em(symbol="南向资金")
        date_col = [c for c in df.columns if "日期" in c][0]
        net_col = [c for c in df.columns if "净买额" in c or "净流入" in c][0]
        tail = df.dropna(subset=[net_col]).tail(30)
        return [
            {"date": str(r[date_col])[:10], "net_bn_hkd": round(float(r[net_col]), 2)}
            for _, r in tail.iterrows()
        ]
    except Exception as exc:
        print(f"南向資金抓取略過 ({exc})")
        return []


def compute_rrg(data_map: dict[str, pd.DataFrame], bench_close: pd.Series) -> list[dict]:
    """計算各板塊相對於恒指的 JdK 風格 RRG 軌跡（最近 8 週）。"""
    bench_w = bench_close.resample("W-FRI").last().dropna()
    rrg_list = []

    for sector, members in SECTOR_PROXIES.items():
        series_list = [data_map[m]["Close"].pct_change() for m in members if m in data_map]
        if not series_list:
            continue
        ew_ret = pd.concat(series_list, axis=1).mean(axis=1).fillna(0)
        sec_idx = (1 + ew_ret).cumprod() * 100
        sec_w = sec_idx.resample("W-FRI").last().dropna()

        aligned = pd.concat([sec_w.rename("sec"), bench_w.rename("bench")], axis=1).dropna()
        if len(aligned) < 25:
            continue

        rs_raw = 100 * (aligned["sec"] / aligned["bench"])
        rs_mean = rs_raw.rolling(10).mean()
        rs_std = rs_raw.rolling(10).std().replace(0, np.nan)
        rs_ratio = (100 + ((rs_raw - rs_mean) / rs_std) * 2.5).dropna()

        roc = rs_ratio.pct_change(1) * 100
        roc_mean = roc.rolling(10).mean()
        roc_std = roc.rolling(10).std().replace(0, np.nan)
        rs_mom = (100 + ((roc - roc_mean) / roc_std) * 2.5).dropna()

        tail_idx = rs_ratio.index.intersection(rs_mom.index)[-8:]
        if len(tail_idx) < 4:
            continue

        trail = [
            {
                "date": d.strftime("%Y-%m-%d"),
                "rs_ratio": round(float(rs_ratio.loc[d]), 2),
                "rs_momentum": round(float(rs_mom.loc[d]), 2),
            }
            for d in tail_idx
        ]
        latest = trail[-1]
        quad = (
            "Leading" if latest["rs_ratio"] >= 100 and latest["rs_momentum"] >= 100
            else "Weakening" if latest["rs_ratio"] >= 100
            else "Improving" if latest["rs_momentum"] >= 100
            else "Lagging"
        )
        rrg_list.append({
            "sector": sector,
            "quadrant": quad,
            "rs_ratio": latest["rs_ratio"],
            "rs_momentum": latest["rs_momentum"],
            "trail": trail,
        })
    return rrg_list


def main():
    if not is_hk_trading_day():
        print("今日非港股交易日，跳過更新。")
        return

    universe = fetch_ggt_universe()
    code_to_name = {u["code"]: u["name"] for u in universe}

    # 同步加入指數與板塊代表股
    index_tickers = ["^HSI", "3033.HK"]
    proxy_tickers = [t for lst in SECTOR_PROXIES.values() for t in lst]
    all_tickers = sorted(set([u["code"] for u in universe] + index_tickers + proxy_tickers))

    data_map = download_ohlcv_batches(all_tickers, batch_size=80)
    if "^HSI" not in data_map:
        raise RuntimeError("無法取得恒生指數 (^HSI) 行情數據。")

    # 建立全量港股通收市價矩陣（用於 StockBee 市場寬度與組內 RS 排名）
    ggt_codes = [u["code"] for u in universe if u["code"] in data_map]
    close_df = pd.concat({c: data_map[c]["Close"] for c in ggt_codes}, axis=1).sort_index()
    pct_df = close_df.pct_change()
    sma40_df = close_df.rolling(40).mean()

    # 1. StockBee 風格港股通市場寬度（過去 15 個交易日）
    up_4 = (pct_df >= 0.04).sum(axis=1)
    down_4 = (pct_df <= -0.04).sum(axis=1)
    ratio_5d = up_4.rolling(5).sum() / down_4.rolling(5).sum().replace(0, 1)
    ratio_10d = up_4.rolling(10).sum() / down_4.rolling(10).sum().replace(0, 1)
    above_sma40 = (close_df > sma40_df).sum(axis=1)
    valid_cnt = close_df.notna().sum(axis=1).replace(0, 1)
    t2108 = (above_sma40 / valid_cnt) * 100

    breadth_dates = close_df.index[-15:]
    breadth_history = [
        {
            "date": d.strftime("%Y-%m-%d"),
            "up_4pct": int(up_4.loc[d]),
            "down_4pct": int(down_4.loc[d]),
            "ratio_5d": round(float(ratio_5d.loc[d]), 2),
            "ratio_10d": round(float(ratio_10d.loc[d]), 2),
            "t2108": round(float(t2108.loc[d]), 1),
        }
        for d in reversed(breadth_dates)
    ]

    # 2. IBD 風格加權 RS 評分 (1-99 百分位)
    def safe_ret(df: pd.DataFrame, periods: int) -> pd.Series:
        if len(df) <= periods:
            return pd.Series(0.0, index=df.columns)
        return (df.iloc[-1] / df.iloc[-1 - periods] - 1).fillna(0.0)

    rs_raw_score = (
        0.40 * safe_ret(close_df, 63)
        + 0.20 * safe_ret(close_df, 126)
        + 0.20 * safe_ret(close_df, 189)
        + 0.20 * safe_ret(close_df, 252)
    )
    rs_percentile = (rs_raw_score.rank(pct=True) * 98 + 1).round().astype(int)

    # 反查所屬板塊標籤
    ticker_to_sector = {}
    for sec, members in SECTOR_PROXIES.items():
        for m in members:
            ticker_to_sector[m] = sec

    # 3. 逐隻計算 Minervini 8 點檢核與關鍵指標
    stocks_out = []
    for code in ggt_codes:
        df = data_map[code]
        close = df["Close"]
        vol = df["Volume"]

        last_close = float(close.iloc[-1])
        prev_close = float(close.iloc[-2]) if len(close) >= 2 else last_close
        chg_1d = ((last_close / prev_close) - 1) * 100 if prev_close > 0 else 0.0

        sma50 = float(close.rolling(50).mean().iloc[-1])
        sma150 = float(close.rolling(150).mean().iloc[-1]) if len(close) >= 150 else np.nan
        sma200_ser = close.rolling(200).mean()
        sma200 = float(sma200_ser.iloc[-1]) if len(close) >= 200 else np.nan
        sma200_20d = float(sma200_ser.iloc[-21]) if len(close) >= 221 else np.nan

        high_52w = float(close.tail(252).max())
        low_52w = float(close.tail(252).min())
        dist_high_pct = ((last_close / high_52w) - 1) * 100 if high_52w > 0 else 0.0
        dist_low_pct = ((last_close / low_52w) - 1) * 100 if low_52w > 0 else 0.0

        avg_vol_20 = float(vol.tail(20).mean())
        last_vol = float(vol.iloc[-1])
        rvol = last_vol / avg_vol_20 if avg_vol_20 > 0 else 0.0
        turnover_m = (last_close * last_vol) / 1e6  # 百萬港元
        rs_rating = int(rs_percentile.get(code, 50))

        # Minervini 8 點趨勢模板
        m_checks = {
            "price_above_150_200": bool(not np.isnan(sma200) and last_close > sma150 and last_close > sma200),
            "sma150_above_200": bool(not np.isnan(sma200) and sma150 > sma200),
            "sma200_uptrend": bool(not np.isnan(sma200_20d) and sma200 > sma200_20d),
            "sma50_above_150_200": bool(not np.isnan(sma200) and sma50 > sma150 and sma50 > sma200),
            "price_above_50": bool(last_close > sma50),
            "above_52w_low_30pct": bool(dist_low_pct >= 30.0),
            "within_52w_high_25pct": bool(dist_high_pct >= -25.0),
            "rs_above_70": bool(rs_rating >= 70),
        }
        minervini_score = sum(m_checks.values())
        minervini_pass = minervini_score == 8
        high_20d = float(close.tail(21).iloc[:-1].max()) if len(close) >= 21 else last_close
        vol_breakout = bool(chg_1d >= 3.5 and rvol >= 1.5 and last_close >= high_20d * 0.98)

        stage = (
            "Stage 2" if (not np.isnan(sma150) and last_close > sma150 and sma50 > sma150)
            else "Stage 4" if (not np.isnan(sma150) and last_close < sma150 and sma50 < sma150)
            else "Stage 1/3"
        )

        # 保留最近 60 日簡化 K 線供詳情抽屜繪圖
        tail_60 = df.tail(60)
        stocks_out.append({
            "code": code,
            "name": code_to_name.get(code, code),
            "sector": ticker_to_sector.get(code, "港股通綜合"),
            "price": round(last_close, 2),
            "chg_1d": round(chg_1d, 2),
            "rs_rating": rs_rating,
            "rvol": round(rvol, 2),
            "turnover_m_hkd": round(turnover_m, 1),
            "sma50": round(sma50, 2) if not np.isnan(sma50) else None,
            "sma150": round(sma150, 2) if not np.isnan(sma150) else None,
            "sma200": round(sma200, 2) if not np.isnan(sma200) else None,
            "dist_high_pct": round(dist_high_pct, 1),
            "dist_low_pct": round(dist_low_pct, 1),
            "stage": stage,
            "minervini_score": minervini_score,
            "minervini_pass": minervini_pass,
            "minervini_checks": m_checks,
            "vol_breakout": vol_breakout,
            "history_60d": [round(float(x), 2) for x in tail_60["Close"].tolist()],
        })

    # 依 RS Rating 由高至低排序
    stocks_out.sort(key=lambda x: (x["minervini_pass"], x["rs_rating"], x["turnover_m_hkd"]), reverse=True)

    # 4. 大市指數與風險敞口評分 (0-100)
    hsi = data_map["^HSI"]["Close"]
    hsi_last = float(hsi.iloc[-1])
    hsi_sma50 = float(hsi.rolling(50).mean().iloc[-1])
    hsi_sma200 = float(hsi.rolling(200).mean().iloc[-1])
    latest_b = breadth_history[0]

    exposure = 0
    if hsi_last > hsi_sma50:
        exposure += 25
    if hsi_last > hsi_sma200:
        exposure += 25
    exposure += int(min(25, max(0, latest_b["t2108"] * 0.4)))
    exposure += int(min(25, max(0, latest_b["ratio_5d"] * 12)))

    hstech = data_map["3033.HK"]["Close"] if "3033.HK" in data_map else hsi
    idx_30 = pd.concat([hsi.rename("hsi"), hstech.rename("hstech")], axis=1).dropna().tail(30)

    payload = {
        "meta": {
            "updated_at_hkt": datetime.now(HKT).strftime("%Y-%m-%d %H:%M HKT"),
            "trade_date": close_df.index[-1].strftime("%Y-%m-%d"),
            "universe": "HK Southbound Stock Connect (港股通)",
            "universe_count": len(stocks_out),
            "minervini_count": sum(1 for s in stocks_out if s["minervini_pass"]),
            "breakout_count": sum(1 for s in stocks_out if s["vol_breakout"]),
        },
        "market_exposure": {
            "score": exposure,
            "regime": "積極進攻" if exposure >= 70 else "審慎選股" if exposure >= 45 else "防禦減倉",
            "hsi_close": round(hsi_last, 2),
            "hsi_above_sma50": hsi_last > hsi_sma50,
            "hsi_above_sma200": hsi_last > hsi_sma200,
        },
        "indices_30d": [
            {
                "date": d.strftime("%Y-%m-%d"),
                "hsi": round(float(r["hsi"]), 2),
                "hstech_etf": round(float(r["hstech"]), 3),
            }
            for d, r in idx_30.iterrows()
        ],
        "southbound_flow_30d": fetch_southbound_flow_30d(),
        "breadth_15d": breadth_history,
        "rrg": compute_rrg(data_map, hsi),
        "stocks": stocks_out,
    }

    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(
        f"更新完成！港股通共 {len(stocks_out)} 隻，"
        f"Minervini 全中 {payload['meta']['minervini_count']} 隻，"
        f"放量突破 {payload['meta']['breakout_count']} 隻。"
    )


if __name__ == "__main__":
    main()
