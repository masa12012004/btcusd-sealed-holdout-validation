#!/usr/bin/env python3
"""
PHASE 1 -- DATA INGESTION & QUALITY AUDIT
=========================================
Fetch BTCUSD OHLCV candles and produce an auditable data-quality report before
any modelling. Nothing downstream should trust data that has not passed here.

Primary source : MetaTrader 5 (--source mt5, the DEFAULT), via the MetaTrader5
                 Python package talking to a running MT5 terminal on this machine.
Fallbacks      : Binance klines (--source binance), an existing CSV (--csv), or a
                 reproducible synthetic series (--synthetic) for offline tests.
Outputs (-> phase1_data/):
    btcusd_<interval>.csv    cleaned OHLCV, UTC, one row per closed candle
    data_quality.json        machine-readable audit result
    data_quality_report.md   human-readable audit (format: md)
    price_volume.png         price + volume overview (format: png)

Design notes / honesty constraints (from the master spec):
  * The MT5 BTCUSD symbol is BROKER-SPECIFIC: its prices, spread, sessions and
    volume may differ from a crypto exchange. We record the exact symbol + broker
    in the audit and never assume it equals exchange-wide BTC.
  * MT5 `tick_volume` is ticks seen by the broker, NOT exchange-wide traded volume.
    We store it as `volume`, `real_volume` (if the broker supplies it) separately,
    and `spread` -- and never claim tick volume is total market volume.
  * We do not fabricate missing candles -- gaps are reported, not interpolated.
  * OHLC sanity: require low <= min(open,close) <= max(open,close) <= high.

Run:
    python phase1_data.py --interval 1h --start 2022-10-01          # MT5 (default)
    python phase1_data.py --symbol BTCUSD.a --interval 1h           # broker-suffixed symbol
    python phase1_data.py --source binance --interval 1h            # fallback
    python phase1_data.py --synthetic                               # offline test
"""
import argparse, json, os, sys, time, urllib.parse, urllib.request, urllib.error
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTDIR = "phase1_data"
INTERVAL_MS = {"1m":60_000,"3m":180_000,"5m":300_000,"15m":900_000,"30m":1_800_000,
               "1h":3_600_000,"2h":7_200_000,"4h":14_400_000,"6h":21_600_000,
               "8h":28_800_000,"12h":43_200_000,"1d":86_400_000,"3d":259_200_000,
               "1w":604_800_000}
MARKETS = {"futures": ("https://fapi.binance.com","/fapi/v1/klines",1500),
           "spot":    ("https://api.binance.com","/api/v3/klines",1000)}

# interval string -> MT5 timeframe constant NAME (resolved at runtime from the pkg)
MT5_TF = {"1m":"TIMEFRAME_M1","3m":"TIMEFRAME_M3","5m":"TIMEFRAME_M5","15m":"TIMEFRAME_M15",
          "30m":"TIMEFRAME_M30","1h":"TIMEFRAME_H1","2h":"TIMEFRAME_H2","4h":"TIMEFRAME_H4",
          "6h":"TIMEFRAME_H6","8h":"TIMEFRAME_H8","12h":"TIMEFRAME_H12","1d":"TIMEFRAME_D1",
          "1w":"TIMEFRAME_W1"}


def fetch_mt5(symbol, interval, start_ms, end_ms, login=None, password=None, server=None):
    """Pull OHLCV from a running MetaTrader 5 terminal. Windows + MT5 app required."""
    try:
        import MetaTrader5 as mt5
    except ImportError:
        raise SystemExit("MetaTrader5 package not installed. In your venv run:\n"
                         "    pip install MetaTrader5\n"
                         "(Windows only; needs the MT5 terminal installed & logged in). "
                         "Or use --source binance / --csv / --synthetic.")
    if interval not in MT5_TF:
        raise SystemExit(f"Interval {interval} has no MT5 timeframe mapping.")
    init_kw = {}
    if login and password and server:
        init_kw = dict(login=int(login), password=password, server=server)
    if not mt5.initialize(**init_kw):
        raise SystemExit(f"mt5.initialize() failed: {mt5.last_error()}. "
                         "Open the MT5 terminal, log in, and enable 'Algo Trading'.")
    try:
        if not mt5.symbol_select(symbol, True):
            avail = [s.name for s in mt5.symbols_get() if "BTC" in s.name.upper()][:20]
            raise SystemExit(f"Symbol '{symbol}' not found/selectable. "
                             f"BTC-like symbols on this broker: {avail}. "
                             "Pass the exact one with --symbol.")
        info = mt5.symbol_info(symbol)
        tf = getattr(mt5, MT5_TF[interval])
        start = datetime.fromtimestamp(start_ms/1000, tz=timezone.utc)
        end = datetime.fromtimestamp(end_ms/1000, tz=timezone.utc)
        rates = mt5.copy_rates_range(symbol, tf, start, end)
        if rates is None or len(rates) == 0:
            raise SystemExit(f"No MT5 rates returned for {symbol} {interval}. "
                             f"last_error={mt5.last_error()}. The broker may not store "
                             "that much history for this symbol/timeframe.")
        df = pd.DataFrame(rates)
        df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.rename(columns={"tick_volume": "volume"})
        if "real_volume" not in df: df["real_volume"] = 0
        if "spread" not in df: df["spread"] = np.nan
        # keep schema used downstream + MT5 extras; quote_volume approximated from close*volume
        df["quote_volume"] = df["volume"] * df["close"]
        df["trades"] = 0
        broker = {"symbol": symbol,
                  "broker_server": (mt5.account_info().server if mt5.account_info() else server),
                  "digits": getattr(info, "digits", None),
                  "contract_size": getattr(info, "trade_contract_size", None),
                  "currency_profit": getattr(info, "currency_profit", None),
                  "has_real_volume": bool((df["real_volume"] > 0).any())}
        cols = ["timestamp","open","high","low","close","volume","quote_volume","trades",
                "real_volume","spread"]
        return df[cols], broker
    finally:
        mt5.shutdown()


# --------------------------------------------------------------------------- #
# Fetching
# --------------------------------------------------------------------------- #
def _get(base, path, params, retries=5):
    url = f"{base}{path}?{urllib.parse.urlencode(params)}"
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "btc-phase1/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (429, 418):
                time.sleep(2 ** i); continue
            if e.code == 451:
                raise SystemExit("Binance 451 (region blocked). Try --market spot, "
                                 "a VPN, --csv <file>, or --synthetic.")
            raise
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2 ** i)
    raise SystemExit(f"fetch failed: {url}")


def fetch_binance(symbol, interval, market, start_ms, end_ms):
    base, path, lim = MARKETS[market]
    step = INTERVAL_MS[interval]
    rows, cur = [], start_ms
    while cur < end_ms:
        batch = _get(base, path, {"symbol": symbol, "interval": interval,
                                  "startTime": cur, "endTime": end_ms, "limit": lim})
        if not batch:
            break
        rows.extend(batch)
        cur = batch[-1][0] + step
        if len(batch) < lim:
            break
        time.sleep(0.25)
    df = pd.DataFrame(rows, columns=["open_time","open","high","low","close","volume",
                                     "close_time","quote_volume","trades",
                                     "tbb","tbq","ignore"])
    df = df[["open_time","open","high","low","close","volume","quote_volume","trades"]].copy()
    for c in ["open","high","low","close","volume","quote_volume","trades"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return df[["timestamp","open","high","low","close","volume","quote_volume","trades"]]


def make_synthetic(interval, start_ms, end_ms, seed=7):
    """GBM + stochastic vol, for OFFLINE pipeline testing only. Clearly flagged."""
    step = INTERVAL_MS[interval]
    ts = pd.to_datetime(np.arange(start_ms, end_ms, step), unit="ms", utc=True)
    n = len(ts)
    rng = np.random.default_rng(seed)
    # log-vol is a MEAN-REVERTING AR(1) around a target -> volatility clustering
    # without the random-walk blow-up. target ~ 0.8% hourly vol.
    target = np.log(0.008); logv = np.zeros(n); logv[0] = target
    for t in range(1, n):
        logv[t] = logv[t-1] + 0.05 * (target - logv[t-1]) + 0.15 * rng.standard_normal()
    vol = np.clip(np.exp(logv), 0.001, 0.05)
    ret = np.clip(vol * rng.standard_normal(n) + 0.00002, -0.25, 0.25)  # tiny drift, capped
    close = 20000 * np.exp(np.cumsum(ret))
    op = np.concatenate([[close[0]], close[:-1]])
    hi = np.maximum(op, close) * (1 + np.abs(rng.standard_normal(n)) * vol * 0.5)
    lo = np.minimum(op, close) * (1 - np.abs(rng.standard_normal(n)) * vol * 0.5)
    v = np.abs(rng.standard_normal(n)) * 500 + 50
    return pd.DataFrame({"timestamp": ts, "open": op, "high": hi, "low": lo,
                         "close": close, "volume": v, "quote_volume": v * close,
                         "trades": (v * 10).astype(int)})


# --------------------------------------------------------------------------- #
# Audit
# --------------------------------------------------------------------------- #
def audit(df, interval):
    step = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    rep = {}
    rep["rows"] = int(len(df))
    rep["start"] = str(df["timestamp"].iloc[0])
    rep["end"] = str(df["timestamp"].iloc[-1])
    rep["interval"] = interval
    rep["span_days"] = round((df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds()/86400, 1)

    dup = int(df["timestamp"].duplicated().sum())
    rep["duplicate_timestamps"] = dup

    diffs = df["timestamp"].diff().dropna()
    gaps = diffs[diffs > step]
    rep["gap_count"] = int(len(gaps))
    rep["missing_candles_est"] = int(((gaps / step) - 1).round().sum()) if len(gaps) else 0
    rep["largest_gap"] = str(gaps.max()) if len(gaps) else "0"

    bad_ohlc = df[(df["low"] > df[["open","close"]].min(axis=1)+1e-9) |
                  (df["high"] < df[["open","close"]].max(axis=1)-1e-9) |
                  (df["high"] < df["low"])]
    rep["invalid_ohlc_rows"] = int(len(bad_ohlc))

    rep["nan_rows"] = int(df[["open","high","low","close"]].isna().any(axis=1).sum())
    rep["nonpositive_price_rows"] = int((df[["open","high","low","close"]] <= 0).any(axis=1).sum())
    rep["zero_volume_rows"] = int((df["volume"] <= 0).sum())

    logret = np.log(df["close"]).diff()
    rep["ret_mean"] = float(logret.mean())
    rep["ret_std"] = float(logret.std())
    rep["ret_min"] = float(logret.min())
    rep["ret_max"] = float(logret.max())
    # |move| > 8 sigma flagged as a jump to inspect (not auto-removed)
    jumps = logret[np.abs(logret - logret.mean()) > 8 * logret.std()]
    rep["extreme_jumps_8sigma"] = int(len(jumps))

    coverage = rep["rows"] / (rep["rows"] + rep["missing_candles_est"]) if rep["rows"] else 0
    rep["coverage_pct"] = round(100 * coverage, 3)

    checks = {
        "no_duplicates": dup == 0,
        "no_invalid_ohlc": len(bad_ohlc) == 0,
        "no_nan_prices": rep["nan_rows"] == 0,
        "no_nonpositive_prices": rep["nonpositive_price_rows"] == 0,
        "coverage_ge_95pct": coverage >= 0.95,
        "enough_history_rows": rep["rows"] >= 5000,
    }
    rep["checks"] = checks
    rep["PASS"] = bool(all(checks.values()))
    return rep


def clean(df):
    df = df.drop_duplicates(subset="timestamp").sort_values("timestamp").reset_index(drop=True)
    df = df[(df[["open","high","low","close"]] > 0).all(axis=1)]
    df = df.dropna(subset=["open","high","low","close"]).reset_index(drop=True)
    return df


def plot_overview(df, path):
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                           gridspec_kw={"height_ratios":[3,1]})
    ax[0].plot(df["timestamp"], df["close"], lw=0.6, color="#1f4e79")
    ax[0].set_ylabel("Close"); ax[0].set_title("BTCUSD close & volume (Phase 1)")
    ax[0].grid(alpha=.3)
    ax[1].fill_between(df["timestamp"], df["volume"], color="#8aa6c1", lw=0)
    ax[1].set_ylabel("Volume"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(rep, md_path):
    c = rep["checks"]
    lines = [
        "# Phase 1 -- Data Quality Report",
        "",
        f"- Verdict: **{'PASS' if rep['PASS'] else 'REVIEW REQUIRED'}**",
        f"- Interval: `{rep['interval']}`  |  Rows: **{rep['rows']}**  |  Span: **{rep['span_days']} days**",
        f"- Range: {rep['start']}  ->  {rep['end']}",
        f"- Coverage (rows / expected): **{rep['coverage_pct']}%**",
        "",
        "## Integrity checks",
        "| Check | Result |",
        "|---|---|",
    ]
    for k, v in c.items():
        lines.append(f"| {k} | {'PASS' if v else 'FAIL'} |")
    if rep.get("mt5_symbol_spec"):
        s = rep["mt5_symbol_spec"]
        lines += ["", "## MT5 symbol identity (broker-specific)",
                  f"- Symbol: `{s.get('symbol')}` on server `{s.get('broker_server')}`",
                  f"- Digits: {s.get('digits')} | Contract size: {s.get('contract_size')} | "
                  f"Profit currency: {s.get('currency_profit')}",
                  f"- Real volume available: {s.get('has_real_volume')} "
                  "(if False, only tick volume exists -- not exchange-wide volume)"]
    lines += [
        "",
        "## Findings",
        f"- Duplicate timestamps: {rep['duplicate_timestamps']}",
        f"- Time gaps: {rep['gap_count']} (est. missing candles: {rep['missing_candles_est']}, largest: {rep['largest_gap']})",
        f"- Invalid OHLC rows: {rep['invalid_ohlc_rows']}",
        f"- NaN / non-positive / zero-volume rows: {rep['nan_rows']} / {rep['nonpositive_price_rows']} / {rep['zero_volume_rows']}",
        f"- Extreme log-return jumps (>8σ): {rep['extreme_jumps_8sigma']} (flagged for inspection, not removed)",
        f"- Log-return: mean={rep['ret_mean']:.2e}, std={rep['ret_std']:.4f}, min={rep['ret_min']:.4f}, max={rep['ret_max']:.4f}",
        "",
        "## Caveats (do not ignore)",
        "- `volume` is venue tick/market volume, **not** exchange-wide traded BTC volume.",
        "- Gaps are reported, never silently interpolated.",
        "- OHLC does not resolve intrabar order of events; Phase 3/4 use conservative assumptions.",
    ]
    open(md_path, "w", encoding="utf-8").write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="Phase 1: BTCUSD data ingestion & audit")
    ap.add_argument("--source", default="mt5", choices=["mt5","binance","csv","synthetic"],
                    help="data source (default mt5, per the project spec)")
    ap.add_argument("--symbol", default=None,
                    help="MT5: broker's BTCUSD symbol (e.g. BTCUSD, BTCUSD.a). Binance: BTCUSDT")
    ap.add_argument("--interval", default="1h", choices=list(INTERVAL_MS))
    ap.add_argument("--market", default="futures", choices=["futures","spot"], help="Binance only")
    ap.add_argument("--start", default=None, help="YYYY-MM-DD (default ~3y back)")
    ap.add_argument("--end", default=None)
    ap.add_argument("--csv", default=None, help="load existing OHLCV csv instead of fetching")
    ap.add_argument("--synthetic", action="store_true", help="offline synthetic series for tests")
    # MT5 optional explicit login (usually not needed if terminal already logged in)
    ap.add_argument("--mt5_login", default=None); ap.add_argument("--mt5_password", default=None)
    ap.add_argument("--mt5_server", default=None)
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    # back-compat: --csv or --synthetic flags override --source
    if a.csv: a.source = "csv"
    if a.synthetic: a.source = "synthetic"

    outdir = os.path.join(a.root, OUTDIR)
    os.makedirs(outdir, exist_ok=True)
    now_ms = int(time.time()*1000)
    end_ms = int(datetime.strptime(a.end,"%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()*1000) if a.end else now_ms
    start_ms = (int(datetime.strptime(a.start,"%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()*1000)
                if a.start else end_ms - int(3*365.25*86400*1000))

    broker = None
    if a.source == "synthetic":
        print("[phase1] generating SYNTHETIC data (offline test only)")
        df = make_synthetic(a.interval, start_ms, end_ms)
        src = "synthetic"
    elif a.source == "csv":
        print(f"[phase1] loading {a.csv}")
        df = pd.read_csv(a.csv)
        tcol = "timestamp" if "timestamp" in df.columns else df.columns[0]
        df["timestamp"] = pd.to_datetime(df[tcol], utc=True)
        for c in ["open","high","low","close","volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        if "quote_volume" not in df: df["quote_volume"] = df["volume"]*df["close"]
        if "trades" not in df: df["trades"] = 0
        src = f"csv:{os.path.basename(a.csv)}"
    elif a.source == "mt5":
        symbol = a.symbol or "BTCUSD"
        print(f"[phase1] fetching {symbol} {a.interval} from MetaTrader 5 terminal")
        df, broker = fetch_mt5(symbol, a.interval, start_ms, end_ms,
                               a.mt5_login, a.mt5_password, a.mt5_server)
        src = f"mt5:{broker.get('broker_server')}:{symbol}"
    else:  # binance
        symbol = a.symbol or "BTCUSDT"
        print(f"[phase1] fetching {symbol} {a.interval} [{a.market}] from Binance")
        df = fetch_binance(symbol, a.interval, a.market, start_ms, end_ms)
        src = f"binance:{a.market}:{symbol}"

    df = clean(df)
    if len(df) < 50:
        raise SystemExit("Too few rows after cleaning.")

    rep = audit(df, a.interval)
    rep["source"] = src
    if broker:
        rep["mt5_symbol_spec"] = broker   # broker-specific symbol identity (spec requirement)
    rep["generated_utc"] = datetime.now(timezone.utc).isoformat()

    csv_path = os.path.join(outdir, f"btcusd_{a.interval}.csv")
    df.to_csv(csv_path, index=False)
    json.dump(rep, open(os.path.join(outdir,"data_quality.json"), "w", encoding="utf-8"), indent=2)
    write_report(rep, os.path.join(outdir,"data_quality_report.md"))
    plot_overview(df, os.path.join(outdir,"price_volume.png"))

    print(f"[phase1] rows={len(df)}  verdict={'PASS' if rep['PASS'] else 'REVIEW'}  -> {csv_path}")
    if not rep["PASS"]:
        print("[phase1] WARNING: audit flagged issues; inspect data_quality_report.md before Phase 2.")


if __name__ == "__main__":
    main()
