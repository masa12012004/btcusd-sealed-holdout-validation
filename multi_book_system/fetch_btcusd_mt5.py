"""
fetch_btcusd_mt5.py
===================
Pull BTCUSD OHLCV history out of a running MetaTrader 5 terminal and save one
CSV per timeframe into ./input_files/.

Requested coverage
------------------
    W1   -> last 10 years
    D1   -> last 10 years
    H4   -> last  8 years
    H1   -> last  4 years
    M15  -> last  2 years
    M5   -> last 99,000 bars
    M1   -> last 99,000 bars

Usage
-----
    pip install MetaTrader5 pandas
    python fetch_btcusd_mt5.py
    python fetch_btcusd_mt5.py --symbol BTCUSD.a          # force a symbol name
    python fetch_btcusd_mt5.py --outdir <project-root>/data     # override output dir
    python fetch_btcusd_mt5.py --terminal "C:/Program Files/MetaTrader 5/terminal64.exe"

Notes
-----
* Run this with 64-bit Python on Windows, with the MT5 terminal installed
  (it will be launched/attached automatically).
* Timestamps are BROKER SERVER TIME (that is what MT5 returns), written as
  naive ISO strings. Most crypto brokers run UTC+2/+3.
* How far back you actually get is capped by what your broker stores and by
  Tools > Options > Charts > "Max bars in chart" in the terminal. Set that to
  Unlimited before running if you want full depth.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    import MetaTrader5 as mt5
except ImportError:  # pragma: no cover
    sys.exit(
        "MetaTrader5 package not found.\n"
        "Install it with:  pip install MetaTrader5\n"
        "(requires 64-bit Python on Windows)"
    )

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    sys.exit("pandas not found.  Install it with:  pip install pandas")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

DEFAULT_SYMBOL = "BTCUSD"

# (label, mt5 timeframe constant, spec)
#   spec = {"years": N}  -> everything from now-N years up to the latest bar
#   spec = {"bars":  N}  -> the most recent N bars
TIMEFRAMES: list[tuple[str, int, dict]] = [
    ("W1",  mt5.TIMEFRAME_W1,  {"years": 10}),
    ("D1",  mt5.TIMEFRAME_D1,  {"years": 10}),
    ("H4",  mt5.TIMEFRAME_H4,  {"years": 8}),
    ("H1",  mt5.TIMEFRAME_H1,  {"years": 4}),
    ("M15", mt5.TIMEFRAME_M15, {"years": 2}),
    ("M5",  mt5.TIMEFRAME_M5,  {"bars": 99_000}),
    ("M1",  mt5.TIMEFRAME_M1,  {"bars": 99_000}),
]

CHUNK = 20_000          # bars per request while paginating
MAX_EMPTY_RETRIES = 5   # retries while the terminal back-fills history
RETRY_SLEEP = 2.0       # seconds between retries

COLUMNS = ["time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def die(msg: str) -> "NoReturn":  # type: ignore[valid-type]
    log(f"ERROR: {msg}")
    err = mt5.last_error()
    if err and err[0] != 1:
        log(f"MT5 last_error: {err}")
    mt5.shutdown()
    sys.exit(1)


def connect(terminal_path: str | None) -> None:
    ok = mt5.initialize(terminal_path) if terminal_path else mt5.initialize()
    if not ok:
        die("mt5.initialize() failed. Is MetaTrader 5 installed and logged in?")

    info = mt5.terminal_info()
    acct = mt5.account_info()
    log(f"Connected to MT5 build {mt5.version()[1]} | {info.company if info else '?'}")
    if acct:
        log(f"Account {acct.login} @ {acct.server}")


def resolve_symbol(requested: str) -> str:
    """Find the broker's actual name for BTCUSD (BTCUSD, BTCUSD.a, BTCUSDm, ...)."""
    if mt5.symbol_info(requested) is not None:
        mt5.symbol_select(requested, True)
        return requested

    log(f"'{requested}' not found - searching Market Watch for a BTC/USD symbol...")
    all_symbols = mt5.symbols_get() or ()
    candidates = [
        s.name for s in all_symbols
        if "BTC" in s.name.upper() and "USD" in s.name.upper()
    ]
    if not candidates:
        die("No BTC/USD symbol found on this account. Pass one with --symbol.")

    # Prefer the plainest name (shortest, then alphabetical).
    candidates.sort(key=lambda n: (len(n), n))
    chosen = candidates[0]
    log(f"Found {len(candidates)} candidate(s): {', '.join(candidates[:10])}")
    log(f"Using '{chosen}'")
    if not mt5.symbol_select(chosen, True):
        die(f"Could not enable '{chosen}' in Market Watch.")
    return chosen


def _rates_to_frame(rates) -> pd.DataFrame:
    df = pd.DataFrame(rates)
    if df.empty:
        return df
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = 0
    return df[COLUMNS]


def fetch_by_bars(symbol: str, tf: int, label: str, total: int) -> pd.DataFrame:
    """Most recent `total` bars, walked backwards in chunks from position 0."""
    frames: list[pd.DataFrame] = []
    collected = 0
    pos = 0
    empty_retries = 0

    while collected < total:
        want = min(CHUNK, total - collected)
        rates = mt5.copy_rates_from_pos(symbol, tf, pos, want)

        if rates is None or len(rates) == 0:
            if collected == 0 and empty_retries < MAX_EMPTY_RETRIES:
                empty_retries += 1
                log(f"  {label}: no data yet, waiting for history download "
                    f"({empty_retries}/{MAX_EMPTY_RETRIES})...")
                time.sleep(RETRY_SLEEP)
                continue
            break  # broker has nothing older

        frames.append(_rates_to_frame(rates))
        collected += len(rates)
        pos += len(rates)
        log(f"  {label}: {collected:,} / {total:,} bars")

        if len(rates) < want:
            break  # hit the start of available history

    return _finalise(frames)


def fetch_by_years(symbol: str, tf: int, label: str, years: int) -> pd.DataFrame:
    """Everything from (now - years) to the latest bar, paginated backwards."""
    start_dt = datetime.now(timezone.utc) - timedelta(days=int(years * 365.25))
    start_ts = int(start_dt.timestamp())

    frames: list[pd.DataFrame] = []
    cursor = datetime.now(timezone.utc) + timedelta(days=2)  # safely past the last bar
    total = 0
    empty_retries = 0

    while True:
        rates = mt5.copy_rates_from(symbol, tf, cursor, CHUNK)

        if rates is None or len(rates) == 0:
            if total == 0 and empty_retries < MAX_EMPTY_RETRIES:
                empty_retries += 1
                log(f"  {label}: no data yet, waiting for history download "
                    f"({empty_retries}/{MAX_EMPTY_RETRIES})...")
                time.sleep(RETRY_SLEEP)
                continue
            break

        chunk_df = _rates_to_frame(rates)
        frames.append(chunk_df)
        total += len(chunk_df)

        earliest = int(chunk_df["time"].min())
        log(f"  {label}: {total:,} bars, back to {ts_str(earliest)[:10]}")

        if earliest <= start_ts:
            break
        if len(rates) < CHUNK:
            break  # start of available history

        next_cursor = datetime.fromtimestamp(earliest - 1, tz=timezone.utc)
        if next_cursor >= cursor:      # no progress -> bail out instead of looping
            break
        cursor = next_cursor

    df = _finalise(frames)
    if not df.empty:
        df = df[df["time"] >= start_ts].reset_index(drop=True)
    return df


def ts_str(ts: int) -> str:
    """Epoch seconds -> naive broker-time string."""
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).replace(tzinfo=None).isoformat(sep=" ")


def _finalise(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset="time").sort_values("time").reset_index(drop=True)
    return df


def write_csv(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    # Broker server time, kept naive on purpose.
    out.insert(0, "datetime", pd.to_datetime(out["time"], unit="s"))
    out = out.drop(columns=["time"])
    out = out.rename(columns={"tick_volume": "volume"})
    # ATOMIC write: build a temp file in the same directory, then rename over the
    # target. os.replace is atomic on Windows and POSIX, so any reader either sees
    # the complete previous file or the complete new one - never a half-written one.
    #
    # This matters as soon as fetching is not strictly sequential with Phase 1. A
    # plain to_csv truncates the file and streams into it, so a fetch running while
    # Phase 1 reads would hand Phase 1 a truncated CSV, and pandas would parse it
    # without complaint - a silent data corruption that no gate downstream checks.
    tmp = path.with_suffix(path.suffix + ".tmp")
    out.to_csv(tmp, index=False)
    os.replace(tmp, path)
    log(f"  -> {path.name}: {len(out):,} rows "
        f"({out['datetime'].iloc[0]} .. {out['datetime'].iloc[-1]})")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser(description="Export BTCUSD OHLCV from MetaTrader 5.")
    ap.add_argument("--symbol", default=DEFAULT_SYMBOL,
                    help=f"Symbol name (default: {DEFAULT_SYMBOL})")
    ap.add_argument("--outdir", default=None,
                    help="Output folder (default: ./input_files next to this script)")
    ap.add_argument("--terminal", default=None,
                    help="Full path to terminal64.exe, if auto-detection fails")
    args = ap.parse_args()

    outdir = Path(args.outdir) if args.outdir else Path(__file__).resolve().parent / "input_files"
    outdir.mkdir(parents=True, exist_ok=True)
    log(f"Output folder: {outdir}")

    connect(args.terminal)
    symbol = resolve_symbol(args.symbol)

    summary: list[tuple[str, int, str, str]] = []

    for label, tf, spec in TIMEFRAMES:
        target = f"{spec['years']}y" if "years" in spec else f"{spec['bars']:,} bars"
        log(f"Fetching {symbol} {label} ({target})...")

        if "years" in spec:
            df = fetch_by_years(symbol, tf, label, spec["years"])
        else:
            df = fetch_by_bars(symbol, tf, label, spec["bars"])

        if df.empty:
            log(f"  !! {label}: no data returned - skipped")
            summary.append((label, 0, "-", "-"))
            continue

        path = outdir / f"{symbol}_{label}.csv"
        write_csv(df, path)
        summary.append((
            label,
            len(df),
            ts_str(df["time"].iloc[0]),
            ts_str(df["time"].iloc[-1]),
        ))

    mt5.shutdown()

    print("\n" + "=" * 78)
    print(f"{'TF':<5}{'ROWS':>10}  {'FIRST BAR':<21}{'LAST BAR':<21}")
    print("-" * 78)
    for label, rows, first, last in summary:
        print(f"{label:<5}{rows:>10,}  {first:<21}{last:<21}")
    print("=" * 78)
    print(f"CSV files written to: {outdir}")


if __name__ == "__main__":
    main()
