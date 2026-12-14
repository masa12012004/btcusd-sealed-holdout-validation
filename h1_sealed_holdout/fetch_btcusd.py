#!/usr/bin/env python3
"""
Fetch BTCUSD OHLCV (candlestick) data from Binance at any timeframe and save to CSV.

Stdlib only -- no pip install required.

Examples
--------
    # Last ~1000 candles of 1h futures data (default)
    python fetch_btcusd.py --interval 1h

    # Daily spot data for a date range
    python fetch_btcusd.py --interval 1d --market spot --start 2021-01-01 --end 2024-12-31

    # 5-minute futures data from a start date to now
    python fetch_btcusd.py --interval 5m --start 2024-01-01

Valid intervals: 1m 3m 5m 15m 30m 1h 2h 4h 6h 8h 12h 1d 3d 1w 1M

Output: a CSV in the ./data/ subfolder, e.g. data/BTCUSDT_futures_1h_20240101_20241231.csv
Each row is one closed candle, timestamps in UTC.
"""

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

VALID_INTERVALS = {
    "1m", "3m", "5m", "15m", "30m",
    "1h", "2h", "4h", "6h", "8h", "12h",
    "1d", "3d", "1w", "1M",
}

# Approximate milliseconds per interval (used only to walk the window forward).
_MS = {
    "m": 60_000, "h": 3_600_000, "d": 86_400_000,
    "w": 604_800_000, "M": 2_592_000_000,  # 30d approx for 1M
}

MARKETS = {
    # market -> (base_url, klines_path, max_limit)
    "futures": ("https://fapi.binance.com", "/fapi/v1/klines", 1500),
    "spot":    ("https://api.binance.com",  "/api/v3/klines",  1000),
}

COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades",
    "taker_buy_base", "taker_buy_quote",
]


def interval_to_ms(interval: str) -> int:
    unit = interval[-1]
    qty = int(interval[:-1])
    return qty * _MS[unit]


def to_ms(date_str: str) -> int:
    """Parse YYYY-MM-DD or YYYY-MM-DD HH:MM:SS (UTC) to epoch ms."""
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(date_str, fmt).replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)
        except ValueError:
            continue
    raise ValueError(f"Unrecognized date: {date_str!r} (use YYYY-MM-DD)")


def fetch_page(base_url, path, params, retries=5):
    url = f"{base_url}{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "btcusd-fetcher/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            # 429/418 -> rate limited; back off. 451 -> geo-blocked.
            if e.code in (429, 418):
                wait = 2 ** attempt
                print(f"  rate limited ({e.code}), backing off {wait}s", file=sys.stderr)
                time.sleep(wait)
                continue
            if e.code == 451:
                raise SystemExit(
                    "Binance returned 451 (region-restricted). Try --market spot, "
                    "a VPN, or a different data source."
                )
            raise
        except (urllib.error.URLError, TimeoutError) as e:
            wait = 2 ** attempt
            print(f"  network error ({e}), retry in {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise SystemExit(f"Failed to fetch after {retries} retries: {url}")


def fetch_klines(symbol, interval, market, start_ms, end_ms):
    base_url, path, max_limit = MARKETS[market]
    step = interval_to_ms(interval)
    all_rows = []
    cursor = start_ms

    while cursor < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cursor,
            "endTime": end_ms,
            "limit": max_limit,
        }
        batch = fetch_page(base_url, path, params)
        if not batch:
            break

        all_rows.extend(batch)
        last_open = batch[-1][0]
        # Advance past the last candle we got.
        cursor = last_open + step

        last_dt = datetime.fromtimestamp(last_open / 1000, tz=timezone.utc)
        print(f"  fetched {len(batch):>4} rows, up to {last_dt:%Y-%m-%d %H:%M} UTC "
              f"(total {len(all_rows)})", file=sys.stderr)

        if len(batch) < max_limit:
            break  # reached the end of available data
        time.sleep(0.25)  # be polite to the API

    return all_rows


def write_csv(rows, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    seen = set()
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["open_time_utc"] + COLUMNS[1:])
        for r in rows:
            open_ms = r[0]
            if open_ms in seen:  # dedupe overlapping page edges
                continue
            seen.add(open_ms)
            open_iso = datetime.fromtimestamp(open_ms / 1000, tz=timezone.utc)\
                .strftime("%Y-%m-%d %H:%M:%S")
            w.writerow([
                open_iso, r[1], r[2], r[3], r[4], r[5],
                r[6], r[7], r[8], r[9], r[10],
            ])
    return len(seen)


def main():
    p = argparse.ArgumentParser(description="Fetch BTCUSD OHLCV from Binance into a CSV.")
    p.add_argument("--symbol", default="BTCUSDT", help="trading pair (default BTCUSDT)")
    p.add_argument("--interval", default="1h", help="timeframe, e.g. 1m 5m 1h 4h 1d 1w")
    p.add_argument("--market", choices=["futures", "spot"], default="futures",
                   help="futures (USDT-M perp) or spot (default futures)")
    p.add_argument("--start", help="start date YYYY-MM-DD (UTC). Default: last ~1000 candles")
    p.add_argument("--end", help="end date YYYY-MM-DD (UTC). Default: now")
    p.add_argument("--outdir", default="data", help="output folder (default ./data)")
    args = p.parse_args()

    if args.interval not in VALID_INTERVALS:
        raise SystemExit(f"Invalid interval {args.interval!r}. Valid: {sorted(VALID_INTERVALS)}")

    now_ms = int(time.time() * 1000)
    end_ms = to_ms(args.end) if args.end else now_ms
    if args.start:
        start_ms = to_ms(args.start)
    else:
        # default: roughly the last 1000 candles
        start_ms = end_ms - 1000 * interval_to_ms(args.interval)

    if start_ms >= end_ms:
        raise SystemExit("start must be before end")

    print(f"Fetching {args.symbol} {args.interval} [{args.market}] "
          f"from {datetime.fromtimestamp(start_ms/1000, tz=timezone.utc):%Y-%m-%d} "
          f"to {datetime.fromtimestamp(end_ms/1000, tz=timezone.utc):%Y-%m-%d} UTC",
          file=sys.stderr)

    rows = fetch_klines(args.symbol, args.interval, args.market, start_ms, end_ms)
    if not rows:
        raise SystemExit("No data returned.")

    tag_start = datetime.fromtimestamp(rows[0][0] / 1000, tz=timezone.utc).strftime("%Y%m%d")
    tag_end = datetime.fromtimestamp(rows[-1][0] / 1000, tz=timezone.utc).strftime("%Y%m%d")
    fname = f"{args.symbol}_{args.market}_{args.interval}_{tag_start}_{tag_end}.csv"
    out_path = os.path.join(args.outdir, fname)

    n = write_csv(rows, out_path)
    print(f"\nSaved {n} candles -> {out_path}")


if __name__ == "__main__":
    main()
