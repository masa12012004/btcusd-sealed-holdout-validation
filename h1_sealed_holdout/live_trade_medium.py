#!/usr/bin/env python3
"""
LIVE MT5 EXECUTOR — BTCUSD, "medium" (H1) timeframe
===================================================
Places real market orders on your MetaTrader 5 account on each CLOSED H1 bar,
with a stop-loss and take-profit on every trade and hard risk caps.

!! READ THIS !!
  * The strategy behind the signal here has NO validated out-of-sample edge
    (the 2026-10-10 re-test disabled the medium book). This file is execution
    plumbing, not a proven money-maker. The default SIGNAL below is a simple,
    transparent placeholder you are expected to REPLACE with your own.
  * DEFAULT MODE IS DRY-RUN: it logs what it *would* do and places nothing.
  * Real orders require BOTH  --live  AND  --i-understand-risk .
  * Real MONEY (non-demo login) additionally requires  --allow-real-money .

Timeframe: H1 (the "medium" book). One decision per closed H1 bar.
Barriers:  ATR-based, TP = tp_mult*ATR, SL = sl_mult*ATR (default 2:1).
Sizing:    risk a fixed fraction of equity to the stop (default 0.25%).

Usage
-----
    pip install MetaTrader5 numpy pandas
    python live_trade_medium.py                      # DRY RUN, safe
    python live_trade_medium.py --live --i-understand-risk            # demo account
    python live_trade_medium.py --live --i-understand-risk --allow-real-money --risk-scale 0.25
Stop with Ctrl-C; open positions are left with their broker-side SL/TP.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

MAGIC = 770160                 # "medium" book id (matches btcusd_final convention)
STATE_FILE = "live_medium_state.json"
LOG_FILE = "live_medium.log"


# --------------------------------------------------------------------------- #
# small utils
# --------------------------------------------------------------------------- #
def log(msg):
    line = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} | {msg}"
    print(line, flush=True)
    try:
        open(LOG_FILE, "a", encoding="utf-8").write(line + "\n")
    except Exception:
        pass


def load_state():
    try:
        return json.load(open(STATE_FILE, encoding="utf-8"))
    except Exception:
        return {"last_bar": None, "day": None, "day_start_equity": None, "halted": ""}


def save_state(s):
    try:
        json.dump(s, open(STATE_FILE, "w", encoding="utf-8"), indent=2)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# SIGNAL  — REPLACE THIS with your own model. Must be computed on CLOSED bars.
# Returns +1 (long), -1 (short), 0 (flat). Uses only completed candles.
# --------------------------------------------------------------------------- #
def compute_signal(df):
    c = df["close"]
    ema_fast = c.ewm(span=24, adjust=False).mean()
    ema_slow = c.ewm(span=96, adjust=False).mean()
    mom = c.pct_change(24)
    f, s, m = ema_fast.iloc[-1], ema_slow.iloc[-1], mom.iloc[-1]
    if f > s and m > 0:
        return 1
    if f < s and m < 0:
        return -1
    return 0


def atr(df, n=14):
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean().iloc[-1]


# --------------------------------------------------------------------------- #
# MT5 helpers
# --------------------------------------------------------------------------- #
def mt5_init(mt5, login, password, server):
    kw = {}
    if login and password and server:
        kw = dict(login=int(login), password=password, server=server)
    if not mt5.initialize(**kw):
        raise SystemExit(f"mt5.initialize failed: {mt5.last_error()} — open MT5, log in, enable AutoTrading.")
    ai = mt5.account_info()
    if ai is None:
        raise SystemExit("account_info() is None — not logged in.")
    return ai


def pick_filling(mt5, info):
    # choose a filling mode the symbol actually supports
    fm = info.filling_mode
    if fm & 1:   return mt5.ORDER_FILLING_FOK
    if fm & 2:   return mt5.ORDER_FILLING_IOC
    return mt5.ORDER_FILLING_RETURN


def lots_for_risk(info, equity, risk_frac, stop_dist_price, max_leverage, entry):
    cs = info.trade_contract_size or 1.0
    risk_cash = equity * risk_frac
    if stop_dist_price <= 0:
        return 0.0
    raw = risk_cash / (stop_dist_price * cs)
    # leverage cap on notional
    max_lots_lev = (max_leverage * equity) / (entry * cs)
    raw = min(raw, max_lots_lev)
    step = info.volume_step or 0.01
    lots = math.floor(raw / step) * step
    lots = max(info.volume_min, min(lots, info.volume_max))
    return 0.0 if lots < info.volume_min else round(lots, 8)


def open_positions(mt5, symbol):
    pos = mt5.positions_get(symbol=symbol)
    return [p for p in (pos or []) if p.magic == MAGIC]


def send_order(mt5, symbol, info, side, lots, sl, tp, slippage_pts, dry):
    tick = mt5.symbol_info_tick(symbol)
    price = tick.ask if side > 0 else tick.bid
    req = {
        "action": mt5.TRADE_ACTION_DEAL, "symbol": symbol, "volume": float(lots),
        "type": mt5.ORDER_TYPE_BUY if side > 0 else mt5.ORDER_TYPE_SELL,
        "price": float(price), "sl": float(sl), "tp": float(tp),
        "deviation": int(slippage_pts), "magic": MAGIC,
        "comment": "medium_h1", "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": pick_filling(mt5, info),
    }
    if dry:
        log(f"DRY-RUN would {'BUY' if side>0 else 'SELL'} {lots} {symbol} @~{price:.2f} "
            f"SL {sl:.2f} TP {tp:.2f}")
        return None
    res = mt5.order_send(req)
    if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
        log(f"ORDER REJECTED retcode={getattr(res,'retcode',None)} {getattr(res,'comment','')}")
        return None
    log(f"ORDER FILLED {'BUY' if side>0 else 'SELL'} {lots} @ {res.price:.2f} "
        f"ticket={res.order} SL {sl:.2f} TP {tp:.2f}")
    return res


# --------------------------------------------------------------------------- #
# main loop
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Live MT5 executor — BTCUSD H1 (medium)")
    ap.add_argument("--symbol", default="BTCUSD")
    ap.add_argument("--risk-frac", type=float, default=0.0025, help="fraction of equity risked per trade (0.25%)")
    ap.add_argument("--risk-scale", type=float, default=1.0, help="multiply every size by this (start 0.25 live)")
    ap.add_argument("--tp-mult", type=float, default=2.0, help="TP = tp_mult * ATR")
    ap.add_argument("--sl-mult", type=float, default=1.0, help="SL = sl_mult * ATR")
    ap.add_argument("--atr-n", type=int, default=14)
    ap.add_argument("--max-leverage", type=float, default=5.0)
    ap.add_argument("--max-spread-mult", type=float, default=2.5, help="skip bar if spread > this * median")
    ap.add_argument("--daily-loss-limit", type=float, default=0.03, help="halt new entries after -3% day")
    ap.add_argument("--poll-seconds", type=int, default=20)
    ap.add_argument("--live", action="store_true", help="actually place orders (otherwise dry-run)")
    ap.add_argument("--i-understand-risk", action="store_true")
    ap.add_argument("--allow-real-money", action="store_true", help="required if the account is NOT a demo")
    ap.add_argument("--mt5-login", default=None); ap.add_argument("--mt5-password", default=None)
    ap.add_argument("--mt5-server", default=None)
    a = ap.parse_args()

    try:
        import MetaTrader5 as mt5
    except ImportError:
        raise SystemExit("pip install MetaTrader5 (Windows + MT5 terminal required).")

    dry = not (a.live and a.i_understand_risk)
    ai = mt5_init(mt5, a.mt5_login, a.mt5_password, a.mt5_server)
    is_demo = getattr(ai, "trade_mode", 0) == getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)
    if not dry and not is_demo and not a.allow_real_money:
        raise SystemExit("This is a REAL-money account. Re-run with --allow-real-money to trade it, "
                         "or test on a demo first. Refusing to place real orders without that flag.")

    sym = a.symbol
    if not mt5.symbol_select(sym, True):
        cands = [s.name for s in mt5.symbols_get() if "BTC" in s.name.upper()][:20]
        raise SystemExit(f"symbol {sym} not found. BTC-like: {cands} — pass --symbol.")
    info = mt5.symbol_info(sym)

    mode = "DRY-RUN (no orders)" if dry else (f"LIVE on {'DEMO' if is_demo else 'REAL'} account")
    log(f"start | {sym} H1 medium | mode={mode} | equity={ai.equity:.2f} {ai.currency} "
        f"| risk/trade={a.risk_frac*a.risk_scale*100:.3f}% | TP/SL={a.tp_mult}/{a.sl_mult}xATR")
    if not dry and not is_demo:
        log("WARNING: REAL money. Ctrl-C to abort now if unintended.")

    state = load_state()
    try:
        while True:
            now_day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if state.get("day") != now_day:
                state.update(day=now_day, day_start_equity=mt5.account_info().equity, halted="")
                save_state(state)

            # closed H1 bars (index -1 is the most recent CLOSED bar)
            rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, 300)
            if rates is None or len(rates) < 120:
                time.sleep(a.poll_seconds); continue
            df = pd.DataFrame(rates)
            df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
            # the last element is the still-forming bar; use the one before it (closed)
            closed = df.iloc[:-1].reset_index(drop=True)
            bar_t = str(closed["time"].iloc[-1])
            if bar_t == state.get("last_bar"):
                time.sleep(a.poll_seconds); continue          # already processed this bar
            state["last_bar"] = bar_t; save_state(state)

            acct = mt5.account_info()
            # --- kill switches ---
            if state.get("day_start_equity"):
                dd_day = acct.equity / state["day_start_equity"] - 1
                if dd_day <= -abs(a.daily_loss_limit):
                    log(f"HALT: daily loss {dd_day*100:.2f}% <= -{a.daily_loss_limit*100:.0f}%. No new entries today.")
                    time.sleep(a.poll_seconds); continue
            tick = mt5.symbol_info_tick(sym)
            spread = tick.ask - tick.bid
            med_spread = (closed["spread"].median() * info.point) if "spread" in closed else spread
            if med_spread > 0 and spread > a.max_spread_mult * med_spread:
                log(f"skip bar {bar_t}: spread {spread:.2f} > {a.max_spread_mult}x median {med_spread:.2f}")
                time.sleep(a.poll_seconds); continue

            held = open_positions(mt5, sym)
            if held:                                           # one position per book
                log(f"bar {bar_t}: already in a position ({held[0].type}), holding.")
                time.sleep(a.poll_seconds); continue

            sig = compute_signal(closed)
            if sig == 0:
                log(f"bar {bar_t}: signal flat — no trade.")
                time.sleep(a.poll_seconds); continue

            a_val = atr(closed, a.atr_n)
            if not np.isfinite(a_val) or a_val <= 0:
                time.sleep(a.poll_seconds); continue
            entry = tick.ask if sig > 0 else tick.bid
            if sig > 0:
                sl = entry - a.sl_mult * a_val; tp = entry + a.tp_mult * a_val
            else:
                sl = entry + a.sl_mult * a_val; tp = entry - a.tp_mult * a_val
            stop_dist = abs(entry - sl)
            lots = lots_for_risk(info, acct.equity, a.risk_frac * a.risk_scale,
                                 stop_dist, a.max_leverage, entry)
            if lots <= 0:
                log(f"bar {bar_t}: computed size below broker minimum for this stop "
                    f"(need bigger equity or wider risk). Skipping.")
                time.sleep(a.poll_seconds); continue

            send_order(mt5, sym, info, sig, lots, sl, tp, slippage_pts=20, dry=dry)
            time.sleep(a.poll_seconds)
    except KeyboardInterrupt:
        log("stopped by user. Open positions keep their broker-side SL/TP.")
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    main()
