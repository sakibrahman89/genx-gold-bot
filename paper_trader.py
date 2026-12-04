"""Gold Step 5: live paper-trading runner for the v2 model.

One invocation = one step (designed to be run hourly by cron):
  1. Poll Telegram for commands from Sakib's chat (/status /pnl /trades
     /pause /resume /report) and apply them.
  2. Refresh GC=F 1h + DXY/TNX data from Yahoo Finance.
  3. Retrain the v2 LightGBM model on the trailing 180 days and evaluate
     the latest COMPLETED 1h candle (guarded by last_processed in state,
     so re-runs never double-trade).
  4. Apply v2 position rules to the paper account, journal closed trades,
     and send Telegram alerts on open/close.

PAPER ONLY. No real money, no broker/exchange orders, no grid/martingale,
no leverage beyond the 1x method used in the v2 backtest.
"""
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
STATE_PATH = os.path.join(BASE, "state.json")
JOURNAL_PATH = os.path.join(BASE, "paper_trades.csv")
ENV_PATH = os.path.join(BASE, ".env")

START_EQUITY = 10_000.0
COST = 0.00015          # 0.015% per side, same as backtest
ENTER = 0.0005          # hysteresis entry threshold |pred| > 0.05%
BARS_DAY = 23
TRAIN_N = 180 * BARS_DAY
FEATS = ["ret1", "ret3", "ret6", "ret12", "ret24", "ret48", "rsi", "ema12r",
         "ema_r", "atrp", "bbpos", "dxy_ret", "tnx_chg", "sess_overlap",
         "sess_london", "hour", "trend_up", "trend_dn"]
JOURNAL_FIELDS = ["trade_id", "entry_time_utc", "entry_time_dhaka",
                  "exit_time_utc", "exit_time_dhaka", "direction",
                  "entry_price", "exit_price", "gross_pct", "cost_pct",
                  "net_pct", "pnl_usd", "equity_after", "exit_reason"]


def log(msg):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{ts}] {msg}", flush=True)


# ---------------------------------------------------------------- Telegram
def load_env():
    env = {}
    with open(ENV_PATH) as f:
        for line in f:
            line = line.strip()
            if line and "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


class Telegram:
    def __init__(self, token, chat_id):
        import requests
        self.requests = requests
        self.base = f"https://api.telegram.org/bot{token}"
        self.chat_id = str(chat_id)

    def send(self, text):
        try:
            r = self.requests.post(
                f"{self.base}/sendMessage",
                json={"chat_id": self.chat_id, "text": text},
                timeout=30)
            ok = r.ok and r.json().get("ok", False)
            if not ok:
                log(f"Telegram send failed: {r.text[:200]}")
            return ok
        except Exception as e:
            log(f"Telegram send error: {e}")
            return False

    def get_updates(self, offset):
        try:
            r = self.requests.get(
                f"{self.base}/getUpdates",
                params={"offset": offset, "timeout": 0},
                timeout=30)
            if r.ok:
                return r.json().get("result", [])
            log(f"getUpdates failed: {r.text[:200]}")
        except Exception as e:
            log(f"getUpdates error: {e}")
        return None


# ------------------------------------------------------------------- State
def default_state():
    return {
        "equity": START_EQUITY,          # realised equity (after closed trades)
        "peak_equity": START_EQUITY,     # peak mark-to-market equity
        "position": None,                # {direction, entry_price, entry_time_utc, entry_time_dhaka, entry_pred}
        "paused": False,
        "last_processed_candle": None,   # ISO time of last evaluated candle
        "telegram_offset": 0,
        "trades_closed": 0,
        "bh_start_price": None,          # gold price when paper trading started
        "started_at": None,
        "last_price": None,
        "last_pred": None,
        "last_signal_time": None,
        "announced": False,
        "last_run_utc": None,            # heartbeat: when the last run happened
        "last_run_outcome": None,        # heartbeat: what the last run did
    }


def load_state():
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH) as f:
            s = json.load(f)
        d = default_state()
        d.update(s)
        return d
    return default_state()


def save_state(state):
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_PATH)


# -------------------------------------------------------------------- Data
def _flatten(df):
    df.columns = [c[0].lower() if isinstance(c, tuple) else str(c).lower()
                  for c in df.columns]
    return df


def refresh_data():
    """Pull fresh Yahoo data and merge into the CSVs. Returns True on success."""
    import yfinance as yf

    def pull(ticker, **kw):
        for attempt in range(3):
            try:
                df = yf.download(ticker, progress=False, auto_adjust=False, **kw)
                if len(df):
                    return df
            except Exception as e:
                log(f"{ticker} attempt {attempt} failed: {str(e)[:120]}")
            time.sleep(5)
        return pd.DataFrame()

    g = pull("GC=F", period="5d", interval="1h")
    if not len(g):
        return False
    g = _flatten(g).reset_index()
    g = g.rename(columns={g.columns[0]: "time_utc"})
    g["time_utc"] = pd.to_datetime(g["time_utc"], utc=True)
    g = g[["time_utc", "open", "high", "low", "close", "volume"]].dropna()
    path = os.path.join(DATA, "gcf_1h.csv")
    old = pd.read_csv(path, parse_dates=["time_utc"])
    merged = (pd.concat([old, g]).drop_duplicates("time_utc")
              .sort_values("time_utc").reset_index(drop=True))
    merged.to_csv(path, index=False)
    log(f"GC=F refreshed: {len(merged)} candles, last {merged['time_utc'].iloc[-1]}")

    for ticker, name in [("DX-Y.NYB", "dxy"), ("^TNX", "tnx")]:
        d = pull(ticker, period="3mo", interval="1d")
        if not len(d):
            log(f"{ticker} refresh empty — keeping existing {name} data")
            continue
        d = _flatten(d).reset_index()
        d = d.rename(columns={d.columns[0]: "date"})
        d["date"] = (pd.to_datetime(d["date"], utc=True)
                     .dt.tz_localize(None).dt.normalize())
        d = d[["date", "close"]].rename(columns={"close": name})
        path = os.path.join(DATA, f"{name}_daily.csv")
        old = pd.read_csv(path, parse_dates=["date"])
        merged = (pd.concat([old, d]).drop_duplicates("date")
                  .sort_values("date").reset_index(drop=True))
        merged.to_csv(path, index=False)
        log(f"{name} refreshed: {len(merged)} rows, last {merged['date'].iloc[-1].date()}")
    return True


def build_features():
    """Replicates model_gold_v2.py feature engineering exactly."""
    df = pd.read_csv(os.path.join(DATA, "gcf_1h.csv"),
                     parse_dates=["time_utc"]).sort_values("time_utc")
    df = df.drop_duplicates("time_utc").reset_index(drop=True)
    df["day"] = df["time_utc"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    for name in ("dxy", "tnx"):
        d = pd.read_csv(os.path.join(DATA, f"{name}_daily.csv"), parse_dates=["date"])
        df = df.merge(d, left_on="day", right_on="date", how="left").drop(columns="date")
        df[name] = df[name].ffill()
    df = df.drop(columns="day")
    df["dxy_ret"] = np.log(df["dxy"] / df["dxy"].shift(24))
    df["tnx_chg"] = df["tnx"] - df["tnx"].shift(24)

    c = df["close"]
    df["ret1"] = np.log(c / c.shift(1))
    for n in (3, 6, 12, 24, 48):
        df[f"ret{n}"] = np.log(c / c.shift(n))
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = 100 - 100 / (1 + gain / loss)
    df["ema12r"] = c / c.ewm(span=12).mean() - 1
    df["ema_r"] = c.ewm(span=24).mean() / c.ewm(span=96).mean() - 1
    tr = pd.concat([df["high"] - df["low"], (df["high"] - c.shift()).abs(),
                    (df["low"] - c.shift()).abs()], axis=1).max(axis=1)
    df["atrp"] = tr.rolling(14).mean() / c
    bb_m, bb_s = c.rolling(20).mean(), c.rolling(20).std()
    df["bbpos"] = (c - bb_m) / (2 * bb_s)
    ema200 = c.ewm(span=200).mean()
    df["trend_up"] = ((c > ema200) & (ema200 > ema200.shift(24))).astype(int)
    df["trend_dn"] = ((c < ema200) & (ema200 < ema200.shift(24))).astype(int)
    dhaka_h = df["time_utc"].dt.tz_convert("Asia/Dhaka").dt.hour
    df["sess_overlap"] = ((dhaka_h >= 19) & (dhaka_h < 23)).astype(int)
    df["sess_london"] = ((dhaka_h >= 13) & (dhaka_h < 19)).astype(int)
    df["in_session"] = ((dhaka_h >= 13) & (dhaka_h < 23)).astype(int)
    df["hour"] = dhaka_h
    df["target"] = np.log(c.shift(-1) / c)
    return df


# ------------------------------------------------------------------ Journal
def append_journal(row):
    new = not os.path.exists(JOURNAL_PATH)
    with open(JOURNAL_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=JOURNAL_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def read_journal(n=None):
    if not os.path.exists(JOURNAL_PATH):
        return []
    rows = pd.read_csv(JOURNAL_PATH).to_dict("records")
    return rows[-n:] if n else rows


# ------------------------------------------------------------------ Reports
def fmt_ts(ts_iso):
    if not ts_iso:
        return "-"
    return ts_iso


def mtm_equity(state):
    eq = state["equity"]
    pos = state["position"]
    if pos and state["last_price"]:
        unreal = pos["direction"] * (state["last_price"] / pos["entry_price"] - 1) - COST
        return eq * (1 + unreal)
    return eq


def drawdown_pct(state):
    peak = state["peak_equity"]
    if peak <= 0:
        return 0.0
    return (mtm_equity(state) / peak - 1) * 100


def status_text(state):
    pos = state["position"]
    if pos:
        side = "LONG 🟢" if pos["direction"] == 1 else "SHORT 🔴"
        pos_txt = (f"{side} @ {pos['entry_price']:.2f} "
                   f"(since {pos['entry_time_dhaka']} Dhaka)")
        if state["last_price"]:
            u = pos["direction"] * (state["last_price"] / pos["entry_price"] - 1) * 100
            pos_txt += f"\nUnrealised: {u:+.3f}% (price {state['last_price']:.2f})"
    else:
        pos_txt = "Flat (no open position)"
    bh_txt = ""
    if state["bh_start_price"] and state["last_price"]:
        bh_ret = (state["last_price"] / state["bh_start_price"] - 1) * 100
        strat_ret = (mtm_equity(state) / START_EQUITY - 1) * 100
        bh_txt = (f"\nSince start: strategy {strat_ret:+.2f}% vs buy-and-hold {bh_ret:+.2f}%")
    pred_txt = ""
    if state["last_pred"] is not None:
        pred_txt = (f"\nLast signal ({state['last_signal_time']}): "
                    f"pred {state['last_pred']*100:+.4f}%")
    return (
        "📊 Genx Gold Paper Trader — Status\n"
        f"State: {'⏸ PAUSED (no new entries)' if state['paused'] else '▶️ Running'}\n"
        f"Position: {pos_txt}\n"
        f"Equity: ${mtm_equity(state):,.2f} (realised ${state['equity']:,.2f})\n"
        f"Drawdown: {drawdown_pct(state):.2f}% (gate: > -15%)\n"
        f"Trades closed: {state['trades_closed']} / 100 (gate)"
        f"{bh_txt}{pred_txt}"
    )


def pnl_text(state):
    rows = read_journal()
    if not rows:
        return ("💰 P/L: no closed trades yet.\n"
                f"Equity: ${mtm_equity(state):,.2f} (started $10,000)")
    net = sum(float(r["net_pct"]) for r in rows)
    usd = sum(float(r["pnl_usd"]) for r in rows)
    wins = sum(1 for r in rows if float(r["net_pct"]) > 0)
    bh_txt = ""
    if state["bh_start_price"] and state["last_price"]:
        bh_ret = (state["last_price"] / state["bh_start_price"] - 1) * 100
        bh_txt = f"\nBuy-and-hold over same period: {bh_ret:+.2f}%"
    return (
        "💰 Genx Gold Paper Trader — P/L\n"
        f"Closed trades: {len(rows)} (wins {wins}, win rate {wins/len(rows)*100:.1f}%)\n"
        f"Sum of trade returns: {net:+.3f}%\n"
        f"Total P/L: ${usd:+,.2f}\n"
        f"Equity: ${mtm_equity(state):,.2f} (realised ${state['equity']:,.2f})\n"
        f"Drawdown: {drawdown_pct(state):.2f}%"
        f"{bh_txt}"
    )


def trades_text(state):
    rows = read_journal(5)
    if not rows:
        return "🧾 No closed trades yet."
    lines = ["🧾 Last closed trades:"]
    for r in rows:
        lines.append(
            f"#{r['trade_id']} {r['direction']} {float(r['entry_price']):.2f} → "
            f"{float(r['exit_price']):.2f} | net {float(r['net_pct']):+.3f}% "
            f"(${float(r['pnl_usd']):+,.2f}) | {r['exit_reason']} | "
            f"{r['exit_time_dhaka']} Dhaka")
    return "\n".join(lines)


def report_text(state):
    return ("📋 Genx Gold Paper Trader — Full Report\n\n"
            + status_text(state) + "\n\n" + pnl_text(state) + "\n\n"
            + trades_text(state)
            + "\n\nGate for Step 6 discussion: 100+ closed trades, beat "
              "buy-and-hold out-of-sample, drawdown < 15%. Paper only — "
              "no real money is used.")


# --------------------------------------------------------------------- Main
def main():
    env = load_env()
    token = env.get("TELEGRAM_BOT_TOKEN")
    chat_id = env.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        log("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in .env — exiting.")
        return 1
    tg = Telegram(token, chat_id)
    state = load_state()
    state["last_run_utc"] = datetime.now(timezone.utc).isoformat()
    first_run = state["started_at"] is None
    if first_run:
        state["started_at"] = datetime.now(timezone.utc).isoformat()

    # 1) Poll Telegram commands (only from Sakib's stored chat ID)
    pending_replies = []
    updates = tg.get_updates(state["telegram_offset"])
    if updates:
        for u in updates:
            state["telegram_offset"] = max(state["telegram_offset"],
                                            u["update_id"] + 1)
            msg = u.get("message") or u.get("edited_message") or {}
            if str(msg.get("chat", {}).get("id", "")) != tg.chat_id:
                continue
            text = (msg.get("text") or "").strip()
            cmd = text.split()[0].split("@")[0].lower() if text else ""
            if cmd in ("/pause",):
                state["paused"] = True
                pending_replies.append("⏸ Paused. No new entries will open "
                                       "(open positions can still exit).")
            elif cmd in ("/resume",):
                state["paused"] = False
                pending_replies.append("▶️ Resumed. New entries are allowed again.")
            elif cmd in ("/status", "/start"):
                pending_replies.append(("status",))
            elif cmd == "/pnl":
                pending_replies.append(("pnl",))
            elif cmd == "/trades":
                pending_replies.append(("trades",))
            elif cmd == "/report":
                pending_replies.append(("report",))
        if updates:
            log(f"Processed Telegram updates; offset now {state['telegram_offset']}")

    # 2) Refresh data — on failure exit cleanly, state (incl. any pause flag
    #    and update offset) is saved but no trading state is touched.
    try:
        ok = refresh_data()
    except Exception as e:
        log(f"Data refresh error: {e}")
        ok = False
    if not ok:
        log("Data refresh failed — exiting cleanly with no trading action.")
        for r in pending_replies:
            tg.send(status_text(state) if isinstance(r, tuple) else r)
        state["last_run_outcome"] = "data_refresh_failed"
        save_state(state)
        return 0

    # 3) Build features, find latest COMPLETED candle, train, predict
    import lightgbm as lgb
    df = build_features()
    now = pd.Timestamp.now(tz="UTC")
    completed = df[df["time_utc"] + pd.Timedelta(hours=1) <= now]
    feat = completed.dropna(subset=FEATS).reset_index(drop=True)
    if len(feat) <= TRAIN_N + 10:
        log("Not enough feature rows to train — exiting cleanly.")
        state["last_run_outcome"] = "not_enough_data"
        save_state(state)
        return 0
    sig = feat.iloc[-1]
    sig_time = sig["time_utc"].isoformat()
    price = float(sig["close"])
    state["last_price"] = price
    if state["bh_start_price"] is None:
        state["bh_start_price"] = price

    is_new_candle = state["last_processed_candle"] != sig_time
    pred = None
    if is_new_candle:
        train = feat.iloc[-(TRAIN_N + 1):-1].dropna(subset=["target"])
        model = lgb.LGBMRegressor(n_estimators=300, max_depth=4,
                                  learning_rate=0.04, subsample=0.8,
                                  colsample_bytree=0.8, n_jobs=2, verbose=-1)
        model.fit(train[FEATS], train["target"])
        pred = float(model.predict(feat.iloc[[-1]][FEATS])[0])
        state["last_pred"] = pred
        state["last_signal_time"] = sig_time
        log(f"New candle {sig_time}: close {price:.2f}, pred {pred*100:+.4f}%, "
            f"session={int(sig['in_session'])}, trend_up={int(sig['trend_up'])}, "
            f"trend_dn={int(sig['trend_dn'])}, paused={state['paused']}")

        # 4) v2 position rules (identical to model_gold_v2.py)
        pos = state["position"]
        cur = pos["direction"] if pos else 0
        want = cur
        if cur == 0:
            if pred > ENTER:
                want = 1
            elif pred < -ENTER:
                want = -1
        elif cur == 1 and pred < 0:
            want = 0
        elif cur == -1 and pred > 0:
            want = 0
        if int(sig["in_session"]) == 0:
            want = 0
        if want == -1 and int(sig["trend_up"]) == 1:
            want = 0
        if want == 1 and int(sig["trend_dn"]) == 1:
            want = 0
        if state["paused"] and cur == 0:
            want = 0

        dhaka_str = sig["time_utc"].tz_convert("Asia/Dhaka").strftime("%Y-%m-%d %H:%M")

        # Close first (exit reason mirrors the rule that fired)
        if pos and want == 0:
            if int(sig["in_session"]) == 0:
                reason = "session_end"
            elif (cur == 1 and int(sig["trend_dn"]) == 1) or \
                 (cur == -1 and int(sig["trend_up"]) == 1):
                reason = "trend_filter"
            else:
                reason = "signal_flip"
            gross_pct = cur * (price / pos["entry_price"] - 1) * 100
            cost_pct = 2 * COST * 100
            net_pct = gross_pct - cost_pct
            pnl_usd = state["equity"] * net_pct / 100
            state["equity"] *= (1 + net_pct / 100)
            state["trades_closed"] += 1
            append_journal({
                "trade_id": state["trades_closed"],
                "entry_time_utc": pos["entry_time_utc"],
                "entry_time_dhaka": pos["entry_time_dhaka"],
                "exit_time_utc": sig_time,
                "exit_time_dhaka": dhaka_str,
                "direction": "LONG" if cur == 1 else "SHORT",
                "entry_price": f"{pos['entry_price']:.4f}",
                "exit_price": f"{price:.4f}",
                "gross_pct": f"{gross_pct:.4f}",
                "cost_pct": f"{cost_pct:.4f}",
                "net_pct": f"{net_pct:.4f}",
                "pnl_usd": f"{pnl_usd:.2f}",
                "equity_after": f"{state['equity']:.2f}",
                "exit_reason": reason,
            })
            side = "LONG" if cur == 1 else "SHORT"
            tg.send(f"🔔 Paper trade CLOSED — {side}\n"
                    f"Entry {pos['entry_price']:.2f} → Exit {price:.2f}\n"
                    f"Net {net_pct:+.3f}% (${pnl_usd:+,.2f}) | reason: {reason}\n"
                    f"Equity: ${state['equity']:,.2f} | "
                    f"Trades closed: {state['trades_closed']}/100")
            log(f"Closed {side} @ {price:.2f}: net {net_pct:+.3f}% ({reason})")
            state["position"] = None
            cur = 0

        # Then open (never flip directly, same as backtest turnover handling)
        if state["position"] is None and want != 0:
            state["position"] = {
                "direction": want,
                "entry_price": price,
                "entry_time_utc": sig_time,
                "entry_time_dhaka": dhaka_str,
                "entry_pred": pred,
            }
            side = "LONG 🟢" if want == 1 else "SHORT 🔴"
            tg.send(f"🔔 Paper trade OPENED — {side}\n"
                    f"Entry: {price:.2f} at {dhaka_str} Dhaka\n"
                    f"Model prediction: {pred*100:+.4f}% next hour\n"
                    f"Equity: ${state['equity']:,.2f}")
            log(f"Opened {'LONG' if want == 1 else 'SHORT'} @ {price:.2f}")

        state["last_processed_candle"] = sig_time
    else:
        log(f"Latest completed candle {sig_time} already processed — no trading action.")

    # Mark-to-market peak / drawdown tracking
    mtm = mtm_equity(state)
    if mtm > state["peak_equity"]:
        state["peak_equity"] = mtm

    # 5) First-run announcement
    if not state["announced"]:
        pos = state["position"]
        pos_txt = ("Flat (no open position)" if not pos else
                   f"{'LONG' if pos['direction'] == 1 else 'SHORT'} @ {pos['entry_price']:.2f}")
        pred_txt = (f"{state['last_pred']*100:+.4f}%" if state["last_pred"] is not None
                    else "n/a")
        sent = tg.send(
            "🚀 Step 5 is LIVE — Genx Gold Paper Trading has started!\n\n"
            "Your v2 model is now trading gold (GC=F) on paper money, "
            "checked every hour. No real money is involved.\n\n"
            f"💰 Starting equity: $10,000 (virtual)\n"
            f"🥇 Gold price now: {price:.2f}\n"
            f"📡 Latest signal: {pred_txt} next-hour prediction\n"
            f"📌 Position: {pos_txt}\n\n"
            "Commands: /status /pnl /trades /pause /resume /report\n"
            "Gate to pass: 100+ trades, beat buy-and-hold, drawdown < 15%.")
        state["announced"] = bool(sent)
        log(f"Announcement sent: {sent}")

    # 6) Answer queued commands with fresh state
    for r in pending_replies:
        if isinstance(r, tuple):
            kind = r[0]
            tg.send({"status": status_text, "pnl": pnl_text,
                     "trades": trades_text, "report": report_text}[kind](state))
        else:
            tg.send(r)

    state["last_run_outcome"] = (
        f"processed {sig_time}" if is_new_candle
        else f"already_processed {sig_time}")
    save_state(state)
    log(f"Step done. Equity ${mtm_equity(state):,.2f}, "
        f"drawdown {drawdown_pct(state):.2f}%, "
        f"position {'open' if state['position'] else 'flat'}, "
        f"trades closed {state['trades_closed']}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
