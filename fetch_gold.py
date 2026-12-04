#!/usr/bin/env python3
"""Gold Step 1 — XAU/USD history from Dukascopy (free tick feed).

Verified 2026-12-04: https://www.dukascopy.com/datafeed/XAUUSD/YYYY/MM/DD/HHh_ticks.bi5
redirects to datafeed.dukascopy.com, returns LZMA-compressed ticks, 20 bytes each:
  ms_offset u32 BE, ask u32 BE, bid u32 BE, ask_vol f32 BE, bid_vol f32 BE
  price = int / 1000 (USD per oz); mid = (ask+bid)/2/1000.
Pilot 2026-11-02 00:00 UTC: 90,890 bytes -> 426,940 decompressed -> 21,347 ticks,
first mid ~3594.7, spread ~0.37 — format confirmed.

Usage:
  python3 fetch_gold.py --start 2024-01-01 --end 2026-12-03   # full history (paced, resumable)
  python3 fetch_gold.py --start 2026-11-02 --end 2026-11-02   # pilot day
Output: gold/data/xauusd_1h.csv — UTC + Dhaka time, OHLC(mid), tick count, session tag.
Sessions (Dhaka): Asia 06:00-12:00, London 13:00-18:00, NY overlap 19:00-23:00
  (London-New York overlap 13:00-17:00 UTC = 19:00-23:00 Dhaka — most volatile window).
Pacing: 0.25s between hours; skip files already downloaded; weekends have no files (skip 404s).
"""
import argparse, lzma, os, struct, sys, time
from datetime import datetime, timedelta, timezone
import requests

BASE = "https://www.dukascopy.com/datafeed/XAUUSD"
RAW = os.path.join(os.path.dirname(__file__), "raw")
OUT = os.path.join(os.path.dirname(__file__), "data", "xauusd_1h.csv")

def fetch_hour(day, hour):
    path = os.path.join(RAW, f"{day:%Y%m%d}_{hour:02d}h.bi5")
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return path
    url = f"{BASE}/{day:%Y/%m/%d}/{hour:02d}h_ticks.bi5"
    # Dukascopy rate-limits hard: 1st file OK, then HTTP 429 for at least
    # several minutes (still 429 after a 60s wait on 2026-12-04). Back off
    # exponentially; do NOT hammer it. If bulk spot history stalls, use the
    # Yahoo GC=F fallback (COMEX gold futures, 1h, up to ~730 days) instead.
    for wait in (60, 300, 900):
        r = requests.get(url, timeout=60)
        if r.status_code == 200:
            with open(path, "wb") as f:
                f.write(r.content)
            return path
        print(f"  {url} -> {r.status_code}, waiting {wait}s", file=sys.stderr)
        time.sleep(wait)
    print(f"  giving up on {url} (still rate-limited)", file=sys.stderr)
    return None

def ticks_from(path, day, hour):
    base = datetime(day.year, day.month, day.day, hour, tzinfo=timezone.utc)
    with open(path, "rb") as f:
        raw = lzma.decompress(f.read(), format=lzma.FORMAT_AUTO)
    out = []
    for i in range(0, len(raw) - 19, 20):
        ms, ask, bid, _, _ = struct.unpack(">IIIff", raw[i:i+20])
        mid = (ask + bid) / 2000.0
        out.append((base + timedelta(milliseconds=ms), mid))
    return out

def session_tag(dt_dhaka):
    h = dt_dhaka.hour
    if 19 <= h < 23:
        return "london_ny_overlap"
    if 13 <= h < 19:
        return "london"
    if 6 <= h < 13:
        return "asia"
    return "off_hours"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    args = ap.parse_args()
    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date()
    import pandas as pd
    rows = []
    day = start
    while day <= end:
        if day.weekday() < 5:  # Mon-Fri; Dukascopy has no weekend files
            for hour in range(24):
                p = fetch_hour(day, hour)
                if p is None:
                    continue
                try:
                    ticks = ticks_from(p, day, hour)
                except Exception as e:
                    print("parse fail", p, e, file=sys.stderr)
                    continue
                if not ticks:
                    continue
                mids = [m for _, m in ticks]
                t0 = ticks[0][0]
                dhaka = t0.astimezone(timezone(timedelta(hours=6)))
                rows.append({
                    "time_utc": t0.strftime("%Y-%m-%d %H:%M:%S"),
                    "time_dhaka": dhaka.strftime("%Y-%m-%d %H:%M:%S"),
                    "open": mids[0], "high": max(mids), "low": min(mids),
                    "close": mids[-1], "ticks": len(mids),
                    "session": session_tag(dhaka),
                })
                print(t0, f"{mids[0]:.2f} -> {mids[-1]:.2f}", len(mids), "ticks")
        day += timedelta(days=1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df = pd.DataFrame(rows)
    if os.path.exists(OUT):
        old = pd.read_csv(OUT)
        df = pd.concat([old, df]).drop_duplicates(subset="time_utc").sort_values("time_utc")
    df.to_csv(OUT, index=False)
    print(f"Wrote {OUT}: {len(df)} 1h candles, "
          f"{df['time_utc'].iloc[0] if len(df) else '-'} -> {df['time_utc'].iloc[-1] if len(df) else '-'}")

if __name__ == "__main__":
    main()
