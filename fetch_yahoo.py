import pandas as pd, yfinance as yf, time

def pull(ticker, **kw):
    for attempt in range(3):
        try:
            df = yf.download(ticker, progress=False, auto_adjust=False, **kw)
            if len(df): return df
        except Exception as e:
            print(ticker, "attempt", attempt, "fail:", str(e)[:100])
        time.sleep(5)
    return pd.DataFrame()

g = pull("GC=F", period="730d", interval="1h")
if len(g):
    g.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in g.columns]
    g = g.reset_index(); g = g.rename(columns={g.columns[0]: "time_utc"})
    g["time_utc"] = pd.to_datetime(g["time_utc"], utc=True)
    g = g[["time_utc","open","high","low","close","volume"]].dropna()
    g.to_csv("data/gcf_1h.csv", index=False)
    print("GC=F 1h:", len(g), g["time_utc"].iloc[0], "->", g["time_utc"].iloc[-1])

for t, name in [("DX-Y.NYB","dxy"), ("^TNX","tnx")]:
    d = pull(t, period="2y", interval="1d")
    if len(d):
        d.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in d.columns]
        d = d.reset_index(); d = d.rename(columns={d.columns[0]: "date"})
        d["date"] = pd.to_datetime(d["date"], utc=True).dt.tz_localize(None).dt.normalize()
        d[["date","close"]].rename(columns={"close":name}).to_csv(f"data/{name}_daily.csv", index=False)
        print(t, "daily:", len(d))
