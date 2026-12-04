"""Gold Step 4: v1 + three fixes.
1) Trend filter: EMA200 regime — no shorts in a rising uptrend, no longs in a falling downtrend.
2) Less turnover: enter only when |pred| > 0.05%, exit when pred crosses 0 (hysteresis).
3) Sessions: trades only 13:00-23:00 Dhaka (London + London-NY overlap); flat otherwise.
Same walk-forward protocol and costs as v1 so the comparison is fair."""
import numpy as np, pandas as pd, lightgbm as lgb

df = pd.read_csv("data/gcf_1h.csv", parse_dates=["time_utc"]).sort_values("time_utc")
df = df.drop_duplicates("time_utc").reset_index(drop=True)
df["day"] = df["time_utc"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
for name in ("dxy", "tnx"):
    d = pd.read_csv(f"data/{name}_daily.csv", parse_dates=["date"])
    df = df.merge(d, left_on="day", right_on="date", how="left").drop(columns="date")
    df[name] = df[name].ffill()
df = df.drop(columns="day")
df["dxy_ret"] = np.log(df["dxy"]/df["dxy"].shift(24))
df["tnx_chg"] = df["tnx"] - df["tnx"].shift(24)

c = df["close"]
df["ret1"] = np.log(c/c.shift(1))
for n in (3, 6, 12, 24, 48):
    df[f"ret{n}"] = np.log(c/c.shift(n))
delta = c.diff()
gain = delta.clip(lower=0).rolling(14).mean(); loss = (-delta.clip(upper=0)).rolling(14).mean()
df["rsi"] = 100 - 100/(1 + gain/loss)
df["ema12r"] = c/c.ewm(span=12).mean() - 1
df["ema_r"] = c.ewm(span=24).mean()/c.ewm(span=96).mean() - 1
tr = pd.concat([df["high"]-df["low"], (df["high"]-c.shift()).abs(), (df["low"]-c.shift()).abs()], axis=1).max(axis=1)
df["atrp"] = tr.rolling(14).mean()/c
bb_m, bb_s = c.rolling(20).mean(), c.rolling(20).std()
df["bbpos"] = (c - bb_m)/(2*bb_s)
ema200 = c.ewm(span=200).mean()
df["trend_up"] = ((c > ema200) & (ema200 > ema200.shift(24))).astype(int)
df["trend_dn"] = ((c < ema200) & (ema200 < ema200.shift(24))).astype(int)
dhaka_h = df["time_utc"].dt.tz_convert("Asia/Dhaka").dt.hour
df["sess_overlap"] = ((dhaka_h >= 19) & (dhaka_h < 23)).astype(int)
df["sess_london"] = ((dhaka_h >= 13) & (dhaka_h < 19)).astype(int)
df["in_session"] = ((dhaka_h >= 13) & (dhaka_h < 23)).astype(int)
df["hour"] = dhaka_h
df["target"] = np.log(c.shift(-1)/c)
FEATS = ["ret1","ret3","ret6","ret12","ret24","ret48","rsi","ema12r","ema_r","atrp","bbpos",
         "dxy_ret","tnx_chg","sess_overlap","sess_london","hour","trend_up","trend_dn"]
df = df.dropna().reset_index(drop=True)

COST, ENTER = 0.00015, 0.0005
BARS_DAY = 23
train_n, test_n = 180*BARS_DAY, 30*BARS_DAY
rows, equity, bh_equity, pos_all, real_all = [], [], [], [], []
start = train_n
while start + test_n <= len(df):
    tr_, te = df.iloc[start-train_n:start], df.iloc[start:start+test_n]
    m = lgb.LGBMRegressor(n_estimators=300, max_depth=4, learning_rate=0.04,
                          subsample=0.8, colsample_bytree=0.8, n_jobs=2, verbose=-1)
    m.fit(tr_[FEATS], tr_["target"])
    pred = m.predict(te[FEATS])
    pos = np.zeros(len(te), dtype=int)
    cur = 0
    for i in range(len(te)):
        p = pred[i]
        want = cur
        if cur == 0:
            if p > ENTER: want = 1
            elif p < -ENTER: want = -1
        elif cur == 1 and p < 0: want = 0
        elif cur == -1 and p > 0: want = 0
        if te["in_session"].iloc[i] == 0: want = 0
        if want == -1 and te["trend_up"].iloc[i] == 1: want = 0
        if want == 1 and te["trend_dn"].iloc[i] == 1: want = 0
        pos[i] = want; cur = want
    turnover = np.abs(np.diff(np.concatenate([[0], pos])))
    pnl = pos*te["target"].values - turnover*COST
    bh = te["target"].values
    equity.extend(np.cumsum(pnl)); bh_equity.extend(np.cumsum(bh))
    pos_all.extend(pos); real_all.extend(te["target"].values)
    rows.append({"window_end": str(te["time_utc"].iloc[-1].date()),
                 "strat_%": round(pnl.sum()*100, 2), "buyhold_%": round(bh.sum()*100, 2),
                 "changes": int((turnover > 0).sum())})
    start += test_n

eq = np.exp(np.array(equity)) - 1; bh = np.exp(np.array(bh_equity)) - 1
def maxdd(x):
    peak = np.maximum.accumulate(x + 1); return float(((x + 1)/peak - 1).min()*100)
pos_all, real_all = np.array(pos_all), np.array(real_all)
traded = pos_all != 0
wins = (pos_all[traded]*real_all[traded]) > 0
print(pd.DataFrame(rows).to_string(index=False))
print(f"\nV2 TESTED: {len(pos_all)} hours, {len(rows)} walk-forward windows")
print(f"Strategy total: {eq[-1]*100:+.2f}%  |  Buy & hold: {bh[-1]*100:+.2f}%")
print(f"Strategy max drawdown: {maxdd(eq):.2f}%  |  Buy & hold: {maxdd(bh):.2f}%")
print(f"In market: {traded.mean()*100:.0f}% of hours  |  Win rate (traded hours): {wins.mean()*100:.1f}%  |  Position changes: {int(sum(r['changes'] for r in rows))}")
print("\nV1 for comparison: total -2.95% | DD -18.71% | ~2900 changes | win 50.7%")
