# Genx — Gold Paper Trader 🥇

A **paper-money** gold trading bot. It trades XAU/USD (via GC=F gold
futures data) with a virtual $10,000 account — **no real money, no broker,
no exchange orders, ever**. It exists to prove (or disprove) that its
model has a real edge before any discussion of real trading.

## The model (v2)

- LightGBM regressor predicting the next hour's gold return from 18
  features: multi-horizon log returns, RSI, EMA ratios, ATR, Bollinger
  position, DXY (dollar index) and US 10-year yield moves, trading-session
  flags and EMA200 trend flags.
- Retrained every run on the trailing 180 days of 1-hour candles.
- **EMA200 trend filter** — no shorts in an uptrend, no longs in a downtrend.
- **Hysteresis entries** — opens only when the prediction clears ±0.05%,
  exits when the prediction flips sign.
- Trades only during the London / London–New York sessions
  (13:00–23:00 Dhaka time), with 0.015%-per-side costs applied, exactly as
  in the walk-forward backtest (v2: −0.01% total vs buy-and-hold −1.95%,
  max drawdown −9.5%).

## How it runs

- A **GitHub Actions workflow** (`.github/workflows/gold-bot.yml`) runs
  `paper_trader.py` **every hour**. Each run: answers any Telegram
  commands, refreshes the price data from Yahoo Finance, retrains the
  model, evaluates the latest completed 1-hour candle, and opens/closes
  at most one paper position.
- GitHub runners are wiped after each run, so the bot **commits its state
  back to this repo** every run: `state.json` (account + position),
  `paper_trades.csv` (the trade journal) and the refreshed `data/` CSVs.
  Those commits also keep the hourly schedule alive (GitHub disables
  schedules after 60 days of repo inactivity).
- Control panel is Telegram: **@Genx_trade_bot** — `/status`, `/pnl`,
  `/trades`, `/pause`, `/resume`, `/report`. Trade opens/closes are
  announced there automatically.

## The gate

Step 5 passes only when the live paper record shows **all three**:

1. **100+ closed paper trades**
2. **Beats simply holding gold** over the same period
3. **Max drawdown under 15%**

Until then: paper only.

## Owner setup checklist

1. Add the two repo Secrets — **Settings → Secrets and variables →
   Actions → New repository secret**:
   - `TELEGRAM_BOT_TOKEN` — the @Genx_trade_bot token from BotFather
   - `TELEGRAM_CHAT_ID` — your Telegram chat ID
   (The workflow writes these into a `.env` file at run time; they never
   appear in the code or in git.)
2. Make sure **Actions** are enabled for the repo (Actions tab).
3. Run it once by hand to test: **Actions tab → Gold Paper Trader →
   Run workflow**. A green run + a "bot: hourly state update" commit
   means everything works.
4. Tell Muse once it's live here, so the old hourly run on Muse's
   machine gets switched off — only one copy should ever trade the
   account.

## Files

| File | What it is |
|---|---|
| `paper_trader.py` | The bot: one run = one hourly step |
| `model_gold_v2.py` | The v2 backtest the live rules were copied from (reference) |
| `fetch_yahoo.py` | Original Yahoo data puller (reference) |
| `fetch_gold.py` | Dukascopy spot-gold research downloader (reference) |
| `state.json` | Live paper account state (updated by the bot) |
| `paper_trades.csv` | Journal of closed paper trades (created on first close) |
| `data/` | GC=F 1h candles + DXY / TNX daily series (refreshed hourly) |
