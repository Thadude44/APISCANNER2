
import streamlit as st
import requests, json
import pandas as pd
import numpy as np
from datetime import datetime, timezone

st.set_page_config(page_title="Forex Scanner — GPT-Gated (Twelve Data)", layout="wide")

# ---------- Indicators ----------
def ema(series, span): return series.ewm(span=span, adjust=False).mean()

def rsi(series, period=14):
    d = series.diff()
    gain = d.clip(lower=0).rolling(period).mean()
    loss = (-d.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss.replace(0, 1e-9))
    return 100 - (100 / (1 + rs))

def macd(series, fast=12, slow=26, signal=9):
    macd_line = series.ewm(span=fast, adjust=False).mean() - series.ewm(span=slow, adjust=False).mean()
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def true_range(df):
    prev_close = df['close'].shift(1)
    tr = pd.concat([(df['high'] - df['low']).abs(),
                    (df['high'] - prev_close).abs(),
                    (df['low']  - prev_close).abs()], axis=1).max(axis=1)
    return tr

def atr(df, period=14): return true_range(df).rolling(period).mean()

def compute_indicators(df):
    df = df.copy()
    df["ema200"] = ema(df["close"], 200)
    df["rsi14"]  = rsi(df["close"], 14)
    ml, sl, hist = macd(df["close"])
    df["macd"] = ml; df["macd_signal"] = sl; df["macd_hist"] = hist
    df["atr14"] = atr(df, 14)
    return df

def slope(series, window=20):
    if len(series) < window+1: return 0.0
    y = np.array(series[-window:]); x = np.arange(len(y))
    A = np.vstack([x, np.ones(len(x))]).T
    m, _ = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(m)

def m15_signal_row(df_m15, df_h1, idx):
    if idx <= 1: return None
    row = df_m15.iloc[idx]; h1 = df_h1.iloc[-2]
    entry = float(row["close"])
    long_ok  = (entry > row["ema200"]) and (float(h1["close"]) > float(h1["ema200"])) and (row["macd"] > row["macd_signal"]) and (50 <= row["rsi14"] <= 70)
    short_ok = (entry < row["ema200"]) and (float(h1["close"]) < float(h1["ema200"])) and (row["macd"] < row["macd_signal"]) and (30 <= row["rsi14"] <= 50)
    if not (long_ok or short_ok): return None
    return {"time": row["datetime"], "entry": float(entry), "atr": float(row["atr14"]), "direction": "LONG" if long_ok else "SHORT"}

# ---------- Sidebar ----------
st.sidebar.header("🔧 Scanner Settings")
td_key = st.sidebar.text_input("Twelve Data API Key", value=st.secrets.get("TWELVEDATA_API_KEY", ""), type="password")
openai_key = st.sidebar.text_input("OpenAI API Key (final gate)", value=st.secrets.get("OPENAI_API_KEY", ""), type="password")
tg_token = st.sidebar.text_input("Telegram Bot Token (optional)", value=st.secrets.get("TELEGRAM_BOT_TOKEN", ""), type="password")
tg_chat  = st.sidebar.text_input("Telegram Chat ID (optional)", value=st.secrets.get("TELEGRAM_CHAT_ID", ""))

symbols_default = "EUR/USD, GBP/USD, USD/JPY, AUD/USD, NZD/USD, USD/CAD, USD/CHF, EUR/JPY, GBP/JPY, XAU/USD"
symbols_text = st.sidebar.text_area("Assets (10 comma-separated)", value=symbols_default, height=80)

interval_minutes = st.sidebar.number_input("Scan every N minutes", min_value=5, max_value=60, value=15, step=5)
bars_to_send = st.sidebar.slider("Bars per TF sent to GPT", 20, 120, 60, step=10)  # controls token cost
atr_multiple_sl = st.sidebar.slider("ATR multiple for SL", 0.5, 2.0, 1.0, step=0.1)
max_hold_bars_m15 = st.sidebar.slider("Max M15 bars to hold (for simulation cues)", 8, 48, 24, step=2)

st.sidebar.markdown("---")
use_m5_confirmation = st.sidebar.checkbox("Require M5 micro-structure confirmation", value=True)
use_h4_regime = st.sidebar.checkbox("Require H4 regime filter (EMA200 slope)", value=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Probability thresholds")
threshold_rr1 = st.sidebar.slider("P(win) for 1:1", 0.50, 0.95, 0.80, step=0.01)
threshold_rr2 = st.sidebar.slider("P(win) for 1:2", 0.50, 0.95, 0.65, step=0.01)

# Auto-refresh
st.markdown(f"<meta http-equiv='refresh' content='{int(interval_minutes)*60}'>", unsafe_allow_html=True)

# ---------- State ----------
if "alerts" not in st.session_state: st.session_state["alerts"] = []
if "last_run" not in st.session_state: st.session_state["last_run"] = None

# ---------- Twelve Data fetch ----------
def fetch_td(symbol, interval, outputsize, api_key):
    url = "https://api.twelvedata.com/time_series"
    params = {"symbol": symbol, "interval": interval, "outputsize": outputsize, "apikey": api_key}
    r = requests.get(url, params=params, timeout=25)
    r.raise_for_status()
    data = r.json()
    if "values" not in data: return None
    df = pd.DataFrame(data["values"])
    for c in ["open","high","low","close","volume"]:
        if c in df.columns: df[c] = pd.to_numeric(df[c], errors="coerce")
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.sort_values("datetime").reset_index(drop=True)
    return df

def telegram_send(token, chat_id, text):
    if not (token and chat_id): return
    try:
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      json={"chat_id": chat_id, "text": text}, timeout=20)
    except Exception as e:
        st.toast(f"Telegram error: {e}")

# ---------- OpenAI gate ----------
def gpt_gate(payload, api_key, model="gpt-4o-mini"):
    """Send compact market snapshot to GPT; expect JSON decision."""
    try:
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        system = (
            "You are a strict intraday FX setup auditor. "
            "You receive multi-timeframe OHLC arrays (M5/M15/H1/H4) already ordered old→new. "
            "Rules: Candidate must align with base signal from M15 with H1 context. "
            "Reject if obvious red flags: extreme RSI (>78 or <22), ATR spike >3x 20-bar average, "
            "or H4 regime inconsistency if provided. Compute conservative probabilities for hitting TP before SL "
            "at RR=1 and RR=2 within a 4–12 hour horizon. "
            "Return ONLY JSON: {\"approved\":bool,\"p_rr1\":float,\"p_rr2\":float,\"direction\":\"LONG|SHORT\",\"entry\":float,\"sl\":float,\"tp1\":float,\"reason\":string}."
        )
        user = json.dumps(payload, separators=(',',':'))
        resp = requests.post("https://api.openai.com/v1/chat/completions",
                             headers=headers,
                             json={
                                 "model": model,
                                 "temperature": 0.0,
                                 "response_format":{"type":"json_object"},
                                 "messages":[
                                     {"role":"system","content":system},
                                     {"role":"user","content":user}
                                 ]},
                             timeout=45)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return json.loads(content)
    except Exception as e:
        # Fail open (no silent blocking). You can change to fail closed.
        return {"approved": False, "p_rr1": 0.0, "p_rr2": 0.0, "direction": None, "entry": None, "sl": None, "tp1": None, "reason": f\"gate_error:{e}\"}

# ---------- Core scan ----------
def run_scan():
    if not td_key:
        st.error("Enter your Twelve Data API key in the sidebar."); return
    if not openai_key:
        st.error("Enter your OpenAI API key (final gate)."); return

    symbols = [s.strip() for s in symbols_text.split(",") if s.strip()]
    if len(symbols) > 10:
        st.warning("Only the first 10 symbols will be scanned.")
        symbols = symbols[:10]

    intervals = {"m5":"5min","m15":"15min","h1":"1h","h4":"4h"}
    lookback  = {"m5":max(120,bars_to_send), "m15":max(200,bars_to_send), "h1":max(400,bars_to_send), "h4":max(400,bars_to_send)}

    for sym in symbols:
        try:
            df_m5  = fetch_td(sym, intervals["m5"],  lookback["m5"],  td_key)
            df_m15 = fetch_td(sym, intervals["m15"], lookback["m15"], td_key)
            df_h1  = fetch_td(sym, intervals["h1"],  lookback["h1"],  td_key)
            df_h4  = fetch_td(sym, intervals["h4"],  lookback["h4"],  td_key)
            if any(x is None for x in [df_m5, df_m15, df_h1, df_h4]): 
                st.warning(f"{sym}: missing data from Twelve Data"); continue

            # Indicators
            df_m5  = compute_indicators(df_m5)
            df_m15 = compute_indicators(df_m15)
            df_h1  = compute_indicators(df_h1)
            df_h4  = compute_indicators(df_h4)

            if len(df_m15) < 210 or len(df_h1) < 210:
                st.info(f"{sym}: not enough bars yet"); continue

            # Base signal precheck on M15 + H1
            idx = len(df_m15)-2
            row = df_m15.iloc[idx]; h1 = df_h1.iloc[-2]; h4 = df_h4.iloc[-2]
            entry = float(row["close"])
            long_ok  = (entry > row["ema200"]) and (float(h1["close"]) > float(h1["ema200"])) and (row["macd"] > row["macd_signal"]) and (50 <= row["rsi14"] <= 70)
            short_ok = (entry < row["ema200"]) and (float(h1["close"]) < float(h1["ema200"])) and (row["macd"] < row["macd_signal"]) and (30 <= row["rsi14"] <= 50)
            if not (long_ok or short_ok): 
                continue
            direction = "LONG" if long_ok else "SHORT"

            # Optional M5 confirmation
            if use_m5_confirmation:
                m5_last = df_m5.iloc[-2]
                if direction=="LONG":
                    if not (m5_last["close"] > m5_last["ema200"] and m5_last["macd"] > m5_last["macd_signal"]):
                        continue
                else:
                    if not (m5_last["close"] < m5_last["ema200"] and m5_last["macd"] < m5_last["macd_signal"]):
                        continue

            # Optional H4 regime
            if use_h4_regime:
                ema_slope = slope(df_h4["ema200"].fillna(method="ffill").fillna(0).tolist(), window=20)
                if direction=="LONG":
                    if not (float(h4["close"]) > float(h4["ema200"]) and ema_slope >= 0): 
                        continue
                else:
                    if not (float(h4["close"]) < float(h4["ema200"]) and ema_slope <= 0): 
                        continue

            # Build compact payload for GPT
            def pack_df(df, n):
                slim = df.iloc[-n:][["datetime","open","high","low","close"]].copy()
                slim["datetime"] = slim["datetime"].astype(str)
                return slim.to_dict(orient="records")

            payload = {
                "symbol": sym,
                "time": str(pd.Timestamp(row["datetime"]).tz_convert("UTC")),
                "thresholds": {"rr1": float(threshold_rr1), "rr2": float(threshold_rr2)},
                "atr_multiple_sl": float(atr_multiple_sl),
                "max_hold_m15_bars": int(max_hold_bars_m15),
                "direction_hint": direction,  # from precheck
                "m5":  pack_df(df_m5,  bars_to_send),
                "m15": pack_df(df_m15, bars_to_send),
                "h1":  pack_df(df_h1,  bars_to_send),
                "h4":  pack_df(df_h4,  bars_to_send),
                "indicators": {
                    "m15": {"ema200": float(row["ema200"]), "rsi14": float(row["rsi14"]), "macd": float(row["macd"]), "macd_signal": float(row["macd_signal"]), "atr14": float(row["atr14"])},
                    "h1":  {"ema200": float(h1["ema200"]), "close": float(h1["close"])},
                    "h4":  {"ema200": float(h4["ema200"]), "close": float(h4["close"])}
                }
            }

            verdict = gpt_gate(payload, openai_key)
            approved = bool(verdict.get("approved", False))
            p_rr1 = verdict.get("p_rr1", 0.0); p_rr2 = verdict.get("p_rr2", 0.0)
            reason = verdict.get("reason", "n/a")
            v_dir = verdict.get("direction", direction)
            v_entry = verdict.get("entry", entry)
            v_sl = verdict.get("sl", None)
            v_tp1 = verdict.get("tp1", None)

            if not approved or not ((p_rr1 is not None and p_rr1 >= threshold_rr1) or (p_rr2 is not None and p_rr2 >= threshold_rr2)):
                st.info(f"{sym}: GPT rejected or below thresholds. Reason: {reason}")
                continue

            when = pd.Timestamp(row["datetime"]).tz_convert("UTC").strftime("%Y-%m-%d %H:%M UTC")
            msg = (
                f"✅ {sym} {v_dir} | {when}\n"
                f"Entry {float(v_entry):.5f} | SL {float(v_sl) if v_sl else 'n/a'} | TP(1:1) {float(v_tp1) if v_tp1 else 'n/a'}\n"
                f"GPT P1:1={p_rr1:.2% if p_rr1 is not None else 'n/a'} | P1:2={p_rr2:.2% if p_rr2 is not None else 'n/a'}\n"
                f"Reason: {reason}"
            )
            st.session_state["alerts"].append(msg)
            telegram_send(tg_token, tg_chat, msg)

        except Exception as e:
            st.warning(f"{sym}: error {e}")

# ---------- UI ----------
st.title("📈 Forex Scanner — GPT-Gated (Twelve Data)")
st.caption("M5/M15/H1/H4 fetched from Twelve Data. Local precheck + GPT final review. Alerts fire only if GPT probabilities meet your thresholds.")

col1, col2 = st.columns([1,1])
with col1:
    if st.button("▶️ Run Scan Now"):
        with st.spinner("Scanning…"):
            run_scan()
        st.session_state["last_run"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
with col2:
    if st.session_state["last_run"]:
        st.write(f"Last run: {st.session_state['last_run']}")

# Auto-run on first load
if st.session_state["last_run"] is None:
    with st.spinner("Scanning…"):
        run_scan()
    st.session_state["last_run"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

st.subheader("🔔 Alerts")
if st.session_state["alerts"]:
    for a in reversed(st.session_state["alerts"][-50:]):
        st.code(a)
else:
    st.info("No alerts yet. They will appear here when thresholds are met.")
