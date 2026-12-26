from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Crypto Multi-Factor Analyzer",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Crypto Analyzer: Technical, Options, Fundamental & Astro")
st.caption(
    "Data-driven probability model (SIRF educational & analytical purpose ke"
    " liye; financial advice nahi hai)."
)

# ---------------- SIDEBAR ----------------
st.sidebar.header("Settings")
ticker_input = (
    st.sidebar.text_input(
        "Crypto Ticker Dalein (e.g., BTC-USD, ETH-USD, SOL-USD, DOGE-USD)",
        value="BTC-USD",
    )
    .upper()
    .strip()
)
base_symbol = ticker_input.split("-")[0]

period = st.sidebar.selectbox("Chart Period", ["1mo", "3mo", "6mo", "1y"], index=1)
interval = st.sidebar.selectbox("Timeframe", ["1d", "1h", "15m"], index=0)


# ---------------- 1. TECHNICAL ANALYSIS ----------------
@st.cache_data(ttl=300)
def get_price_data(ticker, p, inter):
  df = yf.download(ticker, period=p, interval=inter, progress=False)
  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
  return df


def calculate_technicals(df):
  df = df.copy()
  df["SMA_20"] = df["Close"].rolling(20).mean()
  df["SMA_50"] = df["Close"].rolling(50).mean()

  # RSI (14)
  delta = df["Close"].diff()
  gain = (delta.where(delta > 0, 0)).rolling(14).mean()
  loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
  rs = gain / loss
  df["RSI"] = 100 - (100 / (1 + rs))

  # MACD
  exp1 = df["Close"].ewm(span=12, adjust=False).mean()
  exp2 = df["Close"].ewm(span=26, adjust=False).mean()
  df["MACD"] = exp1 - exp2
  df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
  return df


def get_tech_score(df):
  latest = df.iloc[-1]
  score = 0
  reasons = []

  if latest["Close"] > latest["SMA_20"]:
    score += 1
    reasons.append("Price SMA 20 ke upar hai (Short-term Bullish)")
  else:
    score -= 1
    reasons.append("Price SMA 20 ke neeche hai (Short-term Bearish)")

  if pd.notna(latest["SMA_50"]):
    if latest["SMA_20"] > latest["SMA_50"]:
      score += 1
      reasons.append("SMA 20 > SMA 50 (Golden/Bullish crossover)")
    else:
      score -= 1
      reasons.append("SMA 20 < SMA 50 (Bearish structure)")

  if latest["RSI"] < 30:
    score += 1
    reasons.append(
        f"RSI {latest['RSI']:.1f} (Oversold - Bounce ki probability)"
    )
  elif latest["RSI"] > 70:
    score -= 1
    reasons.append(
        f"RSI {latest['RSI']:.1f} (Overbought - Pullback ki probability)"
    )
  else:
    reasons.append(f"RSI {latest['RSI']:.1f} (Neutral zone)")

  if latest["MACD"] > latest["Signal"]:
    score += 1
    reasons.append("MACD Signal line ke upar hai (Bullish momentum)")
  else:
    score -= 1
    reasons.append("MACD Signal line ke neeche hai (Bearish momentum)")

  return score, reasons


# ---------------- 2. OPTIONS CHAIN (DERIBIT API) ----------------
@st.cache_data(ttl=300)
def get_options_analysis(currency):
  if currency not in ["BTC", "ETH"]:
    return None

  url = f"https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency={currency}&kind=option"
  try:
    res = requests.get(url, timeout=10).json()
    data = res.get("result", [])
    if not data:
      return None

    calls_oi = 0
    puts_oi = 0
    strike_data = {}

    for item in data:
      name = item.get("instrument_name", "")
      oi = item.get("open_interest", 0) or 0
      parts = name.split("-")
      if len(parts) == 4:
        strike = float(parts[2])
        opt_type = parts[3]  # C or P
        if opt_type == "C":
          calls_oi += oi
        elif opt_type == "P":
          puts_oi += oi

        if strike not in strike_data:
          strike_data[strike] = {"Call OI": 0, "Put OI": 0}
        if opt_type == "C":
          strike_data[strike]["Call OI"] += oi
        else:
          strike_data[strike]["Put OI"] += oi

    pcr = puts_oi / calls_oi if calls_oi > 0 else 0
    df_strikes = (
        pd.DataFrame.from_dict(strike_data, orient="index")
        .reset_index()
        .rename(columns={"index": "Strike"})
    )
    df_strikes["Total OI"] = df_strikes["Call OI"] + df_strikes["Put OI"]
    df_strikes = df_strikes.sort_values("Strike")

    # Max Call OI (Major Resistance) & Max Put OI (Major Support)
    max_call_strike = df_strikes.loc[df_strikes["Call OI"].idxmax(), "Strike"]
    max_put_strike = df_strikes.loc[df_strikes["Put OI"].idxmax(), "Strike"]

    return {
        "pcr": pcr,
        "calls_oi": calls_oi,
        "puts_oi": puts_oi,
        "max_call_strike": max_call_strike,
        "max_put_strike": max_put_strike,
        "df_strikes": df_strikes,
    }
  except Exception:
    return None


# ---------------- 3. FUNDAMENTALS (COINGECKO) ----------------
@st.cache_data(ttl=600)
def get_fundamentals(symbol):
  try:
    search_url = f"https://api.coingecko.com/api/v3/search?query={symbol}"
    s_res = requests.get(search_url, timeout=8).json()
    coins = s_res.get("coins", [])
    if not coins:
      return None
    coin_id = coins[0]["id"]
    detail_url = (
        f"https://api.coingecko.com/api/v3/coins/{coin_id}?localization=false&tickers=false&community_data=false&developer_data=false"
    )
    d_res = requests.get(detail_url, timeout=8).json()
    mdata = d_res.get("market_data", {})
    return {
        "name": d_res.get("name"),
        "rank": d_res.get("market_cap_rank"),
        "mcap": mdata.get("market_cap", {}).get("usd", 0),
        "vol24h": mdata.get("total_volume", {}).get("usd", 0),
        "change_24h": mdata.get("price_change_percentage_24h", 0),
        "change_7d": mdata.get("price_change_percentage_7d", 0),
        "ath_drop": mdata.get("ath_change_percentage", {}).get("usd", 0),
    }
  except Exception:
    return None


# ---------------- 4. ASTROLOGY & NUMEROLOGY ----------------
def reduce_number(n):
  while n > 9 and n not in [11, 22, 33]:
    n = sum(int(d) for d in str(n))
  return n


def get_astro_numerology():
  today = datetime.utcnow()
  # Universal Day Number
  raw_sum = today.day + today.month + today.year
  universal_num = reduce_number(raw_sum)

  num_meanings = {
      1: (
          "Nayi shuruaat, breakout potential (Slightly Bullish)",
          1,
      ),
      2: ("Balance aur sideways consolidation (Neutral)", 0),
      3: ("High volatility aur news-driven moves (Neutral/Bullish)", 0.5),
      4: ("Range-bound aur strong support/resistance test (Neutral)", 0),
      5: ("Tez utaar-chadhaav, sudden pump/dump risk (Volatile)", 0),
      6: ("Stable recovery aur accumulation vibes (Bullish)", 0.5),
      7: ("Uncertainty aur fakeouts ka risk (Slightly Bearish)", -0.5),
      8: ("Power, big money/whale activity (Bullish bias)", 1),
      9: ("Cycle completion / profit booking (Slightly Bearish)", -0.5),
      11: ("Master Number - Major trend reversal warning", 0),
      22: ("Master Number - Institutional breakout energy", 1),
      33: ("Master Number - Extreme emotional sentiment", 0),
  }
  num_desc, num_score = num_meanings.get(universal_num, ("Neutral", 0))

  # Moon Phase Approximation
  # Reference New Moon: 2000-01-06 18:14 UTC
  ref_date = datetime(2000, 1, 6, 18, 14)
  days_since = (today - ref_date).total_seconds() / 86400.0
  synodic_month = 29.53058867
  phase = (days_since % synodic_month) / synodic_month

  if phase < 0.06 or phase > 0.94:
    moon_phase = "New Moon (Amavasya) - Accumulation phase"
    moon_score = 0.5
  elif 0.44 < phase < 0.56:
    moon_phase = "Full Moon (Purnima) - Peak volatility / Local top risk"
    moon_score = -0.5
  elif phase < 0.5:
    moon_phase = "Waxing Moon (Shukla Paksha) - Rising momentum"
    moon_score = 0.5
  else:
    moon_phase = "Waning Moon (Krishna Paksha) - Cooling / Consolidation"
    moon_score = -0.5

  return universal_num, num_desc, num_score, moon_phase, moon_score


# ---------------- MAIN EXECUTION ----------------
df = get_price_data(ticker_input, period, interval)

if df.empty:
  st.error(
      f"'{ticker_input}' ka data nahi mila. Sahi ticker dalein jaise BTC-USD,"
      " ETH-USD, SOL-USD."
  )
else:
  df = calculate_technicals(df)
  latest_price = df["Close"].iloc[-1]
  prev_price = df["Close"].iloc[-2] if len(df) > 1 else latest_price
  pct_change = ((latest_price - prev_price) / prev_price) * 100

  tech_score, tech_reasons = get_tech_score(df)
  opt_data = get_options_analysis(base_symbol)
  fund_data = get_fundamentals(base_symbol)
  u_num, num_desc, num_score, moon_phase, moon_score = get_astro_numerology()

  # Options Score
  opt_score = 0
  if opt_data:
    pcr = opt_data["pcr"]
    if pcr > 1.2:
      opt_score = 1  # Contrarian / strong put support
    elif pcr < 0.7:
      opt_score = -1  # Too many calls / resistance heavy

  # Combined Probability Score (-6 to +6 approx)
  total_score = tech_score + opt_score + num_score + moon_score
  bull_prob = int(np.clip(50 + (total_score * 8), 10, 90))
  bear_prob = 100 - bull_prob

  # Top KPI Metrics
  c1, c2, c3, c4 = st.columns(4)
  c1.metric(f"{ticker_input} Price", f"${latest_price:,.2f}", f"{pct_change:.2f}%")
  c2.metric("Bullish Probability", f"{bull_prob}%")
  c3.metric("Bearish Probability", f"{bear_prob}%")
  trend_label = (
      "BULLISH 📈"
      if bull_prob >= 60
      else ("BEARISH 📉" if bear_prob >= 60 else "SIDEWAYS / NEUTRAL ⚖️")
  )
  c4.metric("Overall Trend", trend_label)

  # Tabs for Detailed Analysis
  tab1, tab2, tab3, tab4 = st.tabs([
      "📈 Technical Chart",
      "⚖️ Options Chain",
      "🏢 Fundamentals",
      "🌙 Astro & Numerology",
  ])

  with tab1:
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["SMA_20"],
            line=dict(color="orange", width=1.5),
            name="SMA 20",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["SMA_50"],
            line=dict(color="cyan", width=1.5),
            name="SMA 50",
        )
    )
    fig.update_layout(
        height=450, xaxis_rangeslider_visible=False, template="plotly_dark"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Technical Signals")
    for r in tech_reasons:
      st.write(f"• {r}")

  with tab2:
    if opt_data:
      oc1, oc2, oc3 = st.columns(3)
      oc1.metric("Put-Call Ratio (PCR)", f"{opt_data['pcr']:.2f}")
      oc2.metric("Major Resistance (Max Call OI)", f"${opt_data['max_call_strike']:,.0f}")
      oc3.metric("Major Support (Max Put OI)", f"${opt_data['max_put_strike']:,.0f}")

      st.write(
          "**Interpretation:** PCR > 1.0 ka matlab hai puts zyada khule hain"
          " (support/hedging), aur PCR < 0.7 ka matlab hai calls zyada hain"
          " (resistance/over-optimism)."
      )

      # Filter near current price for clean chart
      df_s = opt_data["df_strikes"]
      df_near = df_s[
          (df_s["Strike"] >= latest_price * 0.7)
          & (df_s["Strike"] <= latest_price * 1.3)
      ]
      fig_oi = go.Figure()
      fig_oi.add_trace(
          go.Bar(
              x=df_near["Strike"],
              y=df_near["Call OI"],
              name="Call OI (Resistance)",
              marker_color="red",
          )
      )
      fig_oi.add_trace(
          go.Bar(
              x=df_near["Strike"],
              y=df_near["Put OI"],
              name="Put OI (Support)",
              marker_color="green",
          )
      )
      fig_oi.update_layout(
          barmode="group",
          height=400,
          template="plotly_dark",
          title=f"{base_symbol} Open Interest by Strike Price (Deribit)",
      )
      st.plotly_chart(fig_oi, use_container_width=True)
    else:
      st.info(
          f"'{base_symbol}' ke liye Deribit par direct public options chain"
          " available nahi hai. Live Options Chain filhaal **BTC** aur **ETH**"
          " ke liye supported hai."
      )

  with tab3:
    if fund_data:
      fc1, fc2, fc3 = st.columns(3)
      fc1.metric("Coin Name", f"{fund_data['name']} (#{fund_data['rank']})")
      fc2.metric("Market Cap (USD)", f"${fund_data['mcap']:,.0f}")
      fc3.metric("24h Volume (USD)", f"${fund_data['vol24h']:,.0f}")

      st.write(f"• **24h Change:** {fund_data['change_24h']:.2f}%")
      st.write(f"• **7d Change:** {fund_data['change_7d']:.2f}%")
      st.write(f"• **All-Time High se Drop:** {fund_data['ath_drop']:.2f}%")
    else:
      st.warning("CoinGecko se fundamental data fetch nahi ho paya.")

  with tab4:
    st.subheader("Aaj ka Numerology & Moon Phase")
    st.write(f"**Universal Day Number:** `{u_num}`")
    st.write(f"**Numerology Insight:** {num_desc}")
    st.write(f"**Moon Phase:** {moon_phase}")
    st.caption(
        "Astrology aur numerology sirf alternate sentiment filter ke roop mein"
        " shamil kiye gaye hain."
    )
