from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# Konfigurasi Halaman
st.set_page_config(
    page_title="BBMA Fuji V7 - BEI True Re-Entry Sniper",
    page_icon="🎯",
    layout="wide",
)

st.title("🎯 BBMA Fuji V7 - BEI True Re-Entry Screener")
st.markdown(
    f"📅 **Waktu Akses:** {datetime.now().strftime('%A, %d %B %Y - %H:%M')} WIB | "
    "Logika diselaraskan dengan **FUJI BBMA OmaAlly FIXED V7** (Extreme, MHV, CSM, CSMkuat, CSAK, REENTRY & TPW)."
)


# -----------------------------------------------------------------
# 1. LOAD OTOMATIS SELURUH SAHAM DARI EXCEL
# -----------------------------------------------------------------
@st.cache_data
def load_all_tickers_from_excel():
  try:
    excel_file = "Daftar Saham  - 20261111.xlsx"
    df_excel = pd.read_excel(excel_file)
    tickers = df_excel["Kode"].dropna().astype(str).str.strip().tolist()
    return sorted(list(set(tickers)))
  except Exception as e:
    st.warning(
        f"File Excel tidak ditemukan ({e}). Menggunakan cadangan emiten utama."
    )
    return ["BBCA", "BBRI", "BMRI", "BBNI", "ASII", "TLKM", "GOTO", "ADRO"]


all_stocks = load_all_tickers_from_excel()

# -----------------------------------------------------------------
# 2. SIDEBAR PENGATURAN MODE & TIMEFRAME
# -----------------------------------------------------------------
st.sidebar.header("⚙️ Konfigurasi Sistem Pro")
mode = st.sidebar.radio(
    "Pilih Mode Operasi",
    [
        "🚀 Auto Screener (True Re-Entry Only)",
        "🔍 Cek Manual Emiten (Deep Analysis)",
    ],
)

tf_package = st.sidebar.selectbox(
    "Pilih Paket Hierarki Timeframe BBMA",
    ["D1 - H4 - H1", "H4 - H1 - M15", "H1 - M15 - M5", "M15 - M5 - M1"],
    index=0,
)

if tf_package == "D1 - H4 - H1":
  tf_high, tf_mid, tf_exec = "1d", "4h", "1h"
elif tf_package == "H4 - H1 - M15":
  tf_high, tf_mid, tf_exec = "4h", "1h", "15m"
elif tf_package == "H1 - M15 - M5":
  tf_high, tf_mid, tf_exec = "1h", "15m", "5m"
else:
  tf_high, tf_mid, tf_exec = "15m", "5m", "1m"

lookback_bars = st.sidebar.slider(
    "Batas Mundur Cek CSAK/CSM (Candle)",
    min_value=5,
    max_value=20,
    value=12,
    help=(
        "Mengecek apakah dalam N candle terakhir sudah terjadi CSAK atau"
        " CSM/CSMkuat."
    ),
)

require_prior_trigger = st.sidebar.checkbox(
    "Wajib Ada Riwayat CSAK/CSM Sebelum Re-Entry",
    value=True,
    help=(
        "Jika aktif, Re-Entry mensyaratkan adanya CSAK/CSM/CSMkuat dalam N"
        " candle terakhir. Jika nonaktif, mengikuti murni reject_malo Pine"
        " Script."
    ),
)

include_tf2_reentry = st.sidebar.checkbox(
    "Izinkan Re-Entry Valid di TF Menengah (TF2)",
    value=False,
    help=(
        "Matikan bila hanya ingin menjaring saham yang sedang Re-Entry aktif di"
        " TF Eksekusi (TF3)."
    ),
)


# -----------------------------------------------------------------
# 3. FUNGSI TEKNIKAL & ANALISIS BBMA FUJI V7 (PINE SCRIPT ALIGNED)
# -----------------------------------------------------------------
def calculate_wma(series, length):
  weights = np.arange(1, length + 1)
  return series.rolling(length).apply(
      lambda x: np.dot(x, weights) / weights.sum(), raw=True
  )


@st.cache_data(ttl=0)
def load_stock_data(ticker_symbol, interval, lookback):
  if interval == "1m":
    period = "7d"
  elif interval == "5m":
    period = "5d"
  elif interval == "15m":
    period = "1mo"
  elif interval in ["1h", "4h"]:
    period = "3mo"
  else:
    period = "1y"

  try:
    df = yf.download(
        ticker_symbol, period=period, interval=interval, progress=False
    )
    if not df.empty:
      if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
      df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
      if not df.empty:
        return calculate_bbma_fuji(df, lookback=lookback)
  except Exception:
    pass
  return pd.DataFrame()


def calculate_bbma_fuji(df, lookback=12):
  if df.empty or len(df) < 50:
    return df
  df = df.copy()

  # Bollinger Bands (Length 20, Mult 2.0)
  bb_length = 20
  bb_dev = 2.0
  df["midBB"] = df["Close"].rolling(window=bb_length).mean()
  stdev = df["Close"].rolling(window=bb_length).std()
  df["topBB"] = df["midBB"] + (bb_dev * stdev)
  df["lowBB"] = df["midBB"] - (bb_dev * stdev)

  # WMA & EMA sesuai Fuji BBMA OmaAlly FIXED V7
  df["mahi5"] = calculate_wma(df["High"], 5)
  df["mahi10"] = calculate_wma(df["High"], 10)
  df["malo5"] = calculate_wma(df["Low"], 5)
  df["malo10"] = calculate_wma(df["Low"], 10)
  df["ema50"] = df["Close"].ewm(span=50, adjust=False).mean()

  df["mahi5_p"] = calculate_wma(df["High"].shift(1), 5)
  df["malo5_p"] = calculate_wma(df["Low"].shift(1), 5)

  # 1. EXTREME
  df["ext_sell"] = (df["Close"] < df["topBB"]) & (
      (df["mahi5_p"] > df["topBB"]) | (df["mahi5"] > df["topBB"])
  )
  df["ext_buy"] = (df["Close"] > df["lowBB"]) & (
      (df["malo5_p"] < df["lowBB"]) | (df["malo5"] < df["lowBB"])
  )

  # 2. CSM & CSMkuat
  df["mmt_sell"] = (df["Close"] < df["lowBB"]) & (df["Open"] > df["lowBB"])
  df["mmt_buy"] = (df["Close"] > df["topBB"]) & (df["Open"] < df["topBB"])
  df["ali_sell"] = (df["Open"] < df["lowBB"]) & (df["Close"] < df["lowBB"])
  df["ali_buy"] = (df["Open"] > df["topBB"]) & (df["Close"] > df["topBB"])

  df["csm_sell_any"] = df["mmt_sell"] | df["ali_sell"]
  df["csm_buy_any"] = df["mmt_buy"] | df["ali_buy"]

  # 3. MHV
  extreme_prev_sell = df["mahi5"].shift(1) > df["topBB"].shift(1)
  extreme_prev_buy = df["malo5"].shift(1) < df["lowBB"].shift(1)
  is_csm_sell = df["Close"] < df["lowBB"]
  is_csm_buy = df["Close"] > df["topBB"]

  df["mhv_sell"] = (
      extreme_prev_sell
      & (~is_csm_sell)
      & (df["High"] < df["topBB"])
      & (df["Close"] > df["midBB"])
  )
  df["mhv_buy"] = (
      extreme_prev_buy
      & (~is_csm_buy)
      & (df["Low"] > df["lowBB"])
      & (df["Close"] < df["midBB"])
  )

  # 4. CSAK
  df["csak_sell"] = (
      (df["Close"] < df["midBB"])
      & (df["Close"] < df["mahi5"])
      & (df["Close"] < df["mahi10"])
      & (df["Close"] < df["malo5"])
      & (df["Close"] < df["malo10"])
  )
  df["csak_buy"] = (
      (df["Close"] > df["midBB"])
      & (df["Close"] > df["mahi5"])
      & (df["Close"] > df["mahi10"])
      & (df["Close"] > df["malo5"])
      & (df["Close"] > df["malo10"])
  )

  # 5. Riwayat Pemicu (Lookback N candle sebelumnya)
  df["prior_csm"] = (
      df["csm_buy_any"].rolling(lookback).max().shift(1).fillna(0).astype(bool)
  )
  df["prior_csak"] = (
      df["csak_buy"].rolling(lookback).max().shift(1).fillna(0).astype(bool)
  )
  df["has_prior_trigger"] = df["prior_csm"] | df["prior_csak"]

  # 6. REENTRY Buy
  base_reject_malo = (
      (df["Low"] < df["malo5"])
      & (df["Close"] > df["malo5"])
      & (df["Close"] > df["malo10"])
      & (df["Close"] > df["midBB"])
      & (df["malo5"] > df["midBB"])
  )
  df["reject_malo"] = (
      base_reject_malo & df["has_prior_trigger"]
      if require_prior_trigger
      else base_reject_malo
  )

  # 7. TPW (Take Profit Wajib sesuai alur state Pine Script)
  cross_mid_down = (df["Close"].shift(1) >= df["midBB"].shift(1)) & (
      df["Close"] < df["midBB"]
  )
  cross_mid_up = (df["Close"].shift(1) <= df["midBB"].shift(1)) & (
      df["Close"] > df["midBB"]
  )

  tpw_buy_arr = np.zeros(len(df), dtype=bool)
  tpw_sell_arr = np.zeros(len(df), dtype=bool)
  buy_active = False
  sell_active = False

  for idx in range(len(df)):
    ext_b = bool(df["ext_buy"].iloc[idx])
    mhv_b = bool(df["mhv_buy"].iloc[idx])
    mmt_b = bool(df["mmt_buy"].iloc[idx])
    ali_b = bool(df["ali_buy"].iloc[idx])
    c_up = (
        bool(cross_mid_up.iloc[idx])
        if pd.notna(cross_mid_up.iloc[idx])
        else False
    )

    ext_s = bool(df["ext_sell"].iloc[idx])
    mhv_s = bool(df["mhv_sell"].iloc[idx])
    mmt_s = bool(df["mmt_sell"].iloc[idx])
    ali_s = bool(df["ali_sell"].iloc[idx])
    c_dn = (
        bool(cross_mid_down.iloc[idx])
        if pd.notna(cross_mid_down.iloc[idx])
        else False
    )

    prev_buy_active = buy_active
    prev_sell_active = sell_active

    if ext_b or mhv_b:
      buy_active = True
    if ext_s or mhv_s:
      sell_active = True

    is_tpw_b = prev_buy_active and c_up
    is_tpw_s = prev_sell_active and c_dn

    tpw_buy_arr[idx] = is_tpw_b
    tpw_sell_arr[idx] = is_tpw_s

    if mmt_b or ali_b or ext_b or is_tpw_b:
      buy_active = False
    if mmt_s or ali_s or ext_s or is_tpw_s:
      sell_active = False

  df["tpw_buy"] = tpw_buy_arr
  df["tpw_sell"] = tpw_sell_arr

  return df


def resample_to_h4(df_h1, lookback=12):
  if df_h1.empty:
    return pd.DataFrame()
  df_h4 = df_h1.resample("4h").agg({
      "Open": "first",
      "High": "max",
      "Low": "min",
      "Close": "last",
      "Volume": "sum",
  })
  return calculate_bbma_fuji(df_h4.dropna(), lookback=lookback)


def get_tf_dataframe(code, tf_code, lookback):
  if tf_code == "4h":
    df_h1_temp = load_stock_data(f"{code}.JK", "1h", lookback)
    return resample_to_h4(df_h1_temp, lookback=lookback)
  return load_stock_data(f"{code}.JK", tf_code, lookback)


def analyze_tf_fuji(df):
  if df.empty or len(df) < 50:
    return {
        "price": 0.0,
        "status": "DATA KURANG",
        "bias": "NEUTRAL",
        "trigger_source": "-",
        "top_bb": 0.0,
        "bot_bb": 0.0,
        "mid_bb": 0.0,
        "malo5": 0.0,
        "malo10": 0.0,
        "ema50": 0.0,
        "detail": "Data tidak mencukupi (butuh minimal 50 candle).",
        "ext_any": False,
        "mhv_any": False,
        "csak_any": False,
        "csm_any": False,
        "csm_kuat_any": False,
        "reentry_any": False,
        "tpw_any": False,
    }

  latest = df.iloc[-1]
  c_price = float(latest["Close"])
  top_bb = float(latest["topBB"])
  bot_bb = float(latest["lowBB"])
  mid_bb = float(latest["midBB"])
  malo5 = float(latest["malo5"])
  malo10 = float(latest["malo10"])
  ema50 = float(latest["ema50"])

  is_ext_buy = bool(latest["ext_buy"])
  is_ext_sell = bool(latest["ext_sell"])
  is_mhv_buy = bool(latest["mhv_buy"])
  is_mhv_sell = bool(latest["mhv_sell"])
  is_csak_buy = bool(latest["csak_buy"])
  is_csak_sell = bool(latest["csak_sell"])
  is_mmt_buy = bool(latest["mmt_buy"])
  is_mmt_sell = bool(latest["mmt_sell"])
  is_ali_buy = bool(latest["ali_buy"])
  is_ali_sell = bool(latest["ali_sell"])
  is_re_buy = bool(latest["reject_malo"])
  is_tpw_buy = bool(latest["tpw_buy"])
  is_tpw_sell = bool(latest["tpw_sell"])

  prior_csm = bool(latest["prior_csm"])
  prior_csak = bool(latest["prior_csak"])

  if prior_csm and prior_csak:
    trigger_src = "Pasca CSM/CSMkuat & CSAK"
  elif prior_csm:
    trigger_src = "Pasca CSM/CSMkuat"
  elif prior_csak:
    trigger_src = "Pasca CSAK (Arah Kukuh)"
  else:
    trigger_src = "Tanpa Filter Riwayat"

  if is_re_buy:
    status = f"🔥 RE-ENTRY VALID ({trigger_src})"
    bias = "BUY"
    detail = (
        "Low menyentuh/menembus MA 5 Low dan Close bertahan di atas MA 5/10"
        f" Low & Mid BB ({trigger_src})."
    )
  elif is_ali_buy:
    status = "🚀 CSMkuat BUY (Candle Arah Kuat)"
    bias = "BUY"
    detail = "Open & Close berada di atas Top BB. Tunggu pullback ke MA 5/10 Low."
  elif is_mmt_buy:
    status = "🚀 CSM BUY (Momentum)"
    bias = "BUY"
    detail = "Open di bawah Top BB dan Close tembus Top BB."
  elif is_csak_buy:
    status = "📈 CSAK BUY (Pecah Arah)"
    bias = "BUY"
    detail = "Close di atas Mid BB serta MA 5/10 High & Low."
  elif is_tpw_buy:
    status = "🟣 TPW BUY (Target Profit Wajib)"
    bias = "BUY"
    detail = "Harga kembali menembus/menyentuh Mid BB pasca Extreme/MHV."
  elif is_mhv_buy or is_ext_buy:
    status = "⚡ EXTREME / MHV BUY"
    bias = "BUY"
    detail = "Terdeteksi Extreme/MHV di area Low BB; pantau arah CSAK/CSM."
  elif c_price > mid_bb:
    status = "⏳ BULLISH (Belum Re-Entry Valid)"
    bias = "BUY"
    detail = (
        "Harga di atas Mid BB, namun belum memenuhi syarat Re-Entry penuh."
    )
  else:
    status = "⚠️ BEARISH / DI BAWAH MID BB"
    bias = "SELL"
    detail = "Harga masih berada di bawah Mid BB."

  return {
      "price": c_price,
      "status": status,
      "bias": bias,
      "trigger_source": trigger_src,
      "top_bb": top_bb,
      "bot_bb": bot_bb,
      "mid_bb": mid_bb,
      "malo5": malo5,
      "malo10": malo10,
      "ema50": ema50,
      "detail": detail,
      "ext_any": is_ext_buy or is_ext_sell,
      "mhv_any": is_mhv_buy or is_mhv_sell,
      "csak_any": is_csak_buy or is_csak_sell,
      "csm_any": is_mmt_buy or is_mmt_sell,
      "csm_kuat_any": is_ali_buy or is_ali_sell,
      "reentry_any": is_re_buy,
      "tpw_any": is_tpw_buy or is_tpw_sell,
  }


def evaluate_pure_bbma_screener(code, tf_high_code, tf_mid_code, tf_exec_code):
  try:
    d_exec = get_tf_dataframe(code, tf_exec_code, lookback_bars)
    if d_exec.empty or len(d_exec) < 50:
      return None

    latest = d_exec.iloc[-1]
    val_trx = latest["Close"] * latest["Volume"]

    d_high = get_tf_dataframe(code, tf_high_code, lookback_bars)
    d_mid = get_tf_dataframe(code, tf_mid_code, lookback_bars)
    if d_high.empty or d_mid.empty:
      return None

    res_tf1 = analyze_tf_fuji(d_high)
    res_tf2 = analyze_tf_fuji(d_mid)
    res_tf3 = analyze_tf_fuji(d_exec)

    exec_reentry = "RE-ENTRY VALID" in res_tf3["status"]
    mid_reentry = include_tf2_reentry and ("RE-ENTRY VALID" in res_tf2["status"])

    is_true_reentry = (
        res_tf1["bias"] == "BUY"
        and res_tf2["bias"] == "BUY"
        and (exec_reentry or mid_reentry)
    )

    if not is_true_reentry:
      return None

    active_trigger = (
        res_tf3["trigger_source"] if exec_reentry else res_tf2["trigger_source"]
    )
    ref_tf = res_tf3 if exec_reentry else res_tf2

    entry_low = min(ref_tf["malo5"], ref_tf["malo10"])
    entry_high = max(ref_tf["malo5"], ref_tf["malo10"])

    return {
        "Emiten": code,
        "Harga Terkini": res_tf3["price"],
        "Nilai Transaksi": f"Rp {val_trx:,.0f}",
        "Zona Entry (MA 5/10 Low)": (
            f"Rp {entry_low:,.0f} - Rp {entry_high:,.0f}"
        ),
        "Dasar Re-Entry": active_trigger,
        "Status Setup": (
            "🎯 RE-ENTRY VALID (TF EXEC)"
            if exec_reentry
            else "🎯 RE-ENTRY VALID (TF MID)"
        ),
        "DF_Exec": d_exec,
        "TF1": res_tf1,
        "TF2": res_tf2,
        "TF3": res_tf3,
    }
  except Exception:
    return None


def build_mtf_summary_table(code, lookback):
  tf_map = [
      ("M1", "1m"),
      ("M5", "5m"),
      ("M15", "15m"),
      ("H1", "1h"),
      ("H4", "4h"),
      ("D1", "1d"),
  ]
  analyses = {}
  for label, code_tf in tf_map:
    df_tf = get_tf_dataframe(code, code_tf, lookback)
    analyses[label] = analyze_tf_fuji(df_tf)

  rows = [
      {
          "Sinyal / Indikator": "EXTREME",
          **{lbl: ("EXT" if analyses[lbl]["ext_any"] else "-") for lbl, _ in tf_map},
      },
      {
          "Sinyal / Indikator": "MHV",
          **{lbl: ("MHV" if analyses[lbl]["mhv_any"] else "-") for lbl, _ in tf_map},
      },
      {
          "Sinyal / Indikator": "CSAK",
          **{lbl: ("CSAK" if analyses[lbl]["csak_any"] else "-") for lbl, _ in tf_map},
      },
      {
          "Sinyal / Indikator": "CSM",
          **{lbl: ("CSM" if analyses[lbl]["csm_any"] else "-") for lbl, _ in tf_map},
      },
      {
          "Sinyal / Indikator": "CSMkuat",
          **{
              lbl: ("CSMkuat" if analyses[lbl]["csm_kuat_any"] else "-")
              for lbl, _ in tf_map
          },
      },
      {
          "Sinyal / Indikator": "REENTRY BUY",
          **{
              lbl: ("REENTRY" if analyses[lbl]["reentry_any"] else "-")
              for lbl, _ in tf_map
          },
      },
      {
          "Sinyal / Indikator": "TPW",
          **{lbl: ("TPW" if analyses[lbl]["tpw_any"] else "-") for lbl, _ in tf_map},
      },
      {
          "Sinyal / Indikator": "BIASA / BIAS",
          **{lbl: analyses[lbl]["bias"] for lbl, _ in tf_map},
      },
  ]
  return pd.DataFrame(rows)


# -----------------------------------------------------------------
# 4. TAMPILAN DASHBOARD UTAMA (STREAMLIT UI)
# -----------------------------------------------------------------
def build_bbma_chart(df_chart, title_text, height=500):
  fig = go.Figure()
  fig.add_trace(
      go.Candlestick(
          x=df_chart.index,
          open=df_chart["Open"],
          high=df_chart["High"],
          low=df_chart["Low"],
          close=df_chart["Close"],
          name="Harga",
      )
  )
  fig.add_trace(
      go.Scatter(
          x=df_chart.index,
          y=df_chart["topBB"],
          name="Top BB",
          line=dict(color="gray", width=1, dash="dot"),
      )
  )
  fig.add_trace(
      go.Scatter(
          x=df_chart.index,
          y=df_chart["midBB"],
          name="Mid BB",
          line=dict(color="orange", width=1.5),
      )
  )
  fig.add_trace(
      go.Scatter(
          x=df_chart.index,
          y=df_chart["lowBB"],
          name="Low BB",
          line=dict(color="gray", width=1, dash="dot"),
      )
  )
  fig.add_trace(
      go.Scatter(
          x=df_chart.index,
          y=df_chart["malo5"],
          name="MA 5 Low",
          line=dict(color="blue", width=1.2),
      )
  )
  fig.add_trace(
      go.Scatter(
          x=df_chart.index,
          y=df_chart["malo10"],
          name="MA 10 Low",
          line=dict(color="cyan", width=1.2),
      )
  )
  fig.update_layout(
      title=title_text,
      yaxis_title="Harga (IDR)",
      template="plotly_dark",
      height=height,
      xaxis_rangeslider_visible=False,
  )
  return fig


if mode == "🚀 Auto Screener (True Re-Entry Only)":
  st.subheader("🚀 Auto Screener - Emiten Valid Re-Entry")
  st.markdown(
      "Menyaring emiten BEI yang searah pada MTF dan sedang berada di area"
      " **Re-Entry (MA 5/10 Low di atas Mid BB)** sesuai pengaturan."
  )

  scan_limit = st.sidebar.slider(
      "Jumlah Maksimal Saham yang Dipindai", 10, len(all_stocks), 80
  )
  run_scan = st.sidebar.button("⚡ MULAI SCANNING TRUE RE-ENTRY")

  if run_scan:
    stocks_to_scan = all_stocks[:scan_limit]
    prog_bar = st.progress(0)
    txt_status = st.empty()

    results = []
    total = len(stocks_to_scan)

    for i, code in enumerate(stocks_to_scan):
      txt_status.text(
          f"Memindai & Menganalisis [{i+1}/{total}]: {code}.JK ..."
      )
      res = evaluate_pure_bbma_screener(code, tf_high, tf_mid, tf_exec)
      if res:
        results.append(res)
      prog_bar.progress((i + 1) / total)

    txt_status.empty()
    prog_bar.empty()

    if results:
      df_res = pd.DataFrame(results)

      st.markdown("---")
      st.subheader("🔥 DAFTAR SAHAM LAYAK RE-ENTRY (VALIDATED)")
      st.success(
          f"Ditemukan **{len(df_res)} emiten** yang memenuhi kriteria"
          " Re-Entry!"
      )

      st.dataframe(
          df_res[
              [
                  "Emiten",
                  "Harga Terkini",
                  "Nilai Transaksi",
                  "Zona Entry (MA 5/10 Low)",
                  "Dasar Re-Entry",
                  "Status Setup",
              ]
          ].style.format({"Harga Terkini": "Rp {:,.0f}"}),
          use_container_width=True,
      )

      selected_valid = st.selectbox(
          "Pilih emiten di atas untuk melihat detail chart & riwayat pemicunya:",
          df_res["Emiten"].tolist(),
      )
      matched_row = df_res[df_res["Emiten"] == selected_valid].iloc[0]
      d_target = matched_row["DF_Exec"]

      with st.expander(
          f"📌 Rincian Struktur Multi-Timeframe: {selected_valid}",
          expanded=True,
      ):
        rc1, rc2, rc3 = st.columns(3)
        with rc1:
          st.markdown(f"**TF Utama ({tf_high.upper()})**")
          st.info(
              f"**Status:** {matched_row['TF1']['status']}\n\n•"
              f" {matched_row['TF1']['detail']}"
          )
        with rc2:
          st.markdown(f"**TF Menengah ({tf_mid.upper()})**")
          st.info(
              f"**Status:** {matched_row['TF2']['status']}\n\n•"
              f" {matched_row['TF2']['detail']}"
          )
        with rc3:
          st.markdown(f"**TF Eksekusi ({tf_exec.upper()})**")
          st.info(
              f"**Status:** {matched_row['TF3']['status']}\n\n•"
              f" {matched_row['TF3']['detail']}"
          )

      st.plotly_chart(
          build_bbma_chart(
              d_target,
              f"Chart Re-Entry Valid - {selected_valid}.JK ({tf_exec.upper()})",
              height=500,
          ),
          use_container_width=True,
      )
    else:
      st.warning(
          "⚠️ Tidak ditemukan emiten yang valid Re-Entry pada batch pemindaian"
          " ini."
      )
  else:
    st.info(
        "👈 Atur parameter di sidebar, lalu klik **⚡ MULAI SCANNING TRUE"
        " RE-ENTRY** untuk memindai emiten."
    )

else:
  st.subheader("🔍 Cek Manual Emiten - Verifikasi Hukum Re-Entry BBMA")
  selected_stock = st.sidebar.selectbox(
      f"Pilih Emiten (Total {len(all_stocks)} Saham)", all_stocks, index=0
  )

  with st.spinner(f"Memverifikasi struktur BBMA {selected_stock}.JK ..."):
    d_high_m = get_tf_dataframe(selected_stock, tf_high, lookback_bars)
    d_mid_m = get_tf_dataframe(selected_stock, tf_mid, lookback_bars)
    d_exec_m = get_tf_dataframe(selected_stock, tf_exec, lookback_bars)

    res_tf1_m = analyze_tf_fuji(d_high_m)
    res_tf2_m = analyze_tf_fuji(d_mid_m)
    res_tf3_m = analyze_tf_fuji(d_exec_m)

    res_manual = evaluate_pure_bbma_screener(
        selected_stock, tf_high, tf_mid, tf_exec
    )
    df_mtf_summary = build_mtf_summary_table(selected_stock, lookback_bars)

  if d_exec_m.empty:
    st.warning(
        f"⚠️ Gagal memuat data untuk **{selected_stock}.JK**. Periksa likuiditas"
        " saham tersebut atau ketersediaan data intraday."
    )
  else:
    latest_price = d_exec_m["Close"].iloc[-1]
    prev_price = (
        d_exec_m["Close"].iloc[-2] if len(d_exec_m) > 1 else latest_price
    )
    chg = latest_price - prev_price
    pct = (chg / prev_price) * 100 if prev_price > 0 else 0

    entry_low_m = min(res_tf3_m["malo5"], res_tf3_m["malo10"])
    entry_high_m = max(res_tf3_m["malo5"], res_tf3_m["malo10"])

    c1, c2, c3, c4 = st.columns([1, 1, 1.2, 1.5])
    c1.metric(
        f"Harga {selected_stock}",
        f"Rp {latest_price:,.0f}",
        f"{chg:+,.0f} ({pct:+.2f}%)",
    )
    c2.metric(
        "Nilai Transaksi",
        f"Rp {latest_price * d_exec_m['Volume'].iloc[-1]:,.0f}",
    )
    c3.metric(
        "Zona MA 5/10 Low",
        f"Rp {entry_low_m:,.0f} - {entry_high_m:,.0f}",
    )

    status_text = (
        res_manual["Status Setup"]
        if res_manual
        else "Belum Valid (Cek Detail MTF)"
    )
    c4.markdown(
        f"""
        <div style="background-color: #262730; padding: 10px 14px; border-radius: 4px; border: 1px solid #41424C;">
            <p style="color: #9E9E9E; font-size: 12px; margin-bottom: 2px;">Keputusan Sistem</p>
            <p style="color: #FFFFFF; font-size: 15px; font-weight: 600; margin: 0; word-break: break-word;">{status_text}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("### 📊 Ringkasan Sinyal Multi-Timeframe (M1 - D1)")
    st.dataframe(df_mtf_summary, use_container_width=True, hide_index=True)

    st.markdown("### 📌 Rincian Alasan & Riwayat Pemicu Multi-Timeframe")
    rc1, rc2, rc3 = st.columns(3)
    with rc1:
      st.markdown(f"**TF Utama ({tf_high.upper()})**")
      st.info(
          f"**Status:** {res_tf1_m['status']}\n\n• {res_tf1_m['detail']}"
      )
    with rc2:
      st.markdown(f"**TF Menengah ({tf_mid.upper()})**")
      st.info(
          f"**Status:** {res_tf2_m['status']}\n\n• {res_tf2_m['detail']}"
      )
    with rc3:
      st.markdown(f"**TF Eksekusi ({tf_exec.upper()})**")
      st.info(
          f"**Status:** {res_tf3_m['status']}\n\n• {res_tf3_m['detail']}"
      )

    st.plotly_chart(
        build_bbma_chart(
            d_exec_m,
            f"Grafik Analisis BBMA - {selected_stock}.JK ({tf_exec.upper()})",
            height=550,
        ),
        use_container_width=True,
    )
