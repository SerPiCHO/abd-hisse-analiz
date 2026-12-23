import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from google import genai

# Sayfa ayarları (masaüstü ve telefon ekranına uyumlu)
st.set_page_config(
    page_title="ABD Hisse Analiz Paneli",
    page_icon="📈",
    layout="wide",
)


# Teknik indikatör fonksiyonları (ekstra ağır kütüphane gerektirmez)
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # yfinance bazen çoklu sütun (MultiIndex) döndürebilir; düzleştiriyoruz
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    close = df["Close"].astype(float)
    volume = df["Volume"].astype(float)

    # EMA 20 ve EMA 50 (Trend yönü)
    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()

    # RSI 14 (Aşırı alım / satım)
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    # MACD (19, 39, 9) (Momentum)
    ema19 = close.ewm(span=19, adjust=False).mean()
    ema39 = close.ewm(span=39, adjust=False).mean()
    df["MACD"] = ema19 - ema39
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # 20 günlük ortalama hacim
    df["Vol_Avg20"] = volume.rolling(window=20).mean()

    return df


def analyze_stock(df: pd.DataFrame) -> dict:
    """Son verilere göre 0-100 arası skor, sinyal ve gerekçeler üretir."""
    last = df.iloc[-1]
    prev = df.iloc[-2]

    score = 50
    reasons = []

    price = float(last["Close"])
    prev_price = float(prev["Close"])
    change_pct = ((price - prev_price) / prev_price) * 100 if prev_price else 0.0

    # 1. Trend Kontrolü (EMA20 vs EMA50)
    ema20 = float(last["EMA20"])
    ema50 = float(last["EMA50"])
    if price > ema20 > ema50:
        score += 18
        reasons.append("Güçlü yükseliş trendi: Fiyat, EMA20 ve EMA50'nin üzerinde.")
    elif ema20 > ema50:
        score += 8
        reasons.append("Kısa vadeli trend pozitif: EMA20, EMA50'nin üzerinde.")
    elif price < ema20 < ema50:
        score -= 18
        reasons.append("Düşüş trendi: Fiyat, EMA20 ve EMA50'nin altında.")
    else:
        score -= 8
        reasons.append("Kısa vadeli trend zayıf: EMA20, EMA50'nin altında.")

    # 2. RSI (14) Kontrolü
    rsi = float(last["RSI"]) if pd.notna(last["RSI"]) else 50.0
    if rsi < 30:
        score += 20
        reasons.append(f"RSI {rsi:.1f} (aşırı satım): Tepki yükselişi olasılığı artmış.")
    elif rsi < 45:
        score += 8
        reasons.append(f"RSI {rsi:.1f}: Alım açısından görece makul bölgede.")
    elif rsi > 70:
        score -= 20
        reasons.append(f"RSI {rsi:.1f} (aşırı alım): Kâr satışı / düzeltme riski yüksek.")
    elif rsi > 60:
        score -= 6
        reasons.append(f"RSI {rsi:.1f}: Fiyat ısınmaya başlamış.")
    else:
        reasons.append(f"RSI {rsi:.1f}: Nötr bölgede.")

    # 3. MACD Kontrolü
    macd = float(last["MACD"])
    macd_sig = float(last["MACD_Signal"])
    if macd > macd_sig:
        score += 12
        reasons.append("MACD (19, 39, 9) sinyal çizgisinin üzerinde (pozitif momentum).")
    else:
        score -= 12
        reasons.append("MACD (19, 39, 9) sinyal çizgisinin altında (negatif momentum).")

    # 4. Hacim Kontrolü
    vol = float(last["Volume"])
    vol_avg = float(last["Vol_Avg20"]) if pd.notna(last["Vol_Avg20"]) else vol
    vol_ratio = vol / vol_avg if vol_avg > 0 else 1.0
    if vol_ratio >= 1.3:
        if change_pct > 0:
            score += 6
            reasons.append(f"Hacim ortalamanın {vol_ratio:.1f} katı ve fiyat artıyor (alıcı ilgisi güçlü).")
        elif change_pct < 0:
            score -= 6
            reasons.append(f"Hacim ortalamanın {vol_ratio:.1f} katı ve fiyat düşüyor (satış baskısı güçlü).")

    # Skoru 0-100 aralığında sınırla
    score = int(max(0, min(100, round(score))))

    if score >= 65:
        signal = "AL EĞİLİMİ"
        color = "green"
    elif score <= 35:
        signal = "SAT EĞİLİMİ"
        color = "red"
    else:
        signal = "BEKLE / NÖTR"
        color = "orange"

    return {
        "price": price,
        "change_pct": change_pct,
        "rsi": rsi,
        "ema20": ema20,
        "ema50": ema50,
        "vol_ratio": vol_ratio,
        "score": score,
        "signal": signal,
        "color": color,
        "reasons": reasons,
    }


@st.cache_data(ttl=300)
def fetch_data(ticker: str, period: str = "6mo", interval: str = "1d") -> pd.DataFrame:
    data = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
    if data is None or data.empty or len(data) < 30:
        return pd.DataFrame()
    return compute_indicators(data)


@st.cache_data(ttl=600)
def fetch_news_headlines(ticker: str, max_items: int = 8) -> list[dict]:
    """yfinance üzerinden hisseye ait son haber başlıklarını çeker."""
    try:
        raw_news = yf.Ticker(ticker).news or []
    except Exception:
        return []

    items = []
    for entry in raw_news[:max_items]:
        # Yeni ve eski yfinance haber şemalarını destekle
        content = entry.get("content") if isinstance(entry, dict) else None
        if isinstance(content, dict):
            title = content.get("title", "").strip()
            provider = content.get("provider") or {}
            publisher = provider.get("displayName", "Kaynak belirtilmedi")
            canon = content.get("canonicalUrl") or {}
            link = canon.get("url", "")
        elif isinstance(entry, dict):
            title = entry.get("title", "").strip()
            publisher = entry.get("publisher", "Kaynak belirtilmedi")
            link = entry.get("link", "")
        else:
            continue

        if title:
            items.append({"title": title, "publisher": publisher, "link": link})

    return items


def analyze_with_gemini(
    api_key: str,
    model_name: str,
    ticker: str,
    tech: dict,
    headlines: list[dict],
) -> str:
    """Teknik verileri ve son haber başlıklarını Gemini API'ye gönderip analiz alır."""
    news_text = (
        "\n".join(f"- {n['title']} ({n['publisher']})" for n in headlines)
        if headlines
        else "Bu hisse için güncel haber başlığı bulunamadı."
    )
    reasons_text = "\n".join(f"- {r}" for r in tech["reasons"])

    prompt = f"""Sen kişisel kullanım için hazırlanmış, nesnel bir ABD hisse analiz asistanısın.
Aşağıdaki teknik göstergeleri ve güncel haber başlıklarını birlikte değerlendirip Türkçe ve sade bir analiz yaz.
Kesin al/sat emri veya kazanç garantisi verme; bunun yatırım tavsiyesi olmadığını kısaca hatırlat.

Hisse: {ticker}
Son Fiyat: ${tech['price']:.2f} (Günlük değişim: {tech['change_pct']:+.2f}%)
EMA 20: ${tech['ema20']:.2f} | EMA 50: ${tech['ema50']:.2f}
RSI (14): {tech['rsi']:.1f}
Hacim / 20G Ort.: {tech['vol_ratio']:.2f}x
Teknik Skor: {tech['score']} / 100 ({tech['signal']})

Teknik Bulgular:
{reasons_text}

Son Haber Başlıkları:
{news_text}

Yanıtını şu başlıklarla kısa ve net biçimde ver:
1. **Haber Duygu Skoru (0-100):** (0 çok negatif, 50 nötr, 100 çok pozitif; kısa gerekçeyle)
2. **Öne Çıkan Haberler:** (2-3 madde)
3. **Teknik + Haber Birleşik Değerlendirme:** (Yükseliş mi, düşüş mü, bekle-gör mü daha ağır basıyor?)
4. **Dikkat Edilecek Riskler:** (2 kısa madde)
"""

    client = genai.Client(api_key=api_key)
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )
        return response.text or "Gemini boş yanıt döndürdü."
    finally:
        client.close()


# --- Arayüz ---
st.title("📈 ABD Hisse Analiz Paneli")
st.caption("Kişisel teknik + yapay zeka (Gemini) analiz aracı — yatırım tavsiyesi değildir.")

with st.sidebar:
    st.header("Ayarlar")
    ticker_input = st.text_input("Hisse Kodu (Ticker)", value="NVDA").strip().upper()
    period = st.selectbox("Veri Aralığı", ["3mo", "6mo", "1y", "2y"], index=1)
    interval = st.selectbox("Mum Süresi", ["1d", "1h"], index=0)

    st.markdown("---")
    st.subheader("🤖 Gemini API")
    default_api_key = os.getenv("GEMINI_API_KEY", "")
    gemini_api_key = st.text_input(
        "Gemini API Key",
        value=default_api_key,
        type="password",
        help="Google AI Studio'dan aldığın anahtarı buraya yapıştır veya GEMINI_API_KEY ortam değişkenine ekle.",
    )
    gemini_model = st.selectbox(
        "Model",
        options=["gemini-3.5-flash-lite", "gemini-3.8-flash"],
        index=0,
        help="Hızlı ve ekonomik kullanım için gemini-3.5-flash-lite önerilir.",
    )
    st.caption("Anahtar almak için: [Google AI Studio](https://aistudio.google.com/)")

    st.markdown("---")
    st.subheader("Hızlı Takip Listesi")
    watchlist_text = st.text_area(
        "Virgülle ayırarak hisse kodları gir:",
        value="AAPL, MSFT, NVDA, TSLA, AMZN, GOOGL, META",
        height=90,
    )
    watchlist = [t.strip().upper() for t in watchlist_text.split(",") if t.strip()]

tab_single, tab_scan = st.tabs(["🔍 Tek Hisse Analizi", "📋 Takip Listesi Tarayıcı"])

with tab_single:
    if not ticker_input:
        st.info("Sol menüden bir ABD hisse kodu gir (ör. AAPL, NVDA, TSLA).")
    else:
        with st.spinner(f"{ticker_input} verileri getiriliyor..."):
            df = fetch_data(ticker_input, period=period, interval=interval)

        if df.empty:
            st.error(f"'{ticker_input}' için yeterli veri bulunamadı. Hisse kodunu kontrol et.")
        else:
            res = analyze_stock(df)

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Son Fiyat", f"${res['price']:.2f}", f"{res['change_pct']:+.2f}%")
            col2.metric("RSI (14)", f"{res['rsi']:.1f}")
            col3.metric("Sinyal Skoru", f"{res['score']} / 100")
            col4.metric("Durum", res["signal"])

            # Mum grafiği + EMA20 / EMA50
            fig = go.Figure()
            fig.add_trace(
                go.Candlestick(
                    x=df.index,
                    open=df["Open"],
                    high=df["High"],
                    low=df["Low"],
                    close=df["Close"],
                    name="Fiyat",
                )
            )
            fig.add_trace(
                go.Scatter(x=df.index, y=df["EMA20"], mode="lines", name="EMA 20", line=dict(color="#1f77b4", width=1.6))
            )
            fig.add_trace(
                go.Scatter(x=df.index, y=df["EMA50"], mode="lines", name="EMA 50", line=dict(color="#ff7f0e", width=1.6))
            )
            fig.update_layout(
                title=f"{ticker_input} Fiyat ve Hareketli Ortalamalar",
                xaxis_rangeslider_visible=False,
                height=440,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Teknik Sinyal Gerekçeleri")
            for r in res["reasons"]:
                st.write(f"- {r}")

            st.subheader("📰 Son Haberler ve Gemini AI Analizi")
            headlines = fetch_news_headlines(ticker_input)
            with st.expander(f"Son haber başlıklarını göster ({len(headlines)})", expanded=False):
                if headlines:
                    for n in headlines:
                        if n["link"]:
                            st.markdown(f"- [{n['title']}]({n['link']}) — *{n['publisher']}*")
                        else:
                            st.markdown(f"- {n['title']} — *{n['publisher']}*")
                else:
                    st.write("Bu hisse için şu an haber başlığı bulunamadı.")

            if st.button(f"🤖 {ticker_input} için Gemini AI Analizi Al", type="primary"):
                if not gemini_api_key.strip():
                    st.warning("Önce sol menüdeki **Gemini API Key** alanına anahtarını yapıştır.")
                else:
                    with st.spinner("Gemini haberleri ve teknik göstergeleri yorumluyor..."):
                        try:
                            ai_report = analyze_with_gemini(
                                api_key=gemini_api_key.strip(),
                                model_name=gemini_model,
                                ticker=ticker_input,
                                tech=res,
                                headlines=headlines,
                            )
                            with st.container(border=True):
                                st.markdown(ai_report)
                        except Exception as exc:
                            st.error(f"Gemini API hatası: {exc}")

with tab_scan:
    st.subheader("Toplu Hisse Sinyal Özeti")
    if st.button("Listeyi Şimdi Tara", type="primary"):
        rows = []
        progress = st.progress(0)
        for i, symbol in enumerate(watchlist):
            data = fetch_data(symbol, period="6mo", interval="1d")
            if not data.empty:
                a = analyze_stock(data)
                rows.append(
                    {
                        "Hisse": symbol,
                        "Fiyat ($)": round(a["price"], 2),
                        "Günlük %": round(a["change_pct"], 2),
                        "RSI (14)": round(a["rsi"], 1),
                        "Skor": a["score"],
                        "Sinyal": a["signal"],
                    }
                )
            progress.progress((i + 1) / max(1, len(watchlist)))

        if rows:
            summary_df = pd.DataFrame(rows).sort_values("Skor", ascending=False)
            st.dataframe(summary_df, use_container_width=True, hide_index=True)
        else:
            st.warning("Listedeki hisseler için veri çekilemedi.")