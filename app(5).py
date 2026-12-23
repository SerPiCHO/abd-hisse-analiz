import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

try:
    from google import genai
    GENAI_AVAILABLE = True
    GENAI_IMPORT_ERROR = ""
except Exception as import_exc:
    genai = None
    GENAI_AVAILABLE = False
    GENAI_IMPORT_ERROR = str(import_exc)

# Sayfa ayarları (masaüstü ve telefon ekranına uyumlu)
st.set_page_config(
    page_title="Hisse, Kripto & Emtia Analiz Paneli",
    page_icon="📈",
    layout="wide",
)

# EMA strateji profilleri
EMA_PROFILES = {
    "Gün İçi Standart (Day Trading) — EMA 9, 21": (9, 21),
    "Agresif Scalping (Çok Hızlı Al-Sat) — EMA 5, 8, 13": (5, 8, 13),
    "Kurumsal & Hacimli Hareketler — EMA 8, 20": (8, 20),
    "Momentum — EMA 20, 50": (20, 50),
}

EMA_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]

# Varsayılan takip listesi: ABD Hisseleri + Kripto Paralar + Küresel Emtialar (Yahoo Finance kodları)
DEFAULT_STOCKS = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
    "TSLA": "Tesla",
    "AMZN": "Amazon",
    "GOOGL": "Alphabet (Google)",
    "META": "Meta Platforms",
    "AMD": "AMD",
    "NFLX": "Netflix",
    "AVGO": "Broadcom",
    "PLTR": "Palantir",
    "COIN": "Coinbase",
    "MSTR": "MicroStrategy",
    "JPM": "JPMorgan Chase",
    "SPY": "S&P 500 ETF",
    "QQQ": "Nasdaq 100 ETF",
}

DEFAULT_CRYPTO = {
    "BTC-USD": "Bitcoin",
    "ETH-USD": "Ethereum",
    "SOL-USD": "Solana",
    "BNB-USD": "BNB",
    "XRP-USD": "XRP",
    "ADA-USD": "Cardano",
    "DOGE-USD": "Dogecoin",
    "AVAX-USD": "Avalanche",
    "LINK-USD": "Chainlink",
    "LTC-USD": "Litecoin",
}

DEFAULT_COMMODITIES = {
    # Değerli Metaller
    "GC=F": "Altın",
    "SI=F": "Gümüş",
    "PL=F": "Platin",
    "PA=F": "Paladyum",
    # Enerji
    "CL=F": "WTI Ham Petrol",
    "BZ=F": "Brent Petrol",
    "NG=F": "Doğal Gaz",
    "RB=F": "Benzin (RBOB)",
    "HO=F": "Isıtma Yakıtı",
    # Endüstriyel Metaller
    "HG=F": "Bakır",
    "ALI=F": "Alüminyum",
    # Tarım ve Tahıllar
    "ZC=F": "Mısır",
    "ZW=F": "Buğday",
    "ZS=F": "Soya Fasulyesi",
    "ZM=F": "Soya Küspesi",
    "ZL=F": "Soya Yağı",
    "ZO=F": "Yulaf",
    "ZR=F": "Pirinç",
    # Yumuşak Emtialar (Softs)
    "KC=F": "Kahve",
    "SB=F": "Şeker",
    "CC=F": "Kakao",
    "CT=F": "Pamuk",
    "OJ=F": "Portakal Suyu",
    # Hayvancılık
    "LE=F": "Canlı Sığır",
    "GF=F": "Besi Sığırı",
    "HE=F": "Domuz (Lean Hogs)",
}

ALL_ASSETS = {**DEFAULT_STOCKS, **DEFAULT_CRYPTO, **DEFAULT_COMMODITIES}

INTERVAL_LABELS = {
    "5m": "5 Dakika",
    "15m": "15 Dakika",
    "30m": "30 Dakika",
    "1h": "1 Saat",
    "2h": "2 Saat",
    "3h": "3 Saat",
    "4h": "4 Saat",
    "1d": "1 Gün",
}

MINUTE_INTERVALS = {"5m", "15m", "30m"}
RESAMPLE_HOURS = {"2h": 2, "3h": 3, "4h": 4}
LONG_PERIODS = {"3mo", "6mo", "1y", "2y"}


def get_asset_type(symbol: str) -> str:
    if symbol in DEFAULT_CRYPTO or symbol.endswith("-USD"):
        return "Kripto"
    if symbol in DEFAULT_COMMODITIES or symbol.endswith("=F"):
        return "Emtia"
    return "Hisse"


def format_asset_label(symbol: str) -> str:
    name = ALL_ASSETS.get(symbol, symbol)
    kind = get_asset_type(symbol)
    if name == symbol:
        return f"{symbol} [{kind}]"
    return f"{symbol} — {name} [{kind}]"


# Teknik indikatör fonksiyonları (ekstra ağır kütüphane gerektirmez)
def compute_indicators(df: pd.DataFrame, ema_periods: tuple[int, ...] = (9, 21)) -> pd.DataFrame:
    df = df.copy()

    # yfinance bazen çoklu sütun (MultiIndex) döndürebilir; düzleştiriyoruz
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    close = df["Close"].astype(float)
    volume = df["Volume"].astype(float)

    # Seçilen EMA değerlerini hesapla
    for p in ema_periods:
        df[f"EMA{p}"] = close.ewm(span=p, adjust=False).mean()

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


def analyze_stock(df: pd.DataFrame, ema_periods: tuple[int, ...] = (9, 21)) -> dict:
    """Son verilere göre 0-100 arası skor, sinyal ve gerekçeler üretir."""
    last = df.iloc[-1]
    prev = df.iloc[-2]

    score = 50
    reasons = []

    price = float(last["Close"])
    prev_price = float(prev["Close"])
    change_pct = ((price - prev_price) / prev_price) * 100 if prev_price else 0.0

    # 1. Trend Kontrolü (Seçilen EMA stratejisi)
    ema_values = {p: float(last[f"EMA{p}"]) for p in ema_periods}
    if len(ema_periods) == 3:
        p1, p2, p3 = ema_periods
        e1, e2, e3 = ema_values[p1], ema_values[p2], ema_values[p3]
        if price > e1 > e2 > e3:
            score += 18
            reasons.append(f"Güçlü yükseliş dizilimi: Fiyat > EMA{p1} > EMA{p2} > EMA{p3}.")
        elif e1 > e2 > e3:
            score += 10
            reasons.append(f"Pozitif trend dizilimi: EMA{p1} > EMA{p2} > EMA{p3}.")
        elif price < e1 < e2 < e3:
            score -= 18
            reasons.append(f"Güçlü düşüş dizilimi: Fiyat < EMA{p1} < EMA{p2} < EMA{p3}.")
        elif e1 < e2 < e3:
            score -= 10
            reasons.append(f"Negatif trend dizilimi: EMA{p1} < EMA{p2} < EMA{p3}.")
        else:
            reasons.append(f"EMA{p1}, EMA{p2} ve EMA{p3} karışık / yatay görünümde.")
    else:
        p1, p2 = ema_periods[0], ema_periods[1]
        e1, e2 = ema_values[p1], ema_values[p2]
        if price > e1 > e2:
            score += 18
            reasons.append(f"Güçlü yükseliş trendi: Fiyat, EMA{p1} ve EMA{p2}'nin üzerinde.")
        elif e1 > e2:
            score += 8
            reasons.append(f"Kısa vadeli trend pozitif: EMA{p1}, EMA{p2}'nin üzerinde.")
        elif price < e1 < e2:
            score -= 18
            reasons.append(f"Düşüş trendi: Fiyat, EMA{p1} ve EMA{p2}'nin altında.")
        else:
            score -= 8
            reasons.append(f"Kısa vadeli trend zayıf: EMA{p1}, EMA{p2}'nin altında.")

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

    # 3. MACD (19, 39, 9) Kontrolü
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
        "ema_values": ema_values,
        "vol_ratio": vol_ratio,
        "score": score,
        "signal": signal,
        "color": color,
        "reasons": reasons,
    }


def resolve_fetch_params(period: str, interval: str) -> tuple[str, str, int | None, bool]:
    """yfinance sınırlarına göre (api_period, api_interval, resample_hours, period_capped) döndürür."""
    period_capped = False
    api_period = period

    if interval in MINUTE_INTERVALS and period in LONG_PERIODS:
        api_period = "60d"
        period_capped = True

    if interval in RESAMPLE_HOURS:
        return api_period, "1h", RESAMPLE_HOURS[interval], period_capped

    return api_period, interval, None, period_capped


def resample_ohlcv(df: pd.DataFrame, hours: int) -> pd.DataFrame:
    """1 saatlik mumları 2, 3 veya 4 saatlik mumlara birleştirir."""
    if df.empty:
        return df
    data = df.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    agg_map = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    available_agg = {k: v for k, v in agg_map.items() if k in data.columns}
    resampled = data.resample(f"{hours}h").agg(available_agg)
    return resampled.dropna(subset=["Open", "High", "Low", "Close"])


@st.cache_data(ttl=300)
def fetch_data(
    ticker: str,
    period: str = "6mo",
    interval: str = "1d",
    ema_periods: tuple[int, ...] = (9, 21),
) -> pd.DataFrame:
    api_period, api_interval, resample_hours, _ = resolve_fetch_params(period, interval)
    data = yf.download(ticker, period=api_period, interval=api_interval, progress=False, auto_adjust=True)
    if data is None or data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    if resample_hours is not None:
        data = resample_ohlcv(data, resample_hours)
    if data.empty or len(data) < 30:
        return pd.DataFrame()
    return compute_indicators(data, ema_periods=ema_periods)


@st.cache_data(ttl=600)
def fetch_news_headlines(ticker: str, max_items: int = 8) -> list[dict]:
    """yfinance üzerinden varlığa ait son haber başlıklarını çeker."""
    try:
        raw_news = yf.Ticker(ticker).news or []
    except Exception:
        return []

    items = []
    for entry in raw_news[:max_items]:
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
    ema_profile_name: str,
) -> str:
    """Teknik verileri ve son haber başlıklarını Gemini API'ye gönderip analiz alır."""
    asset_kind = get_asset_type(ticker)
    asset_name = ALL_ASSETS.get(ticker, ticker)
    ema_line = " | ".join(f"EMA {p}: ${v:,.2f}" for p, v in tech["ema_values"].items())
    news_text = (
        "\n".join(f"- {n['title']} ({n['publisher']})" for n in headlines)
        if headlines
        else "Bu varlık için güncel haber başlığı bulunamadı."
    )
    reasons_text = "\n".join(f"- {r}" for r in tech["reasons"])

    prompt = f"""Sen kişisel kullanım için hazırlanmış, nesnel bir ABD hisse, kripto ve emtia analiz asistanısın.
Aşağıdaki teknik göstergeleri ve güncel haber başlıklarını birlikte değerlendirip Türkçe ve sade bir analiz yaz.
Kesin al/sat emri veya kazanç garantisi verme; bunun yatırım tavsiyesi olmadığını kısaca hatırlat.

Varlık: {ticker} ({asset_name}) — Tür: {asset_kind}
Son Fiyat: ${tech['price']:,.2f} (Günlük değişim: {tech['change_pct']:+.2f}%)
EMA Stratejisi: {ema_profile_name}
{ema_line}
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
st.title("📈 Hisse, Kripto & Emtia Analiz Paneli")
st.caption("Kişisel teknik (seçilebilir EMA, MACD 19, 39, 9) + yapay zeka (Gemini) analiz aracı — yatırım tavsiyesi değildir.")

with st.sidebar:
    st.header("Ayarlar")
    ema_profile_name = st.selectbox(
        "EMA Stratejisi",
        options=list(EMA_PROFILES.keys()),
        index=0,
    )
    selected_ema_periods = EMA_PROFILES[ema_profile_name]

    period = st.selectbox("Veri Aralığı", ["5d", "1mo", "60d", "3mo", "6mo", "1y", "2y"], index=4)
    interval = st.selectbox(
        "Mum Süresi",
        options=list(INTERVAL_LABELS.keys()),
        index=7,
        format_func=lambda x: INTERVAL_LABELS[x],
    )
    _, _, resample_h, is_capped = resolve_fetch_params(period, interval)
    if is_capped:
        st.caption("ℹ️ Dakikalık verilerde Yahoo Finance en fazla **60 gün** döndürdüğü için aralık otomatik `60d` olarak çekilir.")
    if resample_h is not None:
        st.caption(f"ℹ️ {resample_h} saatlik mumlar, 1 saatlik verilerden otomatik birleştirilerek hesaplanır.")

    st.markdown("---")
    st.subheader("Takip Listesi ve Seçim")
    category_filter = st.radio(
        "Kategori Göster",
        options=["Tümü", "Hisseler", "Kripto", "Emtia"],
        index=0,
        horizontal=True,
    )

    if category_filter == "Hisseler":
        available_symbols = list(DEFAULT_STOCKS.keys())
    elif category_filter == "Kripto":
        available_symbols = list(DEFAULT_CRYPTO.keys())
    elif category_filter == "Emtia":
        available_symbols = list(DEFAULT_COMMODITIES.keys())
    else:
        available_symbols = list(ALL_ASSETS.keys())

    custom_raw = st.text_input(
        "Ekstra sembol ekle (virgülle):",
        value="",
        placeholder="Ör: INTC, UNI-USD",
        help="Kripto için sonuna -USD (ör. UNI-USD), vadeli emtia için =F ekle (ör. GC=F).",
    )
    custom_symbols = [s.strip().upper() for s in custom_raw.split(",") if s.strip()]
    for sym in custom_symbols:
        if sym not in available_symbols:
            available_symbols.append(sym)

    selected_watchlist = st.multiselect(
        "Taranacak varlıkları seç:",
        options=available_symbols,
        default=available_symbols,
        format_func=format_asset_label,
    )

    single_options = selected_watchlist if selected_watchlist else available_symbols
    ticker_input = st.selectbox(
        "Detaylı analiz edilecek varlık:",
        options=single_options,
        index=0,
        format_func=format_asset_label,
    )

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

tab_single, tab_scan = st.tabs(["🔍 Tek Varlık Analizi", "📋 Takip Listesi Tarayıcı"])

with tab_single:
    if not ticker_input:
        st.info("Sol menüden bir ABD hissesi veya kripto para seç.")
    else:
        with st.spinner(f"{ticker_input} verileri getiriliyor..."):
            df = fetch_data(
                ticker_input,
                period=period,
                interval=interval,
                ema_periods=selected_ema_periods,
            )

        if df.empty:
            st.error(f"'{ticker_input}' için yeterli veri bulunamadı. Sembolü kontrol et.")
        else:
            res = analyze_stock(df, ema_periods=selected_ema_periods)
            asset_name = ALL_ASSETS.get(ticker_input, ticker_input)
            asset_kind = get_asset_type(ticker_input)

            st.subheader(f"{asset_name} ({ticker_input}) — {asset_kind}")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Son Fiyat", f"${res['price']:,.2f}", f"{res['change_pct']:+.2f}%")
            col2.metric("RSI (14)", f"{res['rsi']:.1f}")
            col3.metric("Sinyal Skoru", f"{res['score']} / 100")
            col4.metric("Durum", res["signal"])

            # Mum grafiği + seçilen EMA çizgileri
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
            for idx, p in enumerate(selected_ema_periods):
                fig.add_trace(
                    go.Scatter(
                        x=df.index,
                        y=df[f"EMA{p}"],
                        mode="lines",
                        name=f"EMA {p}",
                        line=dict(color=EMA_COLORS[idx % len(EMA_COLORS)], width=1.6),
                    )
                )
            fig.update_layout(
                title=f"{ticker_input} Fiyat ve EMA ({', '.join(map(str, selected_ema_periods))}) — {INTERVAL_LABELS.get(interval, interval)}",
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
                    st.write("Bu varlık için şu an haber başlığı bulunamadı.")

            if not GENAI_AVAILABLE:
                st.warning(
                    "`google-genai` paketi bu ortamda yüklü değil. GitHub'daki `requirements.txt` dosyasına "
                    "`google-genai>=1.0.0` satırını ekleyip Streamlit Cloud'da uygulamayı yeniden başlat "
                    "(**Manage app → Reboot app**)."
                )
            elif st.button(f"🤖 {ticker_input} için Gemini AI Analizi Al", type="primary"):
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
                                ema_profile_name=ema_profile_name,
                            )
                            with st.container(border=True):
                                st.markdown(ai_report)
                        except Exception as exc:
                            st.error(f"Gemini API hatası: {exc}")

with tab_scan:
    st.subheader(f"Toplu Sinyal Özeti ({len(selected_watchlist)} seçili varlık)")
    st.info(
        "Not: Tüm 52 varlığı tek seferde taramak yfinance hızına bağlı olarak biraz zaman alabilir; "
        "istersen sol menüden önce **Hisseler / Kripto / Emtia** filtresiyle daha hızlı tarama yapabilirsin. "
        "Ayrıca bazı küçük/yerel emtiaların Yahoo Finance üzerinde ücretsiz vadeli verisi bulunmadığı için "
        "yaygın küresel kontratlar eklendi; eklemek istediğin başka bir kontrat olursa `=F` uzantılı koduyla "
        "ekstra sembol kutusuna yazabilirsin."
    )
    if not selected_watchlist:
        st.info("Sol menüdeki takip listesinden en az bir hisse, kripto para veya emtia seç.")
    elif st.button("Seçili Listeyi Şimdi Tara", type="primary"):
        rows = []
        progress = st.progress(0)
        for i, symbol in enumerate(selected_watchlist):
            data = fetch_data(
                symbol,
                period=period,
                interval=interval,
                ema_periods=selected_ema_periods,
            )
            if not data.empty:
                a = analyze_stock(data, ema_periods=selected_ema_periods)
                rows.append(
                    {
                        "Tür": get_asset_type(symbol),
                        "Sembol": symbol,
                        "Ad": ALL_ASSETS.get(symbol, symbol),
                        "Fiyat ($)": round(a["price"], 2),
                        "Günlük %": round(a["change_pct"], 2),
                        "RSI (14)": round(a["rsi"], 1),
                        "Skor": a["score"],
                        "Sinyal": a["signal"],
                    }
                )
            progress.progress((i + 1) / max(1, len(selected_watchlist)))

        if rows:
            summary_df = pd.DataFrame(rows).sort_values("Skor", ascending=False)
            st.dataframe(summary_df, use_container_width=True, hide_index=True)
        else:
            st.warning("Seçilen varlıklar için veri çekilemedi.")