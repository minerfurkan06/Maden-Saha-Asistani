import json
import math
import streamlit as st
from PIL import Image
import plotly.graph_objects as go
from google import genai
from google.genai import types

# Sayfa ayarları (Mobil uyumlu)
st.set_page_config(page_title="Maden Saha Asistanı", page_icon="⛏️", layout="centered")

st.title("⛏️ Maden Saha Asistanı")
st.caption("Fotoğraftan Tahmini Fragmentation (P80) & Stockpile Tonaj Hesabı")

# API Anahtarı Kontrolü
if "GEMINI_API_KEY" not in st.secrets:
    st.error("Streamlit Secrets içinde `GEMINI_API_KEY` bulunamadı. Lütfen ayarlardan ekleyin.")
    st.stop()

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
MODELS = ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]


def analyze_image_json(image: Image.Image, prompt: str) -> dict:
    """Önce Hydrogen ile dener; yoğunluk (503) olursa otomatik Flash-Lite'a geçer."""
    last_error = None
    for model_id in MODELS:
        try:
            response = client.models.generate_content(
                model=model_id,
                contents=[image, prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            st.caption(f"Kullanılan model: `{model_id}`")
            return json.loads(response.text)
        except Exception as e:
            last_error = e
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                continue
            raise e
    raise last_error


tab1, tab2 = st.tabs(["🪨 Fragmentation (P80)", "⛰️ Stockpile Tonaj"])

# ==========================================
# SEKME 1: FRAGMENTATION ANALİZİ
# ==========================================
with tab1:
    st.subheader("Patlatma Parça Boyutu Analizi")

    frag_file = st.file_uploader(
        "Yığın fotoğrafını çek veya galeriden seç",
        type=["jpg", "jpeg", "png"],
        key="frag_upload",
    )

    col1, col2 = st.columns(2)
    with col1:
        ref_obj_frag = st.text_input("Referans Obje", value="Baret", key="ref_frag")
    with col2:
        ref_size_frag = st.number_input(
            "Referans Boyutu (cm)", min_value=5.0, max_value=500.0, value=30.0, step=1.0, key="size_frag"
        )

    fines_factor = st.slider(
        "İnce Malzeme (Fines) Düzeltme Katsayısı (%)",
        min_value=0,
        max_value=30,
        value=10,
        help="2D yüzey fotoğrafları alttaki ince malzemeyi gizler. Bu değer P20/P50/P80 tahminlerini aşağı yönlü düzeltir.",
    )

    if frag_file is not None:
        img = Image.open(frag_file)
        st.image(img, use_container_width=True)

        if st.button("Fragmentation Analiz Et", type="primary", use_container_width=True):
            with st.spinner("Kayaç boyutları analiz ediliyor..."):
                prompt = f"""
                Sen deneyimli bir maden mühendisisin. Bu patlatılmış malzeme (muckpile) fotoğrafını analiz et.
                Fotoğraftaki referans obje: "{ref_obj_frag}", gerçek boyutu yaklaşık {ref_size_frag} cm.
                
                Referans objeyi ölçek alarak yüzeydeki kayaç parçalarının boyut dağılımını (santimetre cinsinden) tahmin et.
                Sadece aşağıdaki JSON formatında yanıt ver:
                {{
                    "referans_bulundu": true veya false,
                    "p20_cm": float,
                    "p50_cm": float,
                    "p80_cm": float,
                    "max_blok_cm": float,
                    "ince_malzeme_yuzde": float,
                    "degerlendirme": "Kısa teknik saha yorumu (Türkçe, maksimum 3 cümle)"
                }}
                """
                try:
                    data = analyze_image_json(img, prompt)

                    if not data.get("referans_bulundu", True):
                        st.warning("Referans obje fotoğrafta net seçilemedi. Sonuçlar düşük doğrulukta olabilir.")

                    # İnce malzeme düzeltmesi uygula
                    k = 1.0 - (fines_factor / 100.0)
                    p20 = round(data["p20_cm"] * k, 1)
                    p50 = round(data["p50_cm"] * k, 1)
                    p80 = round(data["p80_cm"] * k, 1)
                    max_b = round(data["max_blok_cm"], 1)

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("P20", f"{p20} cm")
                    m2.metric("P50", f"{p50} cm")
                    m3.metric("P80", f"{p80} cm")
                    m4.metric("Max Blok", f"{max_b} cm")

                    # Kümülatif Elek Geçen Eğrisi (Plotly)
                    sizes = [0, p20, p50, p80, max_b]
                    passing = [0, 20, 50, 80, 100]

                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(
                            x=sizes,
                            y=passing,
                            mode="lines+markers",
                            name="Tahmini Dağılım",
                            line=dict(width=3),
                        )
                    )
                    fig.add_hline(y=80, line_dash="dash", annotation_text="P80")
                    fig.update_layout(
                        title="Tahmini Parça Boyutu Dağılım Eğrisi",
                        xaxis_title="Parça Boyutu (cm)",
                        yaxis_title="Kümülatif Geçen (%)",
                        yaxis=dict(range=[0, 105]),
                        margin=dict(l=20, r=20, t=40, b=20),
                        height=320,
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    st.info(f"**Saha Değerlendirmesi:** {data['degerlendirme']}")

                except Exception as e:
                    st.error(f"Analiz sırasında hata oluştu: {e}")

# ==========================================
# SEKME 2: STOCKPILE TONAJ HESABI
# ==========================================
with tab2:
    st.subheader("Stockpile (Yığın) Tonaj Tahmini")

    pile_file = st.file_uploader(
        "Stockpile fotoğrafını çek veya galeriden seç",
        type=["jpg", "jpeg", "png"],
        key="pile_upload",
    )

    col1, col2 = st.columns(2)
    with col1:
        ref_obj_pile = st.text_input("Referans Obje", value="Kamyon / Baret", key="ref_pile")
        density = st.number_input(
            "Kabarmış Yığın Yoğunluğu (t/m³)", min_value=0.5, max_value=4.0, value=1.65, step=0.05
        )
    with col2:
        ref_size_pile = st.number_input(
            "Referans Boyutu (metre)", min_value=0.1, max_value=50.0, value=3.0, step=0.1, key="size_pile"
        )
        geometry = st.selectbox(
            "Yığın Geometrisi",
            ["Konik Yığın (Koni)", "Uzun Sırt Yığın (Üçgen Prizma)"],
        )

    if pile_file is not None:
        img_pile = Image.open(pile_file)
        st.image(img_pile, use_container_width=True)

        if st.button("Tonaj Hesapla", type="primary", use_container_width=True):
            with st.spinner("Yığın boyutları ve hacmi hesaplanıyor..."):
                prompt_pile = f"""
                Sen deneyimli bir maden mühendisisin. Bu stockpile (malzeme yığını) fotoğrafını analiz et.
                Fotoğraftaki referans obje: "{ref_obj_pile}", gerçek boyutu yaklaşık {ref_size_pile} metre.
                Seçilen yığın geometrisi: {geometry}.

                Referans objeyi ölçek alarak yığının metre cinsinden tahmini boyutlarını çıkar.
                Sadece aşağıdaki JSON formatında yanıt ver:
                {{
                    "referans_bulundu": true veya false,
                    "taban_genisligi_m": float,
                    "yukseklik_m": float,
                    "uzunluk_m": float,
                    "degerlendirme": "Geometri ve perspektif kısıtları hakkında kısa teknik not (Türkçe, maksimum 3 cümle)"
                }}
                (Not: Koni seçiliyse uzunluk_m değerini taban_genisligi_m ile aynı ver.)
                """
                try:
                    pdata = analyze_image_json(img_pile, prompt_pile)

                    if not pdata.get("referans_bulundu", True):
                        st.warning("Referans obje net tespit edilemedi. Boyut tahmininde sapma olabilir.")

                    D = float(pdata["taban_genisligi_m"])
                    H = float(pdata["yukseklik_m"])
                    L = float(pdata["uzunluk_m"])

                    # Deterministik Geometrik Hacim Hesabı
                    if "Koni" in geometry:
                        r = D / 2.0
                        volume = (1.0 / 3.0) * math.pi * (r ** 2) * H
                    else:
                        # Üçgen prizma yaklaşımı: (Taban * Yükseklik / 2) * Uzunluk
                        volume = 0.5 * D * H * L

                    tonnage = volume * density
                    ton_min = tonnage * 0.85
                    ton_max = tonnage * 1.15

                    c1, c2 = st.columns(2)
                    c1.metric("Tahmini Hacim", f"{volume:,.1f} m³")
                    c2.metric("Tahmini Tonaj", f"{tonnage:,.0f} ton")

                    st.caption(f"±%15 saha tolerans aralığı: **{ton_min:,.0f} – {ton_max:,.0f} ton**")

                    st.markdown(
                        f"**Ölçülen Boyutlar:** Taban Genişliği: `{D:.1f} m` | Yükseklik: `{H:.1f} m`"
                        + (f" | Uzunluk: `{L:.1f} m`" if "Prizma" in geometry else "")
                    )
                    st.info(f"**Saha Değerlendirmesi:** {pdata['degerlendirme']}")

                except Exception as e:
                    st.error(f"Hesaplama sırasında hata oluştu: {e}")
