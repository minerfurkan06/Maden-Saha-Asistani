import json
import math
import streamlit as st
from PIL import Image, ImageOps
import plotly.graph_objects as go
from google import genai
from google.genai import types

# Sayfa ayarları (Mobil uyumlu)
st.set_page_config(page_title="Maden Saha Asistanı", page_icon="⛏️", layout="centered")

st.title("⛏️ Maden Saha Asistanı")
st.caption("Fotoğraftan Tahmini Fragmentation (P80), Stockpile Tonaj & İnteraktif Maskeleme")

# API Anahtarı Kontrolü
if "GEMINI_API_KEY" not in st.secrets:
    st.error("Streamlit Secrets içinde `GEMINI_API_KEY` bulunamadı. Lütfen ayarlardan ekleyin.")
    st.stop()

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
MODELS = ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]


def load_and_rotate_image(uploaded_file, angle: int) -> Image.Image:
    """Fotoğrafı EXIF yönüne göre düzeltir ve seçilen açı kadar saat yönünde döndürür."""
    img = Image.open(uploaded_file)
    img = ImageOps.exif_transpose(img)
    if angle != 0:
        img = img.rotate(-angle, expand=True)
    return img


def analyze_image_json(image: Image.Image, prompt: str) -> tuple[dict, str]:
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
            return json.loads(response.text), model_id
        except Exception as e:
            last_error = e
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                continue
            raise e
    raise last_error


def build_interactive_overlay(
    img: Image.Image,
    polygon_pts: list,
    boulders: list,
    ref_box: list,
    opacity: float,
    show_mask: bool,
    show_boulders: bool,
    show_ref: bool,
    dragmode: str,
) -> go.Figure:
    """Fotoğraf üzerine düzenlenebilir kırmızı maske, iri blok ve referans kutuları çizer."""
    w, h = img.size
    fig = go.Figure()

    # Arka plan fotoğrafı
    fig.add_layout_image(
        dict(
            source=img,
            xref="x",
            yref="y",
            x=0,
            y=0,
            sizex=w,
            sizey=h,
            sizing="stretch",
            xanchor="left",
            yanchor="top",
            layer="below",
        )
    )

    # 1. Patlamış Malzeme / Yığın Kırmızı Poligon Maskesi
    if show_mask and polygon_pts and len(polygon_pts) >= 3:
        path_cmds = []
        for idx, pt in enumerate(polygon_pts):
            if isinstance(pt, (list, tuple)) and len(pt) == 2:
                px = (float(pt[0]) / 1000.0) * w
                py = (float(pt[1]) / 1000.0) * h
                cmd = "M" if idx == 0 else "L"
                path_cmds.append(f"{cmd} {px:.1f},{py:.1f}")
        if len(path_cmds) >= 3:
            svg_path = " ".join(path_cmds) + " Z"
            fig.add_shape(
                type="path",
                path=svg_path,
                fillcolor=f"rgba(255, 30, 30, {opacity})",
                line=dict(color="rgba(255, 50, 50, 0.95)", width=2),
                editable=True,
            )

    # 2. İri Bloklar (Boulder / Oversize) - Turuncu Çerçeve
    if show_boulders and boulders:
        for box in boulders:
            if isinstance(box, (list, tuple)) and len(box) == 4:
                x1, y1, x2, y2 = [float(v) for v in box]
                fig.add_shape(
                    type="rect",
                    x0=(x1 / 1000.0) * w,
                    y0=(y1 / 1000.0) * h,
                    x1=(x2 / 1000.0) * w,
                    y1=(y2 / 1000.0) * h,
                    fillcolor="rgba(255, 165, 0, 0.18)",
                    line=dict(color="orange", width=2),
                    editable=True,
                )

    # 3. Referans Obje - Yeşil Çerçeve
    if show_ref and ref_box and len(ref_box) == 4:
        x1, y1, x2, y2 = [float(v) for v in ref_box]
        fig.add_shape(
            type="rect",
            x0=(x1 / 1000.0) * w,
            y0=(y1 / 1000.0) * h,
            x1=(x2 / 1000.0) * w,
            y1=(y2 / 1000.0) * h,
            fillcolor="rgba(0, 230, 118, 0.15)",
            line=dict(color="#00e676", width=2, dash="dot"),
            editable=True,
        )

    # Eksen ve çizim aracı ayarları
    fig.update_xaxes(range=[0, w], visible=False, constrain="domain")
    fig.update_yaxes(range=[h, 0], visible=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        height=440,
        dragmode=dragmode,
        newshape=dict(
            fillcolor=f"rgba(255, 30, 30, {opacity})",
            line=dict(color="red", width=2),
        ),
    )
    return fig


PLOTLY_CONFIG = {
    "editable": True,
    "displaylogo": False,
    "modeBarButtonsToAdd": [
        "drawclosedpath",
        "drawrect",
        "eraseshape",
    ],
}

MODE_MAP = {
    "Sürükle / Düzenle": "pan",
    "Yeni Kırmızı Sınır Çiz": "drawclosedpath",
    "Kutu Çiz": "drawrect",
}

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
        angle_frag = st.radio(
            "Fotoğrafı Döndür (Saat Yönü)",
            [0, 90, 180, 270],
            horizontal=True,
            format_func=lambda x: f"{x}°",
            key="angle_frag",
        )
        img = load_and_rotate_image(frag_file, angle_frag)

        # Yeni fotoğraf yüklendiyse veya açı değiştiyse eski sonucu temizle
        state_key_f = f"{frag_file.file_id}_{angle_frag}"
        if st.session_state.get("frag_state_key") != state_key_f:
            st.session_state["frag_state_key"] = state_key_f
            st.session_state.pop("frag_data", None)

        if "frag_data" not in st.session_state:
            st.image(img, use_container_width=True)

        if st.button("Fragmentation Analiz Et", type="primary", use_container_width=True):
            with st.spinner("Kayaç boyutları ve yığın sınırları analiz ediliyor..."):
                prompt = f"""
                Sen deneyimli bir maden mühendisisin. Bu patlatılmış malzeme (muckpile) fotoğrafını analiz et.
                Fotoğraftaki referans obje: "{ref_obj_frag}", gerçek boyutu yaklaşık {ref_size_frag} cm.

                Koordinat kuralları: Tüm koordinatlar 0 ile 1000 arasında normalize edilmiş [x, y] formatında olmalıdır (x=0 sol, x=1000 sağ, y=0 üst, y=1000 alt).

                Sadece aşağıdaki JSON formatında yanıt ver:
                {{
                    "referans_bulundu": true veya false,
                    "p20_cm": float,
                    "p50_cm": float,
                    "p80_cm": float,
                    "max_blok_cm": float,
                    "ince_malzeme_yuzde": float,
                    "muckpile_poligon": [[x1, y1], [x2, y2], ...],
                    "iri_bloklar": [[x1, y1, x2, y2], ...],
                    "referans_kutu": [x1, y1, x2, y2] veya [],
                    "degerlendirme": "Kısa teknik saha yorumu (Türkçe, maksimum 3 cümle)"
                }}
                (Not: muckpile_poligon, patlamış malzeme yığınının dış sınırını çevreleyen 8-15 noktalı bir poligon olsun. iri_bloklar en belirgin 3-5 büyük bloğun kutuları olsun.)
                """
                try:
                    data, used_model = analyze_image_json(img, prompt)
                    st.session_state["frag_data"] = data
                    st.session_state["frag_model"] = used_model
                except Exception as e:
                    st.error(f"Analiz sırasında hata oluştu: {e}")

        if "frag_data" in st.session_state:
            data = st.session_state["frag_data"]
            st.caption(f"Kullanılan model: `{st.session_state.get('frag_model', '')}`")

            if not data.get("referans_bulundu", True):
                st.warning("Referans obje fotoğrafta net seçilemedi. Sonuçlar düşük doğrulukta olabilir.")

            # İnteraktif Görselleştirme ve Çizim Kontrolleri
            draw_mode_f = st.radio(
                "Etkileşim Modu",
                list(MODE_MAP.keys()),
                horizontal=True,
                key="mode_frag",
            )
            c_op, c_m, c_b, c_r = st.columns([2, 1, 1, 1])
            with c_op:
                opacity_f = st.slider("Kırmızı Saydamlık", 0.0, 0.8, 0.35, 0.05, key="op_frag")
            with c_m:
                show_m_f = st.checkbox("AI Yığın", value=True, key="sm_frag")
            with c_b:
                show_b_f = st.checkbox("İri Blok", value=True, key="sb_frag")
            with c_r:
                show_r_f = st.checkbox("Referans", value=True, key="sr_frag")

            overlay_fig = build_interactive_overlay(
                img=img,
                polygon_pts=data.get("muckpile_poligon", []),
                boulders=data.get("iri_bloklar", []),
                ref_box=data.get("referans_kutu", []),
                opacity=opacity_f,
                show_mask=show_m_f,
                show_boulders=show_b_f,
                show_ref=show_r_f,
                dragmode=MODE_MAP[draw_mode_f],
            )
            st.plotly_chart(overlay_fig, use_container_width=True, config=PLOTLY_CONFIG)

            # İnce malzeme düzeltmesi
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

            # Kümülatif Elek Geçen Eğrisi
            sizes = [0, p20, p50, p80, max_b]
            passing = [0, 20, 50, 80, 100]

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(x=sizes, y=passing, mode="lines+markers", name="Tahmini Dağılım", line=dict(width=3))
            )
            fig.add_hline(y=80, line_dash="dash", annotation_text="P80")
            fig.update_layout(
                title="Tahmini Parça Boyutu Dağılım Eğrisi",
                xaxis_title="Parça Boyutu (cm)",
                yaxis_title="Kümülatif Geçen (%)",
                yaxis=dict(range=[0, 105]),
                margin=dict(l=20, r=20, t=40, b=20),
                height=300,
            )
            st.plotly_chart(fig, use_container_width=True)
            st.info(f"**Saha Değerlendirmesi:** {data['degerlendirme']}")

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
        angle_pile = st.radio(
            "Fotoğrafı Döndür (Saat Yönü)",
            [0, 90, 180, 270],
            horizontal=True,
            format_func=lambda x: f"{x}°",
            key="angle_pile",
        )
        img_pile = load_and_rotate_image(pile_file, angle_pile)

        state_key_p = f"{pile_file.file_id}_{angle_pile}"
        if st.session_state.get("pile_state_key") != state_key_p:
            st.session_state["pile_state_key"] = state_key_p
            st.session_state.pop("pile_data", None)

        if "pile_data" not in st.session_state:
            st.image(img_pile, use_container_width=True)

        if st.button("Tonaj Hesapla", type="primary", use_container_width=True):
            with st.spinner("Yığın sınırları, boyutları ve hacmi hesaplanıyor..."):
                prompt_pile = f"""
                Sen deneyimli bir maden mühendisisin. Bu stockpile (malzeme yığını) fotoğrafını analiz et.
                Fotoğraftaki referans obje: "{ref_obj_pile}", gerçek boyutu yaklaşık {ref_size_pile} metre.
                Seçilen yığın geometrisi: {geometry}.

                Koordinat kuralları: Tüm koordinatlar 0 ile 1000 arasında normalize edilmiş [x, y] formatında olmalıdır (x=0 sol, x=1000 sağ, y=0 üst, y=1000 alt).

                Sadece aşağıdaki JSON formatında yanıt ver:
                {{
                    "referans_bulundu": true veya false,
                    "taban_genisligi_m": float,
                    "yukseklik_m": float,
                    "uzunluk_m": float,
                    "stockpile_poligon": [[x1, y1], [x2, y2], ...],
                    "referans_kutu": [x1, y1, x2, y2] veya [],
                    "degerlendirme": "Geometri ve perspektif kısıtları hakkında kısa teknik not (Türkçe, maksimum 3 cümle)"
                }}
                (Not: Koni seçiliyse uzunluk_m değerini taban_genisligi_m ile aynı ver. stockpile_poligon yığının dış sınırını çevreleyen 8-15 noktalı bir poligon olsun.)
                """
                try:
                    pdata, used_model_p = analyze_image_json(img_pile, prompt_pile)
                    st.session_state["pile_data"] = pdata
                    st.session_state["pile_model"] = used_model_p
                except Exception as e:
                    st.error(f"Hesaplama sırasında hata oluştu: {e}")

        if "pile_data" in st.session_state:
            pdata = st.session_state["pile_data"]
            st.caption(f"Kullanılan model: `{st.session_state.get('pile_model', '')}`")

            if not pdata.get("referans_bulundu", True):
                st.warning("Referans obje net tespit edilemedi. Boyut tahmininde sapma olabilir.")

            # İnteraktif Görselleştirme ve Çizim Kontrolleri
            draw_mode_p = st.radio(
                "Etkileşim Modu",
                list(MODE_MAP.keys()),
                horizontal=True,
                key="mode_pile",
            )
            c_op2, c_m2, c_r2 = st.columns([2, 1, 1])
            with c_op2:
                opacity_p = st.slider("Kırmızı Saydamlık", 0.0, 0.8, 0.35, 0.05, key="op_pile")
            with c_m2:
                show_m_p = st.checkbox("AI Yığın", value=True, key="sm_pile")
            with c_r2:
                show_r_p = st.checkbox("Referans", value=True, key="sr_pile")

            overlay_pile = build_interactive_overlay(
                img=img_pile,
                polygon_pts=pdata.get("stockpile_poligon", []),
                boulders=[],
                ref_box=pdata.get("referans_kutu", []),
                opacity=opacity_p,
                show_mask=show_m_p,
                show_boulders=False,
                show_ref=show_r_p,
                dragmode=MODE_MAP[draw_mode_p],
            )
            st.plotly_chart(overlay_pile, use_container_width=True, config=PLOTLY_CONFIG)

            D = float(pdata["taban_genisligi_m"])
            H = float(pdata["yukseklik_m"])
            L = float(pdata["uzunluk_m"])

            if "Koni" in geometry:
                r = D / 2.0
                volume = (1.0 / 3.0) * math.pi * (r ** 2) * H
            else:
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
