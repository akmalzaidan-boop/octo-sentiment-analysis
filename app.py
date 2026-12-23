import io
import random
import re
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
from wordcloud import WordCloud
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# =========================================================
# KONFIGURASI
# =========================================================
st.set_page_config(
    page_title="OCTO Sentiment Analysis",
    page_icon="◐",
    layout="wide",
)

MODEL_NAME = "danzaiidann/octo-sentiment-model"
LABELS = {0: "Negatif", 1: "Positif"}
MAX_UPLOAD_ROWS = 5000
PREDICTION_BATCH_SIZE = 16

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# MEMUAT MODEL
# =========================================================
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


def predict_texts(texts, tokenizer, model, batch_size=PREDICTION_BATCH_SIZE):
    """Prediksi banyak teks dalam beberapa batch dan kembalikan label + probabilitas."""
    all_results = []

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start:start + batch_size]

        encoded = tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True,
        )
        encoded = {key: value.to(DEVICE) for key, value in encoded.items()}

        with torch.inference_mode():
            outputs = model(**encoded)
            probs = torch.softmax(outputs.logits, dim=1).cpu()

        for row in probs:
            negative_prob = float(row[0]) * 100
            positive_prob = float(row[1]) * 100
            prediction = int(torch.argmax(row).item())

            all_results.append({
                "sentiment": LABELS[prediction],
                "negative_probability": round(negative_prob, 2),
                "positive_probability": round(positive_prob, 2),
                "confidence": round(max(negative_prob, positive_prob), 2),
            })

    return all_results


def read_uploaded_file(uploaded_file):
    """Membaca CSV/Excel dengan error yang ramah pengguna."""
    suffix = uploaded_file.name.lower()

    try:
        if suffix.endswith(".csv"):
            try:
                return pd.read_csv(uploaded_file, encoding="utf-8-sig")
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                return pd.read_csv(uploaded_file, encoding="latin-1")
        elif suffix.endswith(".xlsx") or suffix.endswith(".xls"):
            return pd.read_excel(uploaded_file)
        else:
            raise ValueError("Format file tidak didukung. Unggah CSV atau Excel.")
    except Exception as exc:
        raise ValueError(
            "File tidak dapat dibaca. Pastikan file CSV/Excel tidak rusak "
            "dan memiliki header kolom."
        ) from exc


def clean_text_series(series):
    """Konversi isi kolom ke teks dan tandai baris kosong."""
    values = series.fillna("").astype(str).str.strip()
    invalid = values.eq("") | values.str.lower().isin(["nan", "none"])
    return values, invalid


def render_wordcloud(texts, title):
    combined = " ".join(texts).strip()
    if not combined:
        st.info(f"Tidak ada teks untuk WordCloud {title.lower()}.")
        return

    stopwords_id = {
        "yang", "dan", "di", "ke", "dari", "ini", "itu", "saya", "aku",
        "kamu", "anda", "nya", "untuk", "dengan", "pada", "ada", "jadi",
        "karena", "sudah", "lebih", "sangat", "banget", "aja", "juga",
        "tapi", "tidak", "gak", "nggak", "bisa", "dalam", "aplikasi",
        "octo", "mobile", "bank", "mandiri", "sering", "masih",
    }

    cloud = WordCloud(
        width=900,
        height=650,
        mode="RGBA",
        background_color=None,
        color_func=lambda *a, random_state=None, **k: "hsl(%d, %d%%, %d%%)" % (
            162 if "Positif" in title else 354, 68,
            (random_state or random).randint(24, 52)),
        prefer_horizontal=1.0,
        margin=8,
        relative_scaling=0.4,
        stopwords=stopwords_id,
        collocations=False,
        max_words=60,
    ).generate(combined)

    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.imshow(cloud, interpolation="bilinear")
    ax.axis("off")
    fig.patch.set_alpha(0)
    fig.tight_layout(pad=0)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# =========================================================
# TAMPILAN (CSS)
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Manrope:wght@400;500;600;700&display=swap');
body { background: #F5F6FA; }
.stApp { background: transparent; color: #0E1330; color-scheme: light; z-index: 1; }
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, .stApp button, .stApp textarea {
    font-family: 'Manrope', sans-serif;
}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, .stApp [data-testid="stMetricValue"] { color: #0E1330; }
.stApp h2 { font-size: 1.6rem; font-weight: 600; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1080px; padding: 3.5rem 2rem; }

/* Tab geser */
.stApp [role="tablist"] { gap: .4rem; padding: .4rem; background: rgba(255,255,255,.75); border: 1px solid #E2E5F1; border-radius: 999px; }
.stApp [role="tab"] { flex: 1; justify-content: center; height: 2.8rem; border-radius: 999px; transition: background .4s, box-shadow .4s; }
.stApp [role="tab"][aria-selected="true"] { background: linear-gradient(100deg, #0B1250, #2B45D6); box-shadow: 0 10px 22px -12px #1E2F9E; }
.stApp [role="tab"] p { font-weight: 600; transition: color .4s; }
.stApp [role="tab"][aria-selected="true"] p { color: #fff; }
.stApp [role="tablist"] ~ div:not([role="tabpanel"]), .stApp [data-baseweb="tab-highlight"], .stApp [data-baseweb="tab-border"] { display: none; }
.stApp [role="tabpanel"] {
    margin-top: 1rem; padding: 1.8rem 2rem; background: rgba(255,255,255,.82); border: 1px solid #E2E5F1;
    border-radius: 28px; box-shadow: 0 30px 70px -45px rgba(30,47,158,.55);
    animation: masuk .6s cubic-bezier(.16,1,.3,1);
}

/* Input, tombol, kartu */
.stApp [data-testid="stTextArea"] div { background: transparent; border-color: transparent; }
.stApp textarea { background: #F7F8FD; color: #0E1330; caret-color: #1E2F9E; line-height: 1.7; border: 1px solid #CDD3EA; border-radius: 16px; transition: box-shadow .3s, border-color .3s; }
.stApp textarea:focus { border-color: #2B45D6; box-shadow: 0 0 0 4px rgba(43,69,214,.14); }
.stApp textarea::placeholder { color: #8A90AB; }
.stApp [data-testid="stSelectbox"] div { background-color: #F7F8FD; color: #0E1330; }
.stApp button[data-testid="stBaseButton-primary"], .stApp button[data-testid="stBaseButton-secondary"] { border-radius: 999px; min-height: 3rem; transition: transform .3s, box-shadow .3s; }
.stApp button[data-testid="stBaseButton-primary"] { background: linear-gradient(100deg, #0B1250, #2B45D6); border: 0; }
.stApp button[data-testid="stBaseButton-primary"] p { color: #fff; font-weight: 600; }
.stApp button[data-testid="stBaseButton-secondary"] { background: #fff; color: #0E1330; border: 1px solid #CDD3EA; }
.stApp button[data-testid^="stBaseButton"]:hover { transform: translateY(-2px); box-shadow: 0 14px 28px -16px #1E2F9E; }
.stApp button:focus-visible, .stApp [role="tab"]:focus-visible { outline: 3px solid #5C7CFF; outline-offset: 2px; }
.stApp [data-testid="stFileUploaderDropzone"] { background: #F7F8FD; color: #0E1330; border: 2px dashed #8C9BDB; border-radius: 20px; }
div[data-testid="stMetric"] { background: #fff; border: 1px solid #E2E5F1; border-radius: 20px; padding: 1.1rem 1.3rem; }
div[data-testid="stAlert"] > div { border-radius: 16px; }
.stApp hr { border-color: #E2E5F1; }
#octo-bg { position: fixed; inset: 0; width: 100vw; height: 100vh; pointer-events: none; z-index: 0; }
.hero { position: relative; overflow: hidden; isolation: isolate; min-height: 430px; border-radius: 28px; background: #05071C; padding: 1.5rem 2.5rem 2.2rem; display: flex; flex-direction: column; justify-content: space-between; animation: masuk .8s cubic-bezier(.16,1,.3,1); }
.cahaya { position: absolute; inset: -40%; z-index: -1; filter: blur(55px);
    background: conic-gradient(from 200deg at 55% 60%, transparent 0 12%, #1B2FBF 28%, #3E7BFF 38%, #7FE3FF 43%, #B9A4FF 48%, #1B2FBF 60%, transparent 78%);
    animation: alir 11s ease-in-out infinite alternate; }
.kata { font: 700 clamp(5rem, 17vw, 12rem)/1 'Manrope', sans-serif; letter-spacing: -.07em; color: #fff; }
.stApp .hero h1 { color: #fff; font-size: 2rem; font-weight: 600; padding: 0 0 .4rem; }
.stApp .hero p { color: #D5DCFF; max-width: 34rem; line-height: 1.7; margin: 0; }
.stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin: 1rem 0; }
.stats div { background: #fff; border: 1px solid #E2E5F1; border-radius: 20px; padding: 1.3rem 1.5rem; transition: transform .4s, box-shadow .4s; }
.stats div:hover { transform: translateY(-5px); box-shadow: 0 20px 36px -24px #1E2F9E; }
.stats b { display: block; font-size: 2.4rem; font-weight: 500; letter-spacing: -.04em; color: #0E1330; }
.stats span { font-size: .85rem; color: #565D7C; }
.stApp .react-aria-SelectionIndicator { display: none; }
@keyframes alir { from { transform: rotate(-14deg) scale(1); } to { transform: rotate(18deg) scale(1.15); } }
@media (max-width: 640px) { .stats { grid-template-columns: 1fr; } .hero { padding: 1.2rem; min-height: 360px; } }
@keyframes masuk { from { opacity: 0; transform: translateY(18px); } }
@media (max-width: 640px) { .stApp [role="tabpanel"] { padding: 1.2rem 1rem; } }
@media (prefers-reduced-motion: reduce) { .stApp *, .cahaya { animation: none !important; transition: none !important; } }
.stApp h1, .stApp h2, .stApp h3, .stApp .stats b { font-family: 'Instrument Serif', Georgia, serif; font-weight: 400; letter-spacing: 0; }
.stApp h2 { font-size: 2.3rem; }
.stApp .hero h1 { font-size: 3rem; font-weight: 400; }
.stApp .kata { font-family: 'Instrument Serif', Georgia, serif; font-weight: 400; letter-spacing: -.02em; }
.stApp .stats b { font-size: 3rem; }
.stApp [data-reveal] { transition: opacity .9s cubic-bezier(.16,1,.3,1), transform .9s cubic-bezier(.16,1,.3,1), box-shadow .4s; }
.stApp [data-reveal="out"] { opacity: 0; transform: translateY(44px) scale(.97); }
.stApp [data-reveal="in"] { opacity: 1; transform: none; }
.stApp .stats div[data-reveal="in"]:hover { transform: translateY(-5px); transition-delay: 0s !important; }
/* Loading bar dan spinner */
.stApp [data-testid="stProgressBarTrack"] { height: 16px; border-radius: 999px; background: #E2E5F1; overflow: hidden; }
.stApp [data-testid="stProgressBarTrack"] > div {
    height: 100%; border-radius: 999px; transition: transform .8s cubic-bezier(.16,1,.3,1);
    background: repeating-linear-gradient(90deg, #2B45D6 0, #5C7CFF 60px, #5FD6F5 120px, #9D8CFF 180px, #2B45D6 240px);
    background-size: 240px 100%; animation: aliran 1.4s linear infinite;
}
.stApp [data-testid="stSpinner"] {
    padding: 1rem 1.3rem; background: #fff; border: 1px solid #E2E5F1; border-radius: 18px;
    animation: denyut 1.8s ease-in-out infinite;
}
.stApp [data-testid="stSpinnerIcon"] {
    width: 1.8rem; height: 1.8rem; border: 0; border-radius: 50%;
    background: conic-gradient(transparent 8%, #5FD6F5, #5C7CFF, #2B45D6);
    -webkit-mask: radial-gradient(farthest-side, transparent 62%, #000 65%);
    mask: radial-gradient(farthest-side, transparent 62%, #000 65%);
    animation: putar .9s linear infinite;
}
.stApp [data-testid="stSpinnerIcon"] * { display: none; }
@keyframes aliran { to { background-position: 240px 0; } }
@keyframes putar { to { transform: rotate(360deg); } }
@keyframes denyut { 50% { box-shadow: 0 12px 34px -14px rgba(43,69,214,.55); } }
@media (prefers-reduced-motion: reduce) {
    .stApp [data-testid="stProgressBarTrack"] > div, .stApp [data-testid="stSpinner"] { animation: none; }
}
.stApp [data-testid="stPlotlyChart"], .stApp [data-testid="stImage"] {
    background: #fff; border: 1px solid #E2E5F1; border-radius: 22px; padding: .6rem; overflow: hidden;
}
</style>
""", unsafe_allow_html=True)


# Animasi latar dan scroll (JavaScript)
JS_ANIMASI = """
<script>
(() => {
  if (window.__octo) return;
  window.__octo = true;
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const c = document.createElement('canvas');
  c.id = 'octo-bg';
  document.body.prepend(c);
  const g = c.getContext('2d');
  let w, h, mx = 0, tx = 0, sy = 0;
  const size = () => {
    const d = Math.min(devicePixelRatio || 1, 2);
    w = innerWidth; h = innerHeight;
    c.width = w * d; c.height = h * d;
    g.setTransform(d, 0, 0, d, 0, 0);
  };
  size();
  addEventListener('resize', () => { size(); if (calm) draw(0); });
  addEventListener('pointermove', e => tx = e.clientX / w - .5);
  document.addEventListener('scroll', e => sy = e.target.scrollTop || 0, true);
  const waves = [[.30, '63,108,255'], [.58, '34,170,220'], [.84, '125,92,255']];
  function draw(ms) {
    const t = ms / 1000;
    mx += (tx - mx) * .03;
    g.clearRect(0, 0, w, h);
    waves.forEach(([base, rgb], n) => {
      for (let i = 0; i < 16; i++) {
        g.beginPath();
        for (let x = 0; x <= w + 20; x += 20) {
          const y = h * base + i * 9 - sy * .04 * (n + 1)
            + Math.sin(x * .0038 + t * .45 + i * .17 + n * 2) * (55 + 25 * Math.sin(t * .2 + n))
            + Math.sin(x * .0017 - t * .28 + i * .05) * 60 + mx * 40;
          x ? g.lineTo(x, y) : g.moveTo(x, y);
        }
        g.strokeStyle = 'rgba(' + rgb + ',' + (.30 - i * .016) + ')';
        g.lineWidth = 1.2;
        g.stroke();
      }
    });
    if (!calm) requestAnimationFrame(draw);
  }
  draw(0);
  if (calm) return;
  const io = new IntersectionObserver(list => list.forEach(e => {
    e.target.dataset.reveal = e.isIntersecting ? 'in' : 'out';
  }), {rootMargin: '0px 0px -40px 0px'});
  const seen = new WeakSet();
  const scan = () => document.querySelectorAll('.stElementContainer, .stats > div').forEach(el => {
    if (seen.has(el)) return;
    seen.add(el);
    if (el.parentElement.classList.contains('stats'))
      el.style.transitionDelay = [...el.parentElement.children].indexOf(el) * .14 + 's';
    io.observe(el);
  });
  scan();
  new MutationObserver(scan).observe(document.body, {childList: true, subtree: true});
})();
</script>
"""
try:
    st.html(JS_ANIMASI, unsafe_allow_javascript=True)
except TypeError:
    pass  # Streamlit versi lama: tampil tanpa animasi



# =========================================================
# HEADER + MODEL STATUS
# =========================================================
st.markdown("""
<div class="hero">
  <div class="cahaya"></div>
  <div class="kata">OCTO</div>
  <div class="judul"><h1>Sentiment Analysis</h1>
  <p>Analisis sentimen ulasan pengguna OCTO Mobile menggunakan model Deep Learning IndoBERT yang telah melalui fine-tuning.</p>
    <p style="text-align: right; max-width: 100%; width: 100%;">by RAPID</p>
  </div>
    
</div>
<div class="stats">
  <div><b>94,85%</b><span>Akurasi pada data uji</span></div>
  <div><b>94,84%</b><span>F1-score (weighted)</span></div>
  <div><b>5.743</b><span>Ulasan data uji</span></div>
</div>
""", unsafe_allow_html=True)
st.caption(f"Perangkat inferensi: {'GPU (CUDA)' if torch.cuda.is_available() else 'CPU'}")

try:
    with st.spinner("Memuat model IndoBERT dari Hugging Face..."):
        tokenizer, model = load_model()
    st.success("Model IndoBERT berhasil dimuat.")
except Exception as exc:
    st.error(
        "Model gagal dimuat. Periksa koneksi internet dan akses repository "
        "Hugging Face dan pastikan repository model tersedia."
    )
    st.exception(exc)
    st.stop()


tab_single, tab_batch = st.tabs(["Satu Ulasan", "Upload File"])


# =========================================================
# FITUR 1: PREDIKSI TEKS TUNGGAL + CONFIDENCE SCORE
# =========================================================
with tab_single:
    st.header("1. Analisis Satu Ulasan")
    single_text = st.text_area(
        "Masukkan teks ulasan:",
        placeholder="Contoh: Aplikasi OCTO Mobile mudah digunakan dan transfernya cepat.",
        height=140,
        key="single_review",
    )

    if st.button("Analisis Sentimen", type="primary", use_container_width=True):
        if not single_text.strip():
            st.warning("Teks ulasan tidak boleh kosong. Silakan masukkan ulasan.")
        else:
            with st.spinner("Menganalisis teks..."):
                result = predict_texts([single_text.strip()], tokenizer, model)[0]

            st.subheader("Hasil Prediksi")
            if result["sentiment"] == "Positif":
                st.success(f"Sentimen: **{result['sentiment']}**")
            else:
                st.error(f"Sentimen: **{result['sentiment']}**")

            st.metric("Confidence Score (kelas prediksi)", f"{result['confidence']:.2f}%")

            col_neg, col_pos = st.columns(2)
            with col_neg:
                st.write(f"**Probabilitas Negatif: {result['negative_probability']:.2f}%**")
                st.progress(result["negative_probability"] / 100)
            with col_pos:
                st.write(f"**Probabilitas Positif: {result['positive_probability']:.2f}%**")
                st.progress(result["positive_probability"] / 100)

            st.caption(
                "Probabilitas merupakan keluaran model dan bukan jaminan bahwa "
                "prediksi pasti benar."
            )


# =========================================================
# FITUR 2 + 3: BATCH PREDICTION, DOWNLOAD, DASHBOARD
# =========================================================
with tab_batch:
    st.header("2. Batch Prediction (Upload File)")
    st.write(
        "Unggah file CSV atau Excel yang berisi kumpulan ulasan. "
        "File harus memiliki satu kolom yang berisi teks ulasan."
    )

    uploaded_file = st.file_uploader(
        "Pilih file ulasan",
        type=["csv", "xlsx", "xls"],
        help="Format yang didukung: CSV, XLSX, XLS.",
        key="batch_upload",
    )

    if uploaded_file is not None:
        try:
            input_df = read_uploaded_file(uploaded_file)

            if input_df.empty:
                st.error("File tidak memiliki baris data.")
                st.stop()

            st.write("**Preview data yang diunggah**")
            st.dataframe(input_df.head(10), use_container_width=True)

            if len(input_df) > MAX_UPLOAD_ROWS:
                st.warning(
                    f"File berisi {len(input_df)} baris. Untuk menjaga kestabilan demo, "
                    f"maksimal {MAX_UPLOAD_ROWS} baris per proses."
                )
                st.stop()

            possible_text_columns = [
                col for col in input_df.columns
                if str(col).strip().lower() in {
                    "text", "review", "ulasan", "review_text", "content", "komentar"
                }
            ]

            if not input_df.columns.tolist():
                st.error("File tidak memiliki header kolom.")
                st.stop()

            default_column_index = (
                input_df.columns.get_loc(possible_text_columns[0])
                if possible_text_columns else 0
            )
            selected_column = st.selectbox(
                "Pilih kolom yang berisi teks ulasan:",
                options=list(input_df.columns),
                index=default_column_index,
            )

            text_values, invalid_rows = clean_text_series(input_df[selected_column])
            valid_indices = input_df.index[~invalid_rows].tolist()

            if invalid_rows.any():
                st.warning(
                    f"{int(invalid_rows.sum())} baris dengan teks kosong akan dilewati "
                    "dan tidak ikut diprediksi."
                )

            if len(valid_indices) == 0:
                st.error("Tidak ditemukan teks ulasan yang valid di kolom terpilih.")
                st.stop()

            st.info(f"Jumlah ulasan valid yang akan dianalisis: {len(valid_indices)}")

            if st.button("Proses Batch Prediction", type="primary", use_container_width=True):
                texts_to_predict = text_values.loc[valid_indices].tolist()

                progress = st.progress(0)
                status = st.empty()
                results = []

                # Prediksi dilakukan per batch agar lebih hemat memori.
                total = len(texts_to_predict)
                for start in range(0, total, PREDICTION_BATCH_SIZE):
                    batch = texts_to_predict[start:start + PREDICTION_BATCH_SIZE]
                    batch_results = predict_texts(batch, tokenizer, model)
                    results.extend(batch_results)
                    progress.progress(min((start + len(batch)) / total, 1.0))
                    status.text(f"Memproses {min(start + len(batch), total)} dari {total} ulasan...")

                result_df = input_df.loc[valid_indices].copy()
                result_df["sentiment"] = [item["sentiment"] for item in results]
                result_df["negative_probability"] = [
                    item["negative_probability"] for item in results
                ]
                result_df["positive_probability"] = [
                    item["positive_probability"] for item in results
                ]
                result_df["confidence"] = [item["confidence"] for item in results]

                st.session_state["batch_result_df"] = result_df
                st.session_state["batch_text_column"] = selected_column
                status.success("Batch prediction selesai!")

        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error("Terjadi kesalahan saat membaca file atau memproses batch prediction.")
            st.exception(exc)


    # Tampilkan hasil tersimpan selama session berlangsung
    if "batch_result_df" in st.session_state:
        result_df = st.session_state["batch_result_df"]

        st.divider()
        st.header("3. Hasil Batch Prediction")
        st.dataframe(result_df, use_container_width=True, height=350)

        csv_bytes = result_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="Download Hasil Prediksi (CSV)",
            data=csv_bytes,
            file_name="hasil_analisis_sentimen_octo.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.divider()
        st.subheader("Dashboard Visualisasi Otomatis")

        sentiment_counts = (
            result_df["sentiment"]
            .value_counts()
            .reindex(["Positif", "Negatif"], fill_value=0)
            .rename_axis("Sentimen")
            .reset_index(name="Jumlah")
        )

        metric_cols = st.columns(3)
        metric_cols[0].metric("Total Ulasan", len(result_df))
        metric_cols[1].metric("Ulasan Positif", int((result_df["sentiment"] == "Positif").sum()))
        metric_cols[2].metric("Ulasan Negatif", int((result_df["sentiment"] == "Negatif").sum()))

        warna = {"Positif": "#12B886", "Negatif": "#F0616D"}
        gaya = dict(
            height=340, showlegend=False, margin=dict(l=20, r=30, t=60, b=20),
            paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
            font=dict(family="Manrope, sans-serif", color="#0E1330", size=14),
        )

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            pie_fig = px.pie(
                sentiment_counts, names="Sentimen", values="Jumlah", hole=0.72,
                title="Proporsi Sentimen", color="Sentimen", color_discrete_map=warna,
            )
            pie_fig.update_traces(
                textinfo="label+percent", textposition="outside", sort=False,
                marker=dict(line=dict(color="#FFFFFF", width=4)),
            )
            pie_fig.add_annotation(
                text=f"<b>{len(result_df)}</b><br>ulasan", x=0.5, y=0.5,
                showarrow=False, font=dict(size=22),
            )
            pie_fig.update_layout(**gaya)
            st.plotly_chart(pie_fig, use_container_width=True, theme=None,
                            config={"displayModeBar": False})

        with chart_col2:
            bar_fig = px.bar(
                sentiment_counts, x="Jumlah", y="Sentimen", orientation="h",
                title="Jumlah Ulasan per Sentimen", color="Sentimen",
                color_discrete_map=warna, text="Jumlah",
            )
            bar_fig.update_traces(marker_cornerradius=14, textposition="inside",
                                  textfont=dict(color="#FFFFFF", size=18))
            bar_fig.update_layout(**gaya, bargap=0.4)
            bar_fig.update_xaxes(visible=False)
            bar_fig.update_yaxes(title=None)
            st.plotly_chart(bar_fig, use_container_width=True, theme=None,
                            config={"displayModeBar": False})

        text_column = st.session_state.get("batch_text_column", "text")
        positive_texts = result_df.loc[
            result_df["sentiment"] == "Positif", text_column
        ].fillna("").astype(str).tolist()
        negative_texts = result_df.loc[
            result_df["sentiment"] == "Negatif", text_column
        ].fillna("").astype(str).tolist()

        cloud_col1, cloud_col2 = st.columns(2)
        with cloud_col1:
            st.subheader("Kata pada ulasan positif")
            render_wordcloud(positive_texts, "Kata yang sering muncul pada ulasan Positif")
        with cloud_col2:
            st.subheader("Kata pada ulasan negatif")
            render_wordcloud(negative_texts, "Kata yang sering muncul pada ulasan Negatif")


# =========================================================
# FOOTER
# =========================================================
st.divider()
st.caption(
    "OCTO Sentiment Analysis | Deep Learning - IndoBERT | "
    "Hasil prediksi merupakan bantuan analisis, bukan penilaian mutlak."
)
