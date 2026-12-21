import io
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
    page_icon="📊",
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
        height=450,
        background_color="white",
        stopwords=stopwords_id,
        collocations=False,
        max_words=100,
    ).generate(combined)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(cloud, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# =========================================================
# HEADER + MODEL STATUS
# =========================================================
st.title("📊 OCTO Sentiment Analysis")
st.write(
    "Analisis sentimen ulasan pengguna OCTO Mobile menggunakan "
    "model Deep Learning IndoBERT yang telah melalui fine-tuning."
)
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


# =========================================================
# FITUR 1: PREDIKSI TEKS TUNGGAL + CONFIDENCE SCORE
# =========================================================
st.header("1. Analisis Satu Ulasan")
single_text = st.text_area(
    "Masukkan teks ulasan:",
    placeholder="Contoh: Aplikasi OCTO Mobile mudah digunakan dan transfernya cepat.",
    height=140,
    key="single_review",
)

if st.button("🔍 Analisis Sentimen", type="primary", use_container_width=True):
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


st.divider()


# =========================================================
# FITUR 2 + 3: BATCH PREDICTION, DOWNLOAD, DASHBOARD
# =========================================================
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

        if st.button("🚀 Proses Batch Prediction", type="primary", use_container_width=True):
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
        label="⬇️ Download Hasil Prediksi (CSV)",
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

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        pie_fig = px.pie(
            sentiment_counts,
            names="Sentimen",
            values="Jumlah",
            title="Proporsi Sentimen",
            color="Sentimen",
            color_discrete_map={"Positif": "#2EAD65", "Negatif": "#D9534F"},
        )
        st.plotly_chart(pie_fig, use_container_width=True)

    with chart_col2:
        bar_fig = px.bar(
            sentiment_counts,
            x="Sentimen",
            y="Jumlah",
            title="Jumlah Ulasan per Sentimen",
            color="Sentimen",
            color_discrete_map={"Positif": "#2EAD65", "Negatif": "#D9534F"},
            text="Jumlah",
        )
        st.plotly_chart(bar_fig, use_container_width=True)

    text_column = st.session_state.get("batch_text_column", "text")
    positive_texts = result_df.loc[
        result_df["sentiment"] == "Positif", text_column
    ].fillna("").astype(str).tolist()
    negative_texts = result_df.loc[
        result_df["sentiment"] == "Negatif", text_column
    ].fillna("").astype(str).tolist()

    st.subheader("WordCloud Ulasan Positif")
    render_wordcloud(positive_texts, "Kata yang sering muncul pada ulasan Positif")

    st.subheader("WordCloud Ulasan Negatif")
    render_wordcloud(negative_texts, "Kata yang sering muncul pada ulasan Negatif")


# =========================================================
# FOOTER
# =========================================================
st.divider()
st.caption(
    "OCTO Sentiment Analysis | Deep Learning - IndoBERT | "
    "Hasil prediksi merupakan bantuan analisis, bukan penilaian mutlak."
)
