
import streamlit as st
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# =====================================
# KONFIGURASI WEBSITE
# =====================================

st.set_page_config(
    page_title="OCTO Sentiment Analysis",
    page_icon="📊",
    layout="centered"
)

MODEL_NAME = "danzaiidann/octo-sentiment-model"

# =====================================
# MEMUAT MODEL INDO BERT
# =====================================

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME
    )

    model.eval()

    return tokenizer, model


# =====================================
# MENENTUKAN DEVICE
# =====================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =====================================
# HEADER WEBSITE
# =====================================

st.title("📊 OCTO Sentiment Analysis")

st.write(
    "Sistem analisis sentimen ulasan pengguna "
    "OCTO Mobile menggunakan model Deep Learning IndoBERT."
)

st.divider()


# =====================================
# MEMUAT MODEL
# =====================================

try:

    with st.spinner("Memuat model IndoBERT..."):

        tokenizer, model = load_model()

        model.to(device)

    st.success("Model IndoBERT berhasil dimuat!")

except Exception as e:

    st.error(
        "Gagal memuat model. "
        "Periksa koneksi internet dan akses repository Hugging Face."
    )

    st.exception(e)

    st.stop()


# =====================================
# INPUT TEKS
# =====================================

st.subheader("Masukkan Ulasan Pengguna")

text = st.text_area(
    "Teks ulasan:",
    placeholder="Contoh: Aplikasi OCTO Mobile sangat mudah digunakan...",
    height=150
)


# =====================================
# PROSES PREDIKSI
# =====================================

if st.button(
    "🔍 Analisis Sentimen",
    use_container_width=True
):

    if not text.strip():

        st.warning("Silakan masukkan teks ulasan terlebih dahulu.")

    else:

        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )

            confidence, prediction = torch.max(
                probabilities,
                dim=1
            )

        prediction = prediction.item()
        confidence = confidence.item() * 100

        # Menentukan label
        labels = {
            0: "Negatif",
            1: "Positif"
        }

        result = labels[prediction]

        st.divider()

        st.subheader("Hasil Analisis")

        if prediction == 1:

            st.success(
                f"Sentimen: {result}"
            )

        else:

            st.error(
                f"Sentimen: {result}"
            )

        st.metric(
            "Tingkat Keyakinan Model",
            f"{confidence:.2f}%"
        )

        st.progress(confidence / 100)

        st.caption(
            "Prediksi dihasilkan oleh model IndoBERT "
            "yang telah melalui proses fine-tuning."
        )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "OCTO Sentiment Analysis | "
    "Deep Learning - IndoBERT"
)
