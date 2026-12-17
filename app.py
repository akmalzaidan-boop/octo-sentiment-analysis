import re
from collections import Counter

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

st.set_page_config(page_title="OCTO Sentiment Analysis", page_icon="📊", layout="wide")

MODEL_NAME = "danzaiidann/octo-sentiment-model"
COLORS = {"Positif": "#10B981", "Negatif": "#F43F5E"}
STOPWORDS = set(
    "yang dan di ke dari ini itu untuk dengan saya aku nya ada juga sudah udah "
    "bisa jadi mau pada atau tapi karena kalau kalo saat lagi aja saja sih deh "
    "nih apk aplikasi octo mobile the".split()
)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.markdown("""
<style>
.hero {background:linear-gradient(120deg,#7A0C1E,#C8102E 60%,#F0525F);
       color:white; border-radius:20px; padding:26px 30px; margin-bottom:18px;}
.hero h1 {color:white; margin:0; padding:0;}
.bar {background:rgba(128,128,128,.2); border-radius:99px; height:18px;
      overflow:hidden; margin:4px 0 16px;}
.bar div {height:100%; border-radius:99px; transition:width .8s;}
</style>
<div class="hero"><h1>📊 OCTO Sentiment Analysis</h1>
Analisis sentimen ulasan pengguna OCTO Mobile dengan IndoBERT</div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.to(device).eval()
    return tokenizer, model


def predict(texts):
    """Mengembalikan peluang [negatif, positif] untuk setiap teks."""
    inputs = tokenizer(texts, return_tensors="pt", truncation=True,
                       max_length=128, padding=True).to(device)
    with torch.no_grad():
        return torch.softmax(model(**inputs).logits, dim=1).cpu().tolist()


def percent_bar(label, value):
    st.markdown(
        f'<b>{label}: {value:.2f}%</b><div class="bar">'
        f'<div style="width:{value}%;background:{COLORS[label]}"></div></div>',
        unsafe_allow_html=True,
    )


try:
    with st.spinner("Memuat model IndoBERT..."):
        tokenizer, model = load_model()
except Exception as e:
    st.error("Gagal memuat model. Periksa koneksi dan akses repository Hugging Face.")
    st.exception(e)
    st.stop()

tab_text, tab_csv = st.tabs(["✍️ Satu ulasan", "📁 Unggah CSV"])

# ---------- Satu ulasan ----------
with tab_text:
    text = st.text_area("Teks ulasan", height=140,
                        placeholder="Contoh: Aplikasi OCTO Mobile sangat mudah digunakan...")
    if st.button("🔍 Analisis Sentimen", type="primary"):
        if not text.strip():
            st.warning("Masukkan teks ulasan terlebih dahulu.")
        else:
            neg, pos = [p * 100 for p in predict([text])[0]]
            label = "Positif" if pos > neg else "Negatif"
            left, right = st.columns(2)
            with left:
                gauge = go.Figure(go.Indicator(
                    mode="gauge+number", value=max(pos, neg),
                    number={"suffix": "%", "valueformat": ".1f"},
                    title={"text": "😊 Positif" if label == "Positif" else "😞 Negatif"},
                    gauge={"axis": {"range": [0, 100]}, "bar": {"color": COLORS[label]}},
                ))
                gauge.update_layout(height=300, margin=dict(t=60, b=10))
                st.plotly_chart(gauge)
            with right:
                st.subheader("Persentase sentimen")
                percent_bar("Positif", pos)
                percent_bar("Negatif", neg)

# ---------- File CSV ----------
with tab_csv:
    st.download_button(
        "Unduh contoh CSV",
        'ulasan\n"Aplikasinya mudah digunakan dan cepat"\n"Sering gagal login, sangat mengecewakan"\n',
        "contoh_ulasan.csv", "text/csv",
    )
    file = st.file_uploader("Unggah file CSV berisi ulasan", type="csv")
    df = None
    if file:
        try:
            try:
                df = pd.read_csv(file, sep=None, engine="python", encoding="utf-8-sig")
            except UnicodeDecodeError:
                file.seek(0)
                df = pd.read_csv(file, sep=None, engine="python", encoding="latin-1")
        except Exception as e:
            st.error(f"File CSV tidak bisa dibaca: {e}")

    if df is not None:
        cols = list(df.columns)
        guesses = ["ulasan", "review", "content", "text", "teks", "komentar"]
        default = next((i for i, c in enumerate(cols) if c.lower().strip() in guesses), 0)
        column = st.selectbox("Kolom yang berisi ulasan", cols, index=default)
        key = (file.file_id, column)

        if st.button("🚀 Analisis semua ulasan", type="primary"):
            data = df.dropna(subset=[column]).copy()
            data = data[data[column].astype(str).str.strip() != ""]
            if data.empty:
                st.warning("Kolom ini tidak berisi teks. Pilih kolom lain.")
            else:
                texts = data[column].astype(str).tolist()
                progress = st.progress(0, text="Memulai analisis... 0%")
                probs = []
                for start in range(0, len(texts), 16):
                    probs += predict(texts[start:start + 16])
                    frac = len(probs) / len(texts)
                    progress.progress(
                        frac, text=f"Menganalisis {len(probs):,}/{len(texts):,} ulasan ({frac:.0%})")
                data["sentimen"] = ["Positif" if p[1] > p[0] else "Negatif" for p in probs]
                data["keyakinan"] = [round(max(p) * 100, 2) for p in probs]
                st.session_state["result"] = (key, data)

        # Hasil disimpan agar filter tidak mengulang prediksi
        if st.session_state.get("result", (None,))[0] == key:
            data = st.session_state["result"][1]
            total = len(data)
            n_pos = int((data["sentimen"] == "Positif").sum())
            pos_pct = n_pos / total * 100

            st.divider()
            c1, c2, c3 = st.columns(3)
            c1.metric("Total ulasan", f"{total:,}")
            c2.metric("😊 Positif", f"{n_pos:,}")
            c3.metric("😞 Negatif", f"{total - n_pos:,}")
            percent_bar("Positif", pos_pct)
            percent_bar("Negatif", 100 - pos_pct)

            left, right = st.columns(2)
            donut = px.pie(data, names="sentimen", hole=0.65, color="sentimen",
                           color_discrete_map=COLORS, title="Komposisi sentimen")
            donut.add_annotation(text=f"<b>{pos_pct:.1f}%</b><br>positif",
                                 showarrow=False, font_size=22)
            left.plotly_chart(donut)
            hist = px.histogram(data, x="keyakinan", color="sentimen", nbins=20,
                                color_discrete_map=COLORS, title="Sebaran keyakinan model",
                                labels={"keyakinan": "Keyakinan (%)"})
            hist.update_yaxes(title="Jumlah ulasan")
            right.plotly_chart(hist)

            st.subheader("Kata yang paling sering muncul")
            for col, name in zip(st.columns(2), COLORS):
                words = Counter(
                    w for t in data.loc[data["sentimen"] == name, column].astype(str)
                    for w in re.findall(r"[a-z]{3,}", t.lower()) if w not in STOPWORDS
                )
                if words:
                    top = pd.DataFrame(words.most_common(10), columns=["kata", "jumlah"])
                    fig = px.bar(top, x="jumlah", y="kata", orientation="h", title=name,
                                 color_discrete_sequence=[COLORS[name]])
                    fig.update_yaxes(categoryorder="total ascending", title=None)
                    col.plotly_chart(fig)
                else:
                    col.info(f"Tidak ada kata untuk sentimen {name.lower()}.")

            st.subheader("Detail hasil")
            chosen = st.radio("Tampilkan", ["Semua", "Positif", "Negatif"], horizontal=True)
            search = st.text_input("Cari kata dalam ulasan")
            view = data if chosen == "Semua" else data[data["sentimen"] == chosen]
            if search:
                view = view[view[column].astype(str).str.contains(search, case=False, regex=False)]
            st.dataframe(view, hide_index=True, column_config={
                "keyakinan": st.column_config.ProgressColumn(
                    "Keyakinan", min_value=0, max_value=100, format="%.1f%%")})
            st.download_button("Unduh hasil (CSV)", data.to_csv(index=False),
                               "hasil_sentimen.csv", "text/csv")

st.divider()
st.caption("OCTO Sentiment Analysis | Deep Learning - IndoBERT")
