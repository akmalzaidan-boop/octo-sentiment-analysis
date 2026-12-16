
# 📊 OCTO Mobile Sentiment Analysis

<p align="center">
  <b>Analisis Sentimen Ulasan Pengguna OCTO Mobile Menggunakan IndoBERT</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" />
  <img src="https://img.shields.io/badge/Deep%20Learning-IndoBERT-orange" />
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/Model-Hugging%20Face-yellow?logo=huggingface" />
</p>

<p align="center">
  <a href="https://huggingface.co/danzaiidann/octo-sentiment-model">🤗 Model Hugging Face</a>
  ·
  <a href="https://github.com/akmalzaidan-boop/octo-sentiment-analysis">📁 GitHub Repository</a>
</p>

---

## 📌 Tentang Proyek

**OCTO Mobile Sentiment Analysis** merupakan proyek analisis sentimen berbasis Natural Language Processing (NLP) yang bertujuan untuk mengklasifikasikan ulasan pengguna aplikasi perbankan OCTO Mobile ke dalam dua kategori sentimen, yaitu **Positif** dan **Negatif**.

Proyek ini menggunakan model **IndoBERT (Indonesian Bidirectional Encoder Representations from Transformers)** yang telah melalui proses *fine-tuning* menggunakan dataset ulasan berbahasa Indonesia.

Model yang telah dilatih kemudian diintegrasikan ke dalam aplikasi berbasis web menggunakan Streamlit. Pengguna dapat memasukkan teks ulasan dan mendapatkan hasil klasifikasi sentimen beserta tingkat keyakinan (*confidence score*) dari model.

### 🎯 Tujuan Proyek

- Menganalisis sentimen pengguna terhadap aplikasi OCTO Mobile.
- Mengidentifikasi ulasan dengan sentimen positif dan negatif.
- Menerapkan teknologi NLP dan Deep Learning untuk pemrosesan teks bahasa Indonesia.
- Mengembangkan aplikasi analisis sentimen yang interaktif dan mudah digunakan.

---

## ✨ Fitur Utama

| Fitur | Deskripsi |
|---|---|
| Analisis Sentimen | Mengklasifikasikan ulasan menjadi Positif atau Negatif. |
| IndoBERT | Menggunakan model bahasa yang telah dilatih untuk memahami teks bahasa Indonesia. |
| Confidence Score | Menampilkan tingkat keyakinan model terhadap hasil prediksi. |
| Antarmuka Interaktif | Menggunakan Streamlit untuk menyediakan tampilan aplikasi berbasis web. |
| Integrasi Hugging Face | Mengunduh model hasil fine-tuning secara otomatis dari Hugging Face Hub. |
| GPU Acceleration | Mendukung penggunaan GPU CUDA apabila tersedia dan kompatibel. |

---

## 🧠 Informasi Model

Model yang digunakan merupakan IndoBERT yang telah melalui proses *fine-tuning* untuk kebutuhan klasifikasi sentimen ulasan OCTO Mobile.

### Detail Model

| Komponen | Keterangan |
|---|---|
| Base Model | `indobenchmark/indobert-base-p1` |
| Arsitektur | IndoBERT / BERT |
| Jenis Tugas | Binary Sentiment Classification |
| Kelas Sentimen | Negatif (0), Positif (1) |
| Maximum Sequence Length | 128 token |
| Training Epochs | 3 |
| Learning Rate | 2e-5 |
| Batch Size | 16 |
| Optimizer | AdamW |
| Framework | PyTorch |
| Model Hosting | Hugging Face Hub |

### Model Hasil Fine-Tuning

Model yang telah dilatih dapat diakses melalui Hugging Face:

**[danzaiidann/octo-sentiment-model](https://huggingface.co/danzaiidann/octo-sentiment-model)**

---

## 📈 Evaluasi Model

Model dievaluasi menggunakan dataset pengujian terpisah yang tidak digunakan dalam proses pelatihan maupun validasi.

### Hasil Evaluasi

| Metrik | Hasil |
|---|---:|
| Accuracy | **94.85%** |
| Precision (Weighted) | **94.84%** |
| Recall (Weighted) | **94.85%** |
| F1-Score (Weighted) | **94.84%** |
| Test Loss | 0.1626 |

### Classification Report

| Kelas | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Negatif | 93.28% | 96.66% | 94.94% |
| Positif | 96.53% | 93.03% | 94.75% |

### Confusion Matrix

| Aktual / Prediksi | Negatif | Positif |
|---|---:|---:|
| Negatif | 2.776 | 96 |
| Positif | 200 | 2.671 |

Berdasarkan hasil evaluasi, model memperoleh akurasi sebesar **94.85%** pada dataset pengujian.

---

## ⚙️ Arsitektur Sistem

Alur kerja aplikasi analisis sentimen dapat digambarkan sebagai berikut:

```text
              PENGGUNA
                  |
                  v
          Input Teks Ulasan
                  |
                  v
        Antarmuka Streamlit
                  |
                  v
           Tokenisasi Teks
            (IndoBERT)
                  |
                  v
          Model IndoBERT
         (Fine-Tuned Model)
                  |
                  v
          Softmax Probability
                  |
                  v
          Prediksi Sentimen
                  |
             +----+----+
             |         |
             v         v
          Positif   Negatif
             |         |
             +----+----+
                  |
                  v
          Confidence Score
                  |
                  v
            Hasil Analisis
```

---

## 🛠️ Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman utama. |
| PyTorch | Framework Deep Learning untuk menjalankan model. |
| Hugging Face Transformers | Memuat tokenizer dan model IndoBERT. |
| IndoBERT | Model bahasa untuk memahami teks bahasa Indonesia. |
| Streamlit | Framework untuk membangun aplikasi web interaktif. |
| Hugging Face Hub | Menyimpan dan menyediakan model hasil fine-tuning. |
| Google Colab | Lingkungan pelatihan model. |
| Pandas | Pengolahan dataset. |
| Scikit-learn | Pembagian dataset dan evaluasi model. |
| Git & GitHub | Pengelolaan kode sumber proyek. |

---

## 📂 Struktur Proyek

```text
octo-sentiment-analysis/
│
├── app.py
│   └── Program utama aplikasi Streamlit.
│
├── requirements.txt
│   └── Daftar dependensi Python.
│
└── README.md
    └── Dokumentasi proyek.
```

---

## 🚀 Instalasi dan Menjalankan Secara Lokal

Ikuti panduan berikut untuk menjalankan aplikasi OCTO Mobile Sentiment Analysis di komputer masing-masing.

### 1. Persiapan Lingkungan

Pastikan perangkat sudah memiliki:

- Python versi 3.10 atau lebih baru.
- Git.
- Koneksi internet.
- Terminal atau Command Prompt.

**Periksa instalasi Python:**

```bash
python --version
```

**Periksa instalasi Git:**

```bash
git --version
```

Jika kedua perintah berhasil menampilkan versi, lanjutkan ke tahap berikutnya.

### 2. Clone Repository

Buka terminal atau Command Prompt, kemudian jalankan:

```bash
git clone https://github.com/akmalzaidan-boop/octo-sentiment-analysis.git
```

Setelah proses cloning selesai, masuk ke direktori proyek:

```bash
cd octo-sentiment-analysis
```

### 3. Membuat Virtual Environment

Virtual environment digunakan untuk memisahkan library proyek dari instalasi Python lainnya.

**Untuk Windows:**

Buat virtual environment:

```bash
python -m venv venv
```

Aktifkan virtual environment:

```bash
venv\Scripts\activate
```

Jika berhasil, akan muncul tulisan `(venv)` pada awal baris terminal.

**Untuk Linux / macOS:**

Buat virtual environment:

```bash
python3 -m venv venv
```

Aktifkan:

```bash
source venv/bin/activate
```

### 4. Memperbarui pip

Setelah virtual environment aktif, perbarui pip menggunakan perintah:

```bash
python -m pip install --upgrade pip
```

Tunggu hingga proses pembaruan selesai.

### 5. Menginstal Dependensi

Pastikan terminal masih berada di direktori proyek dan virtual environment sudah aktif.

Jalankan perintah berikut:

```bash
pip install -r requirements.txt
```

Perintah tersebut akan menginstal seluruh library yang dibutuhkan aplikasi berdasarkan file `requirements.txt`.

Daftar dependensi:

| Library | Fungsi |
|---|---|
| Streamlit | Menjalankan aplikasi web. |
| PyTorch | Menjalankan model Deep Learning. |
| Transformers | Memuat model dan tokenizer IndoBERT. |
| Hugging Face Hub | Mengakses model dari Hugging Face. |
| Safetensors | Membaca bobot model. |

**Catatan:**

- Proses instalasi PyTorch membutuhkan ruang penyimpanan yang cukup besar.
- Pastikan koneksi internet stabil.
- Instalasi standar dapat menjalankan aplikasi menggunakan CPU.
- Jika ingin menggunakan GPU NVIDIA, pastikan instalasi PyTorch mendukung CUDA yang sesuai dengan driver perangkat.

### 6. Menjalankan Aplikasi

Setelah seluruh dependensi berhasil diinstal, jalankan aplikasi menggunakan perintah:

```bash
streamlit run app.py
```

Tunggu hingga Streamlit selesai menjalankan aplikasi.

Jika berhasil, terminal akan menampilkan alamat lokal seperti berikut:

```text
Local URL: http://localhost:8501
```

Buka browser seperti Google Chrome, Microsoft Edge, atau Mozilla Firefox.

Kemudian akses alamat:

**http://localhost:8501**

Aplikasi OCTO Mobile Sentiment Analysis sekarang sudah dapat digunakan.

### 7. Menggunakan Aplikasi

Setelah aplikasi terbuka, ikuti langkah berikut:

1. Tunggu hingga model IndoBERT berhasil dimuat.
2. Masukkan ulasan pengguna OCTO Mobile pada kolom teks.
3. Klik tombol **Analisis Sentimen**.
4. Tunggu hingga proses prediksi selesai.
5. Hasil analisis akan ditampilkan pada halaman aplikasi.

**Contoh ulasan positif:**

```text
Aplikasi OCTO Mobile sangat mudah digunakan,
transaksi cepat dan tampilannya sangat menarik.
```

**Contoh ulasan negatif:**

```text
Aplikasi sering mengalami gangguan,
sulit untuk login dan transaksi menjadi lambat.
```

Hasil analisis terdiri dari dua kategori:

- 🟢 **Positif:** Ulasan teridentifikasi memiliki sentimen positif.
- 🔴 **Negatif:** Ulasan teridentifikasi memiliki sentimen negatif.

Aplikasi juga menampilkan *confidence score* yang menunjukkan tingkat keyakinan model terhadap hasil prediksi.

### 8. Menghentikan Aplikasi

Untuk menghentikan aplikasi Streamlit, kembali ke terminal tempat aplikasi berjalan.

Tekan kombinasi tombol:

```text
CTRL + C
```

Untuk keluar dari virtual environment, jalankan:

```bash
deactivate
```

---

## 🔧 Troubleshooting

Berikut beberapa kendala yang mungkin ditemukan ketika menjalankan aplikasi.

| Kendala | Solusi |
|---|---|
| `python is not recognized` | Pastikan Python sudah terinstal dan PATH sudah dikonfigurasi. |
| `git is not recognized` | Pastikan Git sudah terinstal dan dapat diakses melalui terminal. |
| `ModuleNotFoundError` | Aktifkan virtual environment dan jalankan kembali instalasi dependensi. |
| Gagal memuat model | Periksa koneksi internet dan akses repository Hugging Face. |
| Proses download model lama | Tunggu hingga proses unduhan selesai. Model perlu diunduh saat pertama kali dijalankan. |
| `streamlit is not recognized` | Pastikan virtual environment aktif dan Streamlit sudah terinstal. |
| CUDA tidak tersedia | Aplikasi tetap dapat dijalankan menggunakan CPU. |

---

## ⚠️ Catatan Penggunaan

- Model ditujukan untuk analisis sentimen ulasan berbahasa Indonesia terkait OCTO Mobile.
- Hasil klasifikasi merupakan prediksi model sehingga tidak selalu merepresentasikan makna sebenarnya dari sebuah ulasan.
- Confidence score menunjukkan probabilitas prediksi model, bukan jaminan bahwa hasil klasifikasi selalu benar.
- Model diunduh secara otomatis dari Hugging Face ketika aplikasi pertama kali dijalankan.
- Performa pemrosesan dapat berbeda tergantung spesifikasi perangkat dan ketersediaan GPU.

---

## 👨‍💻 Pengembang

Proyek ini dikembangkan sebagai bagian dari tugas akademik pada bidang **Informatika Sosial**, dengan menerapkan konsep Natural Language Processing dan Deep Learning untuk analisis sentimen ulasan aplikasi mobile banking.

**GitHub Repository:**

https://github.com/akmalzaidan-boop/octo-sentiment-analysis

**Hugging Face Model:**

https://huggingface.co/danzaiidann/octo-sentiment-model

---

<p align="center">
  <b>OCTO Mobile Sentiment Analysis</b>
  <br>
  Built with Python, IndoBERT, PyTorch, and Streamlit.
</p>
