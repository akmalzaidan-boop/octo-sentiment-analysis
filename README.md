📊 OCTO Mobile Sentiment Analysis

<p align="center">
  <b>Analisis Sentimen Ulasan Pengguna Aplikasi OCTO Mobile Menggunakan IndoBERT</b>
</p><p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" />
  <img src="https://img.shields.io/badge/Deep%20Learning-IndoBERT-orange" />
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/Model-Hugging%20Face-yellow?logo=huggingface" />
</p><p align="center">
  <a href="https://huggingface.co/danzaiidann/octo-sentiment-model">🤗 Model Hugging Face</a>
  ·
  <a href="https://github.com/akmalzaidan-boop/octo-sentiment-analysis">📁 GitHub Repository</a>
</p>---

📌 Tentang Proyek

OCTO Mobile Sentiment Analysis merupakan proyek analisis sentimen berbasis Natural Language Processing (NLP) yang bertujuan untuk mengklasifikasikan ulasan pengguna aplikasi perbankan OCTO Mobile ke dalam dua kategori sentimen, yaitu Positif dan Negatif.

Proyek ini menggunakan model IndoBERT (Indonesian Bidirectional Encoder Representations from Transformers) yang telah melalui proses fine-tuning menggunakan dataset ulasan berbahasa Indonesia.

Model yang telah dilatih kemudian diintegrasikan ke dalam aplikasi berbasis web menggunakan Streamlit. Pengguna dapat memasukkan teks ulasan dan mendapatkan hasil klasifikasi sentimen beserta tingkat keyakinan (confidence score) dari model.

🎯 Tujuan Proyek

- Menganalisis sentimen pengguna terhadap aplikasi OCTO Mobile.
- Mengidentifikasi ulasan dengan sentimen positif dan negatif.
- Menerapkan teknologi NLP dan Deep Learning untuk pemrosesan teks bahasa Indonesia.
- Mengembangkan aplikasi analisis sentimen yang interaktif dan mudah digunakan.

---

✨ Fitur Utama

Fitur| Deskripsi
Analisis Sentimen| Mengklasifikasikan ulasan menjadi Positif atau Negatif.
IndoBERT| Menggunakan model bahasa yang telah dilatih untuk memahami teks bahasa Indonesia.
Confidence Score| Menampilkan tingkat keyakinan model terhadap hasil prediksi.
Antarmuka Interaktif| Menggunakan Streamlit untuk menyediakan tampilan aplikasi berbasis web.
Integrasi Hugging Face| Mengunduh model hasil fine-tuning secara otomatis dari Hugging Face Hub.
GPU Acceleration| Mendukung penggunaan GPU CUDA apabila tersedia dan kompatibel.

---

🧠 Informasi Model

Model yang digunakan merupakan IndoBERT yang telah melalui proses fine-tuning untuk kebutuhan klasifikasi sentimen ulasan OCTO Mobile.

Komponen| Keterangan
Base Model| "indobenchmark/indobert-base-p1"
Arsitektur| IndoBERT / BERT
Jenis Tugas| Binary Sentiment Classification
Kelas Sentimen| Negatif (0), Positif (1)
Maximum Sequence Length| 128 token
Training Epochs| 3
Learning Rate| 2e-5
Batch Size| 16
Optimizer| AdamW
Framework| PyTorch
Model Hosting| Hugging Face Hub

Model hasil fine-tuning:

"dan zaiidann/octo-sentiment-model" (https://huggingface.co/danzaiidann/octo-sentiment-model)

---

📈 Evaluasi Model

Model dievaluasi menggunakan dataset pengujian terpisah yang tidak digunakan dalam proses pelatihan maupun validasi.

Hasil Evaluasi

Metrik| Hasil
Accuracy| 94.85%
Precision (Weighted)| 94.84%
Recall (Weighted)| 94.85%
F1-Score (Weighted)| 94.84%
Test Loss| 0.1626

Classification Report

Kelas| Precision| Recall| F1-Score
Negatif| 93.28%| 96.66%| 94.94%
Positif| 96.53%| 93.03%| 94.75%

Confusion Matrix

Aktual / Prediksi| Negatif| Positif
Negatif| 2.776| 96
Positif| 200| 2.671

Berdasarkan hasil evaluasi, model memperoleh akurasi sebesar 94.85% pada dataset pengujian.

---

⚙️ Arsitektur Sistem

Alur kerja aplikasi analisis sentimen dapat digambarkan sebagai berikut:

        Pengguna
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

---

🛠️ Teknologi yang Digunakan

Teknologi| Kegunaan
Python| Bahasa pemrograman utama.
PyTorch| Framework Deep Learning untuk menjalankan model.
Hugging Face Transformers| Memuat tokenizer dan model IndoBERT.
IndoBERT| Model bahasa untuk memahami teks bahasa Indonesia.
Streamlit| Framework untuk membangun aplikasi web interaktif.
Hugging Face Hub| Menyimpan dan menyediakan model hasil fine-tuning.
Google Colab| Lingkungan pelatihan model.
Pandas| Pengolahan dataset.
Scikit-learn| Pembagian dataset dan evaluasi model.
Git & GitHub| Pengelolaan kode sumber proyek.

---

📂 Struktur Proyek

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

---

🚀 Instalasi dan Menjalankan Secara Lokal

Ikuti langkah-langkah berikut untuk menjalankan aplikasi OCTO Mobile Sentiment Analysis di komputer lokal.

1. Persiapan Lingkungan

Pastikan komputer sudah memiliki perangkat berikut:

- Python: Disarankan menggunakan Python 3.10 atau 3.11.
- Git: Untuk mengunduh repository dari GitHub.
- Koneksi Internet: Dibutuhkan untuk mengunduh model dari Hugging Face.
- Terminal: Command Prompt, PowerShell, atau terminal Linux/macOS.

Periksa instalasi Python:

python --version

Periksa instalasi Git:

git --version

Jika kedua perintah menampilkan versi masing-masing, berarti Python dan Git sudah tersedia.

2. Clone Repository

Buka terminal, kemudian jalankan perintah berikut untuk mengunduh proyek:

git clone https://github.com/akmalzaidan-boop/octo-sentiment-analysis.git

Masuk ke direktori proyek:

cd octo-sentiment-analysis

3. Membuat Virtual Environment

Virtual environment digunakan untuk memisahkan dependensi proyek dari instalasi Python lainnya.

Windows (Command Prompt / PowerShell):

python -m venv venv

Aktifkan virtual environment:

venv\Scripts\activate

Jika berhasil, nama environment "(venv)" akan muncul di awal baris terminal.

Linux / macOS:

Buat virtual environment:

python3 -m venv venv

Aktifkan:

source venv/bin/activate

4. Memperbarui pip

Sebelum memasang dependensi, perbarui pip ke versi terbaru:

python -m pip install --upgrade pip

5. Menginstal Dependensi

Pastikan terminal berada di dalam direktori proyek dan virtual environment sudah aktif.

Jalankan:

pip install -r requirements.txt

Perintah tersebut akan menginstal seluruh library yang dibutuhkan aplikasi, yaitu:

- "streamlit"
- "torch"
- "transformers"
- "huggingface_hub"
- "safetensors"

Catatan: Instalasi PyTorch dapat membutuhkan waktu dan ruang penyimpanan yang cukup besar. Untuk penggunaan GPU NVIDIA, instalasi PyTorch dengan dukungan CUDA perlu disesuaikan dengan versi CUDA dan driver yang kompatibel. Instalasi standar tetap dapat menjalankan aplikasi menggunakan CPU.

6. Menjalankan Aplikasi

Setelah seluruh dependensi berhasil diinstal, jalankan aplikasi menggunakan perintah:

streamlit run app.py

Tunggu hingga Streamlit selesai menjalankan server lokal.

Biasanya aplikasi dapat diakses melalui alamat:

http://localhost:8501

Buka alamat tersebut menggunakan browser seperti Google Chrome, Microsoft Edge, atau Mozilla Firefox.

7. Menggunakan Aplikasi

Setelah aplikasi berhasil dibuka:

1. Tunggu hingga model IndoBERT selesai dimuat.
2. Masukkan ulasan pengguna OCTO Mobile pada kolom teks yang tersedia.
3. Klik tombol Analisis Sentimen.
4. Tunggu hingga proses prediksi selesai.
5. Hasil analisis akan menampilkan kategori sentimen dan confidence score.

Contoh teks ulasan:

Contoh sentimen positif:

Aplikasi OCTO Mobile sangat mudah digunakan,
transaksi cepat dan tampilannya sangat menarik.

Contoh sentimen negatif:

Aplikasi sering mengalami gangguan,
sulit untuk login dan transaksi menjadi lambat.

Hasil prediksi akan ditampilkan dalam dua kategori:

- 🟢 Positif: Ulasan teridentifikasi memiliki sentimen positif.
- 🔴 Negatif: Ulasan teridentifikasi memiliki sentimen negatif.

Aplikasi juga menampilkan confidence score sebagai tingkat keyakinan model terhadap prediksi yang dihasilkan.

8. Menghentikan Aplikasi

Untuk menghentikan aplikasi Streamlit, kembali ke terminal tempat aplikasi berjalan, kemudian tekan:

CTRL + C

Untuk keluar dari virtual environment:

deactivate

---

🔧 Troubleshooting

Berikut beberapa kendala yang mungkin ditemukan ketika menjalankan aplikasi.

Kendala| Solusi
"python is not recognized"| Pastikan Python sudah terinstal dan PATH sudah dikonfigurasi.
"git is not recognized"| Pastikan Git sudah terinstal dan dapat diakses melalui terminal.
"ModuleNotFoundError"| Aktifkan virtual environment dan jalankan kembali "pip install -r requirements.txt".
Gagal memuat model| Periksa koneksi internet dan akses ke repository Hugging Face.
Proses download model lama| Tunggu hingga proses unduhan selesai. Model perlu diunduh saat pertama kali dijalankan.
"streamlit is not recognized"| Pastikan virtual environment aktif dan Streamlit sudah terinstal.
CUDA tidak tersedia| Aplikasi tetap dapat dijalankan menggunakan CPU.

---

⚠️ Catatan Penggunaan

- Model ditujukan untuk analisis sentimen ulasan berbahasa Indonesia terkait OCTO Mobile.
- Hasil klasifikasi merupakan prediksi model, sehingga tidak selalu merepresentasikan makna sebenarnya dari sebuah ulasan.
- Confidence score menunjukkan probabilitas prediksi model, bukan jaminan bahwa hasil klasifikasi selalu benar.
- Model diunduh secara otomatis dari Hugging Face ketika aplikasi pertama kali dijalankan.
- Performa pemrosesan dapat berbeda tergantung spesifikasi perangkat dan ketersediaan GPU.

---

👨‍💻 Pengembang

Proyek ini dikembangkan sebagai bagian dari tugas akademik pada bidang Informatika Sosial, dengan menerapkan konsep Natural Language Processing dan Deep Learning untuk analisis sentimen ulasan aplikasi mobile banking.

Repository:
https://github.com/akmalzaidan-boop/octo-sentiment-analysis

Model:
https://huggingface.co/danzaiidann/octo-sentiment-model

---

<p align="center">
  <b>OCTO Mobile Sentiment Analysis</b><br>
  Built with Python, IndoBERT, PyTorch, and Streamlit.
</p>