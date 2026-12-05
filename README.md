# RetinaScan AI — Klasifikasi Diabetic Retinopathy Menggunakan BPNN (16 Fitur)

Aplikasi **Dashboard Web Analitik Medis** berbasis **FastAPI + HTML/CSS/JS** dan **BPNN (*Backpropagation Neural Network*) Murni** untuk mengklasifikasikan tingkat keparahan **Diabetic Retinopathy (kelas `0`–`4`)** pada dataset **RetinaMNIST (`retinamnist_224.npz`)**.

## Rancangan Fitur Ekstraksi (16 Fitur Manual)
Karena menggunakan **BPNN murni tanpa layer CNN**, setiap citra fundus (`224×224×3`) diproses melalui preprocessing (**CLAHE (LAB)** & konversi **Grayscale** untuk GLCM) lalu diekstrak menjadi **16 fitur numerik** sebelum distandardisasi dengan `StandardScaler` (*fit* hanya pada data training):
- **Warna RGB (6 fitur)**: `Mean R, G, B` dan `Variance R, G, B`
- **Warna HSV (6 fitur)**: `Mean H, S, V` dan `Variance H, S, V`
- **Tekstur GLCM (4 fitur)**: `Contrast`, `Correlation`, `Energy`, `Homogeneity` (rata-rata 4 sudut `0°, 45°, 90°, 135°`, jarak `d=1`, 32 level kuantisasi)

## Hasil Perbandingan 3 Konfigurasi BPNN

| Model | Arsitektur | Learning Rate | Epoch (Berjalan/Maks) | Val Accuracy | Val Macro F1 | Test Accuracy | Test Macro F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1 (Terbaik)** | `16 -> 16 -> 5` | `0.01` | `28 / 100` | **58,33%** | **51,29%** | **47,25%** | **33,22%** | **0,7050** |
| **Model 2** | `16 -> 32 -> 16 -> 5` | `0.001` | `29 / 150` | 45,83% | 34,47% | 41,50% | 29,60% | 0,7067 |
| **Model 3** | `16 -> 32 -> 16 -> 8 -> 5` | `0.0005` | `33 / 200` | 47,50% | 36,93% | 41,50% | 29,84% | 0,7047 |

*(Pemilihan model terbaik memprioritaskan **Validation Macro F1** karena distribusi kelas RetinaMNIST tidak seimbang.)*

## Fitur Utama Dashboard
- **Upload Foto Tunggal, Batch & Dataset `.npz`**: Prediksi langsung gambar fundus retina (`PNG/JPG/WEBP/BMP`) atau file arsip `.npz` lengkap dengan perbandingan *ground truth*.
- **Analisis 16 Fitur & Kontribusi BPNN**: Menampilkan pratinjau *Citra Asli* vs *Hasil Preprocessing (CLAHE)* vs *Grayscale (Input GLCM)*, nilai lengkap 16 fitur (RGB, HSV, GLCM), serta **Top 5 Fitur Paling Berpengaruh** pada keputusan BPNN.
- **Perbandingan 3 Konfigurasi & Evaluasi 400 Test Set**: Tabel perbandingan `Model 1` vs `Model 2` vs `Model 3`, kurva ROC multi-kelas, *Confusion Matrix* dual (jumlah & persen), serta galeri 10 sampel prediksi.
- **Riwayat, Pencarian, Filter & Export CSV**: Ekspor riwayat hasil uji untuk kebutuhan dokumentasi laporan.

## Struktur File Utama BPNN
- `bpnn_features.py` — Modul preprocessing (Median/CLAHE/Grayscale) dan ekstraksi 16 fitur (RGB, HSV, GLCM)
- `train_bpnn_experiments.py` — Pipeline eksperimen training & evaluasi 3 konfigurasi BPNN (`bpnn_best_model.keras` & `bpnn_artifacts.json`)
- `eksperimen_bpnn_retinamnist.ipynb` — Notebook lengkap Tahap 1–18 untuk Google Colab / Jupyter
- `app.py` — Backend API FastAPI untuk inferensi & evaluasi BPNN 16 fitur
- `static/` — Dashboard frontend (`index.html`, `styles.css`, `app.js`)

## Cara Menjalankan di Laptop (Lokal)

1. (Opsional, jika ingin melatih ulang dari awal) Jalankan:
   ```powershell
   .\.venv\Scripts\python.exe train_bpnn_experiments.py
   ```
2. Jalankan server dashboard web:
   ```powershell
   .\.venv\Scripts\uvicorn.exe app:app --reload --port 8000
   ```
3. Buka browser ke: `http://127.0.0.1:8000`
