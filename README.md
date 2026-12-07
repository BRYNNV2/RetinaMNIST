# RetinaScan AI — Klasifikasi Diabetic Retinopathy Menggunakan BPNN & 6 Fitur GLCM

Aplikasi **Dashboard Web Analitik Medis** berbasis **FastAPI + HTML/CSS/JS** dan **BPNN (*Backpropagation Neural Network*) Murni** untuk mengklasifikasikan tingkat keparahan **Diabetic Retinopathy (kelas `0`–`4`)** pada dataset **RetinaMNIST (`retinamnist_224.npz`)**.

## Alur Preprocessing & Ekstraksi Fitur (Revisi Final)

### A. Preprocessing Citra
1. **Image Cropping**: Memotong latar belakang hitam di sekeliling retina agar fokus pada area diskus retina.
2. **Image Denoising**: *Gaussian Blur* `3×3` untuk meredam *noise* tanpa menghilangkan detail pembuluh darah.
3. **Histogram Equalization**: *CLAHE* pada kanal luminansi L-LAB untuk meningkatkan kontras pembuluh darah dan lesi.
4. **Image Resizing**: Menyeragamkan ukuran seluruh citra menjadi **`200 × 200 × 3`**.
5. **Data Augmentation (Khusus Training 70%)**: *Zoom*, *Rotation*, *Flipping* (horizontal & vertikal), *Brightness*, *Color*, dan *Contrast Adjustment* hingga tiap kelas training seimbang (`600` citra/kelas → `3.000` sampel).

### B. Ekstraksi 6 Fitur Tekstur GLCM
Dari citra *grayscale* `200×200` (kuantisasi 32 level, rata-rata 4 sudut `0°, 45°, 90°, 135°`, jarak `d=1`), diekstrak **6 fitur GLCM**:
1. **Maximum Probability**
2. **Entropy**
3. **Energy**
4. **Correlation**
5. **Contrast**
6. **Homogeneity**

Seluruh fitur distandardisasi dengan `StandardScaler` (*fit* hanya pada data training).

## Pembagian Dataset (`70 : 10 : 20` Stratified)
- **Training (70%)**: `1.120` citra (diperbanyak seimbang via augmentasi menjadi `3.000` citra)
- **Validation (10%)**: `160` citra
- **Testing (20%)**: `320` citra
- **Total**: `1.600` citra

## Hasil Perbandingan 3 Konfigurasi BPNN (100 Epoch)

| Model | Arsitektur | Learning Rate | Epoch | Val Acc | Val Macro F1 | Test Acc | Test Macro F1 | Test Precision | Test Recall | Test AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1** | `6 -> 16 -> 5` | `0.01` | `100 / 100` | 43,75% | 22,63% | **48,75%** | 29,25% | 33,56% | 29,84% | 0,6553 |
| **Model 2 (Terbaik)** | `6 -> 32 -> 16 -> 5` | `0.001` | `100 / 100` | **48,75%** | **36,26%** | 48,12% | **32,70%** | 34,15% | **31,99%** | 0,6730 |
| **Model 3** | `6 -> 32 -> 16 -> 8 -> 5` | `0.0005` | `100 / 100` | 46,25% | 26,95% | 48,12% | 31,50% | **35,70%** | 31,23% | **0,6854** |

*(Pemilihan model terbaik memprioritaskan **Validation Macro F1** karena distribusi kelas awal tidak seimbang.)*

## Fitur Utama Dashboard
- **Upload Foto Tunggal, Batch & Dataset `.npz`**: Prediksi langsung gambar fundus retina (`PNG/JPG/WEBP/BMP`) atau file `.npz`.
- **Analisis 6 Fitur GLCM & Kontribusi BPNN**: Menampilkan pratinjau *Citra Asli* vs *Hasil Preprocessing (200×200×3)* vs *Grayscale 200×200 (Input GLCM)* serta kontribusi & nilai aktual ke-6 fitur GLCM.
- **Perbandingan 3 Konfigurasi & Evaluasi 320 Test Set (20%)**: Tabel perbandingan Model 1–3, kurva ROC multi-kelas, *Confusion Matrix* dual (jumlah & persen), serta galeri 10 sampel prediksi.
- **Riwayat, Filter & Export CSV**: Ekspor riwayat hasil uji untuk dokumentasi laporan.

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
