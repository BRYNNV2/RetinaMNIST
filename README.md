# RetinaScan AI — Dashboard Klasifikasi Diabetic Retinopathy (MobileNetV2)

Aplikasi **Dashboard Web Analitik Medis** berbasis **FastAPI + HTML/CSS/JS** untuk mengklasifikasikan tingkat keparahan **Diabetic Retinopathy (kelas `0`–`4`)** pada citra fundus retina menggunakan model CNN **MobileNetV2** (`mobilenetv2_retinamnist_best.keras`).

## Fitur Utama Dashboard
- **Upload Foto Tunggal & Batch**: Unggah 1 atau banyak foto citra fundus retina sekaligus (drag-and-drop atau pilih file) untuk diklasifikasikan secara batch.
- **Upload Dataset `.npz`**: Unggah arsip `.npz` (seperti `retinamnist_224.npz`), pilih split (`test`, `val`, `train`) serta jumlah sampel, lalu lihat hasil prediksi dan perbandingan *ground truth* per gambar.
- **KPI & Grafik Distribusi Kelas**: Ringkasan total citra dianalisis, proporsi terindikasi DR (`Kelas 1–4`), rata-rata *confidence*, kecepatan inferensi, serta diagram donat & bar distribusi kelas.
- **Riwayat, Filter & Export CSV**: Tabel hasil klasifikasi lengkap dengan pencarian nama file, filter kelas, inspeksi detail probabilitas 5 kelas, dan ekspor ke CSV.
- **Grad-CAM Heatmap (Explainable AI / XAI)**: Menampilkan peta panas area fokus MobileNetV2 di atas citra fundus secara berdampingan (citra asli vs overlay) lengkap dengan slider opasitas interaktif, area fokus dominan, dan persentase cakupan aktivasi.
- **Inferensi TTA 4-View**: Setiap klasifikasi (foto unggahan, `.npz`, maupun evaluasi test set) menggunakan *Test-Time Augmentation* 4-view (asli, flip horizontal, flip vertikal, flip keduanya) untuk menstabilkan prediksi citra retina yang *borderline* (`Accuracy 59,00%`, `Balanced Accuracy 55,32%`, `Macro F1 52,77%`, `ROC-AUC 0,8574`, `QWK 0,7519` pada 400 citra test RetinaMNIST).
- **Evaluasi Model (400 Citra Test Set)**: Hitung *Accuracy*, *Balanced Accuracy*, *Macro F1-Score*, *ROC-AUC*, *Quadratic Weighted Kappa (QWK)*, Kurva ROC Multi-Kelas, dan *Confusion Matrix 5×5* langsung di tab Evaluasi.

## Struktur Folder
- `app.py` — Backend API FastAPI + loader model `mobilenetv2_retinamnist_best.keras`
- `static/` — Dashboard frontend (`index.html`, `styles.css`, `app.js`)
- `eksplorasi_retinamnist.ipynb` — Notebook eksplorasi dataset `.npz`
- `training_mobilenetv2_retinamnist.ipynb` — Notebook training MobileNetV2 (Google Colab)
- `Dockerfile` & `requirements.txt` — Konfigurasi untuk menjalankan lokal maupun deploy online

## Cara Menjalankan di Laptop (Lokal)

1. Pastikan file model **`mobilenetv2_retinamnist_best.keras`** sudah berada di `d:\ProjectakhirDS\`.
2. Jalankan server web menggunakan `.venv`:
   ```powershell
   .\.venv\Scripts\uvicorn.exe app:app --reload --port 8000
   ```
3. Buka browser ke: `http://127.0.0.1:8000`

## Cara Deploy Online (Hugging Face Spaces / Render / Railway)
- **Hugging Face Spaces (Docker Space — gratis)**:
  1. Buat Space baru dengan SDK **Docker**.
  2. Upload `Dockerfile`, `requirements.txt`, `app.py`, folder `static/`, dan file `mobilenetv2_retinamnist_best.keras`.
  3. Space otomatis berjalan di port `7860`.
- **Render / Railway**:
  Gunakan `Dockerfile` yang sama; aplikasi otomatis membaca environment variable `PORT`.
