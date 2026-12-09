# Klasifikasi Karakter Mandarin — ADM

Proyek machine learning klasifikasi gambar tulisan tangan karakter Mandarin ke dalam 15 kelas (label 0–14) untuk tugas mata kuliah Analisis Data Multivariat (ADM) pada platform kompetisi Codabench.

---

## Struktur Direktori

```
Final Project/
├── data_test/
│   ├── test/                       # 2.902 gambar test tulisan tangan (test_*.png)
│   ├── classes.csv                 # Pemetaan 15 label kelas ke karakter Mandarin
│   └── sample_submission.csv       # Format acuan submission
├── models/
│   ├── inference_config_v2.json    # Konfigurasi model ensemble & parameter TTA
│   └── resnet_*_best.pth           # Bobot checkpoint model ResNet (8 model ensemble)
├── notebooks/
│   ├── 01_eda.ipynb                # Eksplorasi data & visualisasi
│   ├── 02_training.ipynb           # Training & evaluasi model
│   └── 03_prediction_submission.ipynb  # Inferensi manual & pembuatan submission.zip
├── outputs/
│   ├── predictions/
│   │   ├── predictions.csv         # Hasil prediksi 2.902 data test
│   │   └── submission.zip          # File arsip ZIP siap submit ke Codabench
│   └── test_predictions_summary.json
├── src/
│   ├── data_utils.py               # Utilitas data, normalisasi, & validasi format CSV
│   ├── augment.py                  # Augmentasi gambar & Test-Time Augmentation (TTA)
│   ├── train.py                    # Arsitektur model (ResNetCNN) & loop inferensi
│   ├── proxy.py                    # Modul evaluasi ketahanan model
│   └── predict.py                  # Helper prediksi folder & packaging ZIP
├── requirements.txt                # Dependensi pustaka Python
└── README.md
```

---

## Cara Menjalankan Prediksi (Manual via Notebook)

Seluruh alur inferensi dijalankan secara manual melalui Jupyter Notebook:

1. Buka Jupyter Notebook atau VS Code:
   ```bash
   jupyter notebook notebooks/03_prediction_submission.ipynb
   ```
2. Jalankan sel-sel notebook secara berurutan:
   * **Inisialisasi & Load Model:** Memuat 8 model ensemble ResNet dari folder `models/`.
   * **Inference Data Test:** Menjalankan prediksi dengan Test-Time Augmentation (TTA) pada folder `data_test/test/`.
   * **Simpan & Validasi:** Menghasilkan file `predictions.csv` dan memvalidasi kecocokan dengan `sample_submission.csv`.
   * **Export ZIP:** Otomatis membuat arsip `submission.zip` dengan `predictions.csv` langsung di root ZIP.

---

## File Submission

File akhir yang siap diunggah ke Codabench berada di:
* **`outputs/predictions/submission.zip`**

Arsip ZIP ini berisi file `predictions.csv` (2.902 baris prediksi data test) dengan header `id,label` yang sesuai dengan standar platform Codabench.
