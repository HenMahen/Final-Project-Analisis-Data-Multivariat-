# Modul Pembelajaran: Klasifikasi Tulisan Tangan Karakter Angka Mandarin (Analisis Data Multivariat)

> **Cakupan & Kejujuran Sumber:** Modul ini disusun secara ketat berdasarkan berkas-berkas yang ada di dalam folder `Final Project` (`README.md`, `requirements.txt`, `pyproject.toml`, `.gitignore`, `src/*`, `notebooks/*`, `models/*.json`, `data_test/*`, dan `outputs/*`). Penjelasan teori dasar (CNN, ResNet, Entropy, Cross-Entropy, Affine, Morphology) diselaraskan langsung dengan pustaka yang dipakai proyek (`torch`, `scipy.ndimage`, `scikit-learn`) dan ditandai secara jelas apabila menjadi latar teori pendukung.

---

## 1. Overview

### Gambaran Umum Materi
Proyek ini membahas penyelesaian masalah **klasifikasi citra tulisan tangan karakter angka Mandarin** ke dalam **15 kelas kategori** (label `0` sampai `14`, mewakili angka `0` hingga `100.000.000`) untuk mata kuliah **Analisis Data Multivariat (ADM)** pada kompetisi platform **Codabench**.

Dari perspektif Analisis Data Multivariat, setiap citra grayscale berukuran `64 x 64` piksel merepresentasikan satu vektor pengamatan berdimensi **4.096 variabel piksel** yang saling berkorelasi secara spasial. Tantangan utama proyek bukan sekadar melatih model agar hafal bentuk karakter di data latih, melainkan memastikan model tetap akurat ketika dihadapkan pada **penulis baru (*unseen writers*)** dan **pergeseran gaya tulisan (*domain shift*)** yang lebih tebal serta menyambung kursif.

### Tujuan Pembelajaran
Setelah mempelajari modul ini, Anda diharapkan mampu:
1. Memahami bagaimana data citra direpresentasikan dan dianalisis secara multivariat (`EDA` pada `01_eda.ipynb`).
2. Mengidentifikasi bahaya *data leakage* berbasis kelompok (*writer leakage*) dan mencegahnya menggunakan `GroupShuffleSplit` dan `GroupKFold`.
3. Mendiagnosis penyebab turunnya performa model antara evaluasi lokal (`0,9962`) dan validasi resmi (`0,9200`) melalui analisis kuantitatif gaya tulisan.
4. Memahami desain augmentasi invariansi gaya (`StrongAugmentation`), arsitektur `ResNetCNN`, teknik regularisasi (*label smoothing*, `AdamW`, *Cosine Annealing Warmup*), dan seleksi checkpoint berbasis skor kombinasi.
5. Mengerti cara merancang metrik *proxy* lokal (`style_transform`, `blend_styles`, entropi, margin) ketika data evaluasi resmi tidak disertai kunci jawaban.
6. Menjalankan serta memvalidasi alur inferensi hingga pengemasan arsip `submission.zip` sesuai standar Codabench.

### Kompetensi yang Diharapkan
- Mampu menjelaskan alasan setiap keputusan pemodelan (bukan hanya menyebutkan nama fungsi/parameter).
- Mampu membaca dan menginterpretasikan grafik training, statistik confidence, dan konfigurasi model.
- Mampu menjawab pertanyaan kritis dosen mengenai validitas data, celah kode, keterbatasan hasil, dan rencana perbaikan.

---

## 2. Learning Roadmap

Berikut urutan belajar yang disarankan dari konsep paling dasar hingga implementasi akhir di proyek:

1. **Fondasi Data Citra & Multivariat (`01_eda.ipynb`, `src/data_utils.py`, `data_test/classes.csv`)**
   - *Materi:* Array citra `64x64` uint8 grayscale, intensitas piksel `0-255`, normalisasi `/ 255.0`, pemetaan 15 kelas angka Mandarin (`零` s.d. `亿`).
   - *Mengapa didahulukan:* Anda harus tahu dulu sifat input model (mengapa latar gelap = nilai piksel kecil `39,14`, mengapa kelas seimbang `700/kelas`, dan bentuk data yang tidak rusak).
   - *Termini:* Grayscale, `uint8`, dimensi tensor `(N, C, H, W)`, `train_labels.csv`, *class balance*.

2. **Validasi Berbasis Kelompok & Masalah *Leakage* (`02_training.ipynb`)**
   - *Materi:* Karakteristik `70 writer_id` (150 gambar/penulis), mengapa *random split* menipu, `GroupShuffleSplit`, dan `GroupKFold`.
   - *Mengapa dipelajari di awal pemodelan:* Sebelum melatih model apa pun, skema pembagian data harus adil agar skor validasi bisa dipercaya.
   - *Termini:* `writer_id`, *writer leakage*, *held-out validation*, *Out-of-Fold (OOF)*.

3. **Analisis *Domain Shift* & Augmentasi Invariansi Gaya (`01_eda.ipynb` sel 27, `src/augment.py`)**
   - *Materi:* Perbedaan statistik gaya (*ink ratio*, *stroke width*, varians Laplacian, jumlah komponen terhubung `n_cc`), diagnosis v1 (`0,9962 -> 0,9200`, lonjakan `conf < 0,9` ~13x), serta desain `StrongAugmentation` dan alasan **tanpa flip**.
   - *Mengapa di sini:* Menjelaskan *alasan* beralih dari versi 1 (`SimpleAugmentation`) ke versi 2 (`StrongAugmentation`).
   - *Termini:* *Domain shift*, kursif, transformasi affine, *shear*, distorsi elastis, morfologi grey (dilasi/erosi), *random erasing*.

4. **Arsitektur CNN & ResNet + Strategi Pelatihan (`src/train.py`, `02_training.ipynb`)**
   - *Materi:* Evolusi `BaselineCNN -> ImprovedCNN -> ResNetCNN`, `BasicBlock` dan *skip connection*, `AdaptiveAvgPool2d(1)`, `CrossEntropyLoss` dengan *label smoothing*, `AdamW`, *Cosine Annealing + Warmup*, *early stopping*, dan kriteria `combo`.
   - *Mengapa di sini:* Setelah data dan augmentasi siap, kita perlu model yang cukup dalam tanpa mudah *overfit* dan kriteria pemilihan bobot yang seimbang.
   - *Termini:* Konvolusi, *BatchNorm2d*, *Dropout2d*, *skip connection*, *label smoothing*, *learning rate schedule*, *checkpoint*.

5. **Kalibrasi Metrik *Proxy* Tanpa Label (`src/proxy.py`, `src/proxy_params.json`, `02_training.ipynb`)**
   - *Materi:* Mengapa confidence mentah tidak cukup saat memakai *label smoothing*, kalibrasi *stress test* (`style_transform`), *style blending* (`blend_styles`), entropi, dan margin probabilitas.
   - *Mengapa setelah training:* Digunakan untuk membandingkan v1 vs v2 dan memilih model secara objektif tanpa kunci jawaban resmi.
   - *Termini:* *Proxy metric*, *stress test*, *alpha-blending*, entropi Shannon, *probability margin*.

6. **Cross-Validation, Ensemble, TTA, & Pipeline Submission (`models/`, `src/predict.py`, `03_prediction_submission.ipynb`, `outputs/`)**
   - *Materi:* Pelatihan 5-fold CV + 3 model final `100%` data, mekanisme `TTATransform` (9 varian), perbedaan konfigurasi penuh vs konfigurasi aktif 1 model di `inference_config_v2.json`, validasi `predictions.csv`, dan struktur `submission.zip`.
   - *Mengapa di akhir:* Tahap akhir yang langsung menghasilkan keluaran prediksi data uji (`2.902` citra) di kompetisi.
   - *Termini:* *Ensemble*, *Test-Time Augmentation (TTA)*, `inference_config_v2.json`, `validate_submission_csv`, *root archive ZIP*.

---

## 3. Fundamental Concepts

### 1. Citra Digital sebagai Vektor Multivariat
**Definisi:** Gambar grayscale `64 x 64` adalah matriks angka berukuran `64 baris x 64 kolom` berisi nilai intensitas cahaya dari `0` (hitam pekat) hingga `255` (putih terang). Dalam analisis multivariat, matriks ini setara dengan satu titik pengamatan yang memiliki `4.096` variabel fitur piksel.

**Intuisi:** Komputer tidak melihat coretan kuas sebagai "angka tiga"; komputer hanya melihat kumpulan angka intensitas di setiap kotak piksel. Pola tulisan muncul dari korelasi antar-piksel yang berdekatan.

**Cara Kerja:**
1. File PNG dibaca sebagai grayscale 1 channel (`PIL.Image.open(...).convert("L")`) bertipe `uint8` (`0-255`).
2. Nilai piksel dibagi `255,0` sehingga masuk rentang `[0.0, 1.0]` bertipe `float32`.
3. Bentuk array diubah dari `(64, 64)` menjadi tensor `(1, 64, 64)` untuk satu gambar, atau `(N, 1, 64, 64)` untuk sekumpulan gambar (`batch`).

**Contoh Sederhana:** Bayangkan papan catur kecil berisi `64 x 64` lampu redup-terang. Lampu yang mati bernilai `0` dan lampu yang menyala penuh bernilai `255`.

**Contoh dalam Project:** Pada `01_eda.ipynb` sel 24, rata-rata piksel seluruh `10.500` gambar latih adalah **`39,14`**. Angka kecil ini membuktikan hampir seluruh bidang gambar berupa latar gelap (`~0`) dan hanya goresan karakternya yang terang (`~255`). Oleh karena itu di `src/data_utils.py` (`preprocess_for_model`) dan `src/train.py` (`ChineseCharDataset.__getitem__`), gambar cukup dibagi `255,0` tanpa perlu membalik warna (`255 - img`).

**Hal yang Harus Dipahami:**
- Rentang asli piksel `0-255` (`uint8`) dibutuhkan pada tahap augmentasi morfologi/blur sebelum dinormalisasi ke `[0, 1]`.
- Dimensi input model `ResNetCNN` selalu `(batch, 1, 64, 64)`.

---

### 2. *Writer Leakage* & Pembagian Data Berbasis Kelompok (`GroupShuffleSplit` / `GroupKFold`)
**Definisi:** *Writer leakage* adalah kebocoran informasi di mana tulisan tangan dari penulis yang sama muncul sekaligus di himpunan latih dan himpunan validasi. *Group split* memaksa seluruh sampel milik satu `writer_id` hanya boleh masuk ke satu sisi saja (latih ATAU validasi).

**Intuisi:** Setiap orang punya gaya menulis khas (kemiringan, tebal tipis, cara menekuk garis). Jika model diuji pada gambar orang yang sudah pernah dilihat saat latihan, akurasinya tampak sangat tinggi karena model ikut menebak "ciri si penulis", bukan benar-benar mengenali bentuk karakternya saat diuji ke orang baru di kompetisi.

**Cara Kerja:**
1. Setiap baris data membawa penanda kelompok `writer_id`.
2. `GroupShuffleSplit(n_splits=1, test_size=0.2)` mengacak *kelompok penulis* (`80%` = 56 penulis / `8.400` gambar ke train, `20%` = 14 penulis / `2.100` gambar ke validasi).
3. `GroupKFold(n_splits=5)` membagi 70 penulis menjadi 5 bagian masing-masing 14 penulis; secara bergilir 4 bagian (56 penulis) melatih model dan 1 bagian (14 penulis) menjadi penguji.
4. Dilakukan pengecekan irisan `set(writers_train) & set(writers_val)` untuk memastikan hasilnya himpunan kosong.

**Contoh Sederhana:** Jika guru ingin menguji kemampuan membaca tulisan tangan siswa di kota lain, soal latihan tidak boleh berasal dari buku catatan siswa yang sama dengan soal ujian.

**Contoh dalam Project:** Pada `01_eda.ipynb` sel 16-18, semua **70 penulis** masing-masing menulis lengkap semua **15 kelas** (tepat 10 gambar per kelas = 150 gambar/penulis). Karena itu di `02_training.ipynb` sel 10 dan sel 31 diterapkan pembagian berbasis `writer_id` lengkap dengan pemeriksaan irisan penulis (`overlap`).

**Hal yang Harus Dipahami:**
- `GroupKFold` menghasilkan 5 model yang masing-masing dilatih pada komposisi 56 penulis berbeda dan menguji 14 penulis baru tanpa *leakage*.
- Prediksi *Out-of-Fold (OOF)* mengumpulkan tebakan validasi dari kelima fold sehingga seluruh 10.500 data latih mendapatkan prediksi sebagai data *unseen*.

---

### 3. Pergeseran Gaya (*Domain Shift*)
**Definisi:** *Domain shift* adalah kondisi ketika distribusi karakteristik data saat evaluasi/lapangan berbeda dari distribusi data saat pelatihan model, meskipun kelas targetnya sama.

**Intuisi:** Model yang hanya dilatih pada tulisan rapi dan tipis akan bingung ketika diuji di Codabench yang berisi tulisan tebal atau nyambung (kursif), ibarat orang yang hanya berlatih membaca huruf cetak lalu tiba-tiba diminta membaca resep dokter tulisan sambung.

**Cara Kerja (Analisis Kuantitatif Gaya di `01_eda.ipynb` sel 27):**
1. Buat masker goresan biner untuk piksel terang (`arr > 128`).
2. Hitung **`ink` (ink ratio)**: rata-rata proporsi piksel terang terhadap luas `64x64`.
3. Hitung **`n_cc`**: jumlah komponen yang saling terhubung (`ndimage.label` dengan konektivitas `3x3`). Pada tulisan kursif, garis-garis terpisah saling menyambung sehingga `n_cc` turun.
4. Hitung **`stroke_w`**: estimasi ketebalan goresan maksimal menggunakan *Euclidean Distance Transform* (`dt.max() * 2`).
5. Hitung **`blur`**: varians operator Laplacian (`ndimage.laplace(...).var()`). Nilai lebih besar menandakan tepi lebih tajam/kontras.

**Contoh Sederhana:** Dua orang menulis angka `4` dengan pensil mekanik tipis yang terputus garisnya versus spidol tebal yang menyambung dalam satu tarikan. Bentuk maknanya sama, tetapi nilai ketebalan dan konektivitas pikselnya berubah drastis.

**Contoh dalam Project:** Pada `02_training.ipynb` sel 0 tercatat bukti empiris *domain shift*: model v1 (`ImprovedCNN`) memperoleh akurasi **`0,9962`** pada penulis baru lokal (`n=2.100`) dengan fraksi keraguan (`confidence < 0,9`) hanya **`0,76%`**, tetapi saat dikirim ke data validasi resmi Codabench (`n=2.466`), akurasinya turun ke **`0,9200`** dan keraguan melonjak ~13 kali lipat menjadi **`10,10%`**.

**Hal yang Harus Dipahami:**
- Penurunan skor v1 bukan kesalahan pipeline atau format CSV, melainkan murni kesenjangan variasi gaya tulisan.
- Data uji (`2.902` citra di `data_test/test/`) juga memiliki banyak tulisan kursif yang cair, terlihat dari tingginya proporsi prediksi ber-confidence `< 0,9` sebesar **`38,80%`** di `test_predictions_summary.json`.

---

### 4. Augmentasi Invariansi Gaya (`StrongAugmentation`)
**Definisi:** Augmentasi data adalah teknik memodifikasi gambar latih secara acak dengan tetap menjaga label kelasnya, sehingga model belajar ciri inti karakter dan kebal terhadap variasi penulisan (*style-invariant*).

**Intuisi:** Karena kita tahu data evaluasi lebih miring, lebih tebal, menyambung, atau sedikit kabur, kita sengaja mensimulasikan kondisi-kondisi tersebut ke gambar latih agar model tidak kaget lagi.

**Cara Kerja (`src/augment.py`):**
1. **Geometri Affine (`p_affine=0.90`):** rotasi `±15°`, geser/translasi `±10%`, skala `0,82-1,20x`, dan kemiringan *shear* `±12°`.
2. **Distorsi Elastis (`elastic_prob=0.35`):** menggeser koordinat tiap piksel secara halus memakai medan acak yang difilter Gaussian (`alpha=4.0`, `sigma=6.0`) agar garis lurus terlihat bergelombang/hampir menyatu.
3. **Morfologi Grey (`dilate_prob=0.35`, `erode_prob=0.25`):** menggunakan kernel `3x3` untuk menebalkan garis (`grey_dilation`) atau menipiskan garis (`grey_erosion`).
4. **Gaussian Blur (`blur_prob=0.40`, sigma `0,3-1,0`):** menghaluskan ketajaman tepi garis.
5. **Random Erasing (`p_erase=0.15`):** menghapus kotak kecil ukuran `4-12` piksel tepat di area goresan (`img > 100`) untuk menyimulasikan goresan terputus.
6. **Tanpa Flip:** pencerminan horizontal/vertikal dilarang karena dapat merusak struktur asimetris karakter Mandarin.

*(Catatan implementasi kode: lihat bagian Practical Implementation mengenai baris 120 pada `src/augment.py`.)*

**Contoh Sederhana:** Sebelum difoto ujian, tulisan huruf yang sama dicoba ditulis sedikit miring, memakai bolpoin tebal lalu pensil tipis, serta difoto agak goyang agar mata terlatih mengenalinya dalam kondisi apa pun.

**Contoh dalam Project:** Dalam `src/train.py`, data validasi dan data uji **tidak pernah** diberi augmentasi acak (`transform=None` di `02_training.ipynb` sel 16), supaya alat ukur evaluasi tetap konsisten.

**Hal yang Harus Dipahami:**
- Semua augmentasi karakter Mandarin harus *label-preserving* (tidak boleh membalik kiri-kanan/atas-bawah).
- Data uji versi bersih (`val_clean`) dipasangkan dengan versi tergeser buatan (`domain_shift_images` dengan dilasi 1 iterasi dan blur sigma `0,7`) untuk memilih bobot paling tangguh.

---

### 5. Arsitektur *Residual Network* (`ResNetCNN` vs CNN Biasa)
**Definisi:** Jaringan Konvolusional (*CNN*) mengekstraksi pola visual secara hierarkis dari tepi sederhana hingga bentuk karakter utuh, sementara *ResNet* menambahkan *skip connection* (jalan pintas penjumlahan input langsung ke output blok konvolusi).

**Intuisi:** Semakin dalam jaringan saraf biasa, sinyal gradien saat latihan semakin melemah dan model cenderung lebih mudah *overfit*. Jalan pintas membiarkan fitur penting mengalir lurus sehingga blok lapisan hanya perlu mempelajari "perubahan/koreksi kecil" (*residual*).

**Cara Kerja (`src/train.py` baris 130-204):**
1. **Stem:** `Conv2d(1->32, kernel 7x7, stride 2, padding 3)` + `BatchNorm2d` + `ReLU` + `MaxPool2d(3x3, stride 2, padding 1)` -> memperkecil gambar `64x64` ke fitur spasial awal berukuran `16x16` dengan 32 channel.
2. **4 Stage `BasicBlock`:** saluran fitur meningkat `32 -> 32 -> 64 -> 128 -> 256` (setiap pergantian stage menggunakan `stride=2` untuk mengecilkan peta fitur sambil menambah `Dropout2d` bertahap `0,0 -> 0,05 -> 0,10 -> 0,15`).
3. **Shortcut di `BasicBlock`:** bila dimensi atau stride berubah, jalur pintas memakai `Conv2d 1x1 + BatchNorm2d` agar dimensi cocok sebelum dijumlahkan (`out + self.shortcut(x)`).
4. **Head Klasifikasi:** `AdaptiveAvgPool2d(1)` meringkas tiap channel menjadi 1 angka rata-rata (`256` vektor fitur), diikuti `Flatten`, `Dropout(0.3)`, dan `Linear(256 -> 15)`.

**Contoh Sederhana:** Saat menyalin catatan sambil menyempurnakan ringkasan, jauh lebih mudah menyimpan salinan asli catatan lalu hanya menambahkan catatan koreksi di pinggirnya daripada menulis ulang seluruh buku dari nol di setiap bab.

**Contoh dalam Project:** Pada `src/train.py`, `BaselineCNN` melakukan `Flatten(128*8*8 = 8.192)` fitur sebelum lapisan linear, `ImprovedCNN` menggunakan `AdaptiveAvgPool2d(4)` menjadi `4.096` fitur, sedangkan `ResNetCNN` memangkasnya memakai `AdaptiveAvgPool2d(1)` menjadi hanya `256` fitur sehingga kepala klasifikatornya jauh lebih ringkas dan tahan overfitting.

**Hal yang Harus Dipahami:**
- `Dropout2d` menjatuhkan seluruh *channel/feature map* secara acak selama training (bukan piksel terpisah), efektif untuk gambar.
- Setiap `Conv2d` dalam `BasicBlock` dan `stem` diset `bias=False` karena diikuti langsung oleh `BatchNorm2d` yang sudah memiliki parameter penggeser (*bias/beta*).

---

### 6. Metrik Evaluasi *Proxy* Tanpa Kunci Jawaban (`src/proxy.py`)
**Definisi:** Metrik *proxy* adalah ukuran pengganti yang dapat dihitung secara lokal untuk memperkirakan kualitas generalisasi model ketika data evaluasi resmi (`validasi` atau `test`) tidak disertai label benar (*ground-truth*).

**Intuisi:** Kita tidak punya kunci jawaban ujian resmi Codabench di laptop. Jadi kita menguji model dengan cara "menyiksa" gambar yang kunci jawabannya kita punya (data validasi internal) agar tingkat kesulitannya setara dengan soal resmi, lalu mengukur seberapa ragu model pada soal resmi tanpa melihat kunci jawaban.

**Cara Kerja (`src/proxy.py`):**
1. **Stress Test (`style_transform`):** gambar validasi lokal ditransformasi sesuai `src/proxy_params.json` (`shear=18.0`, `dilate=1`). Parameter ini dikalibrasi hingga profilnya (`acc=0.9738`, `frac_conf<0.9=0.0581`) mendekati tingkat kesulitan data resmi (`v1 acc=0.92`, `frac_conf<0.9=0.1010`).
2. **Gaya Hybrid Berlabel (`blend_styles`):** dua gambar berkelas sama dari penulis berbeda dicampur (*alpha-blending*, contoh `alpha=0.5` di `02_training.ipynb` sel 28). Karena kelas keduanya sama, label aslinya tetap pasti benar, tetapi corak tulisannya baru.
3. **Entropi & Margin Probabilitas (`model_confidence`):** pada data resmi tanpa label, dihitung rata-rata entropi distribusi probabilitas dan margin (`prob_top1 - prob_top2`). Semakin kecil entropi dan semakin lebar margin, semakin tegas keputusan model—tanpa terkecoh oleh turunnya confidence mentah akibat *label smoothing*.

**Contoh Sederhana:** Jika belum punya kunci jawaban soal tryout resmi, kamu bisa menguji pemahamanmu dengan mengubah soal latihan lama menjadi lebih buram/susah (stress test), mencampur dua soal sejenis, dan mengecek seberapa cepat serta tegas kamu memilih antara pilihan A dan B (margin).

**Contoh dalam Project:** Di `02_training.ipynb` sel 29, fungsi `evaluate_proxies` membandingkan `v1 ImprovedCNN` dan `v2 ResNetCNN` sekaligus dalam satu laporan berisi `clean`, `stress`, `blend`, `official_entropy_mean`, dan `official_frac_undecided`.

**Hal yang Harus Dipahami:**
- Confidence mentah (`max(softmax)`) turun secara alami bila model dilatih dengan `label_smoothing=0.05`. Itu bukan tanda model bodoh, sehingga margin (`top1 - top2`) dan entropi lebih adil dipakai.

---

### 7. Ensemble Learning & *Test-Time Augmentation* (`TTA`)
**Definisi:** *Ensemble* menggabungkan probabilitas prediksi dari beberapa model yang berbeda (misal beberapa fold/seed) untuk menurunkan varians error. *Test-Time Augmentation (TTA)* memprediksi beberapa variasi kecil dari gambar uji yang sama, lalu merata-ratakan probabilitas seluruh varian tersebut.

**Intuisi:** Satu model bisa saja tergelincir pada kasus tulisan yang sangat miring. Jika 8 model memberi suara dan tiap gambar diperiksa dari 9 sudut/skala sedikit berbeda, tebakan ekstrem satu model akan dinetralkan oleh suara mayoritas yang stabil.

**Cara Kerja (`src/augment.py` & `src/train.py` `predict_proba`):**
1. `TTATransform(rotations=(-6.0, 0.0, 6.0), scales=(0.95, 1.0, 1.05))` membuat `3 x 3 = 9` varian per gambar (ketika `shifts=((0,0),)` default dipakai).
2. Untuk tiap gambar, seluruh model di daftar melakukan `softmax(logits)` pada setiap varian, lalu hasilnya dijumlahkan ke matriks `total` berukuran `(N, 15)`.
3. Matriks `total` dibagi `(len(models) * n_variants)` sehingga menghasilkan probabilitas rata-rata akhir, dan kelas terpilih adalah `argmax`.

**Contoh Sederhana:** Sebelum memastikan apakah karakter tulisan tangan itu `二` (dua) atau `三` (tiga), tiga orang juri memeriksanya sambil memiringkan kertas sedikit ke kiri dan kanan lalu berdiskusi mengambil suara rata-rata.

**Contoh dalam Project:** Di `models/inference_config_v2.json`, daftar 8 model (`all_checkpoints`: 5 fold CV + 3 seed `100%` data) dan konfigurasi TTA `9` varian telah disiapkan. Namun pada eksekusi terakhir `03_prediction_submission.ipynb` (yang menghasilkan `outputs/predictions/predictions.csv` dan `test_predictions_summary.json`), `use_tta` diset **`false`** dan `checkpoints` hanya berisi **`["resnet_fold1_best.pth"]`** (`n_models: 1`).

**Hal yang Harus Dipahami:**
- Jika 8 model x 9 varian TTA diaktifkan penuh, ada `72` inferensi per gambar; sedangkan mode aktif terakhir memakai `1 x 1 = 1` inferensi per gambar.

---

## 4. Main Topics & Deep Dive

### Topik 1: Struktur Multivariat Dataset & Eksplorasi Data (`01_eda.ipynb`, `data_test/`)

Berdasarkan output aktual `01_eda.ipynb` dan berkas `data_test/classes.csv`:
- **Ukuran & Kualitas Data Latih:** `10.500` baris di `train_labels.csv` dengan 5 kolom (`id`, `label`, `character`, `value`, `writer_id`). Hasil pemeriksaan kualitas menunjukkan **`0` missing values**, **`0` ID duplikat**, **`0` gambar rusak**, kecocokan 100% antara ID di CSV dan file PNG di folder latih, seluruhnya berukuran **`64 x 64` piksel**, **1 channel grayscale**, rentang nilai **`0` hingga `255`**, dan rata-rata piksel keseluruhan **`39,14`**.
- **Distribusi Kelas & Penulis:** Semua `15` kelas (label `0-14`) berisi tepat **`700` gambar per kelas**. Ada **`70` penulis unik** yang masing-masing menulis lengkap **15 kelas** (10 gambar per kelas = **`150` gambar per penulis**, simpangan baku = `0.0`).
- **Daftar Pemetaan 15 Kelas (`data_test/classes.csv`):**

| Label | Karakter | Nilai Angka | Pinyin | Arti | Bentuk Tradisional |
| :---: | :---: | :---: | :--- | :--- | :---: |
| 0 | 零 | 0 | líng | nol | - |
| 1 | 一 | 1 | yī | satu | - |
| 2 | 二 | 2 | èr | dua | - |
| 3 | 三 | 3 | sān | tiga | - |
| 4 | 四 | 4 | sì | empat | - |
| 5 | 五 | 5 | wǔ | lima | - |
| 6 | 六 | 6 | liù | enam | - |
| 7 | 七 | 7 | qī | tujuh | - |
| 8 | 八 | 8 | bā | delapan | - |
| 9 | 九 | 9 | jiǔ | sembilan | - |
| 10 | 十 | 10 | shí | sepuluh | - |
| 11 | 百 | 100 | bǎi | seratus | - |
| 12 | 千 | 1.000 | qiān | seribu | - |
| 13 | 万 | 10.000 | wàn | sepuluh ribu | 萬 |
| 14 | 亿 | 100.000.000 | yì | seratus juta | 億 |

- **Data Uji (`data_test/test/` & `sample_submission.csv`):** `2.902` citra PNG grayscale `64x64` tanpa label (`test_00001.png` s.d. `test_02902.png`), berpasangan dengan acuan `sample_submission.csv` (`2.902` baris, kolom `id,label`).

---

### Topik 2: Fitur Gaya Tulisan & Diagnosis *Domain Shift*

Pada `01_eda.ipynb` sel 27 (`style_features`), keempat fitur gaya untuk setiap gambar $I \in \{0, \dots, 255\}^{H \times W}$ didefinisikan sebagai berikut (dengan ambang biner $M_{r,c} = \mathbb{I}(I_{r,c} > 128)$):

1. **Rasio Tinta (*Ink Ratio*):**
   $$\text{ink} = \frac{1}{H \cdot W} \sum_{r=1}^{H} \sum_{c=1}^{W} M_{r,c}$$
   Mengukur proporsi piksel goresan terang terhadap total `4.096` piksel gambar.
2. **Jumlah Komponen Terhubung ($n_{\text{cc}}$):**
   Dihitung via `scipy.ndimage.label(mask, structure=ones(3,3))` menggunakan 8-ketetanggaan. Pada tulisan kursif yang saling tersambung, beberapa goresan bergabung menjadi satu objek sehingga $n_{\text{cc}}$ turun.
3. **Ketebalan Goresan ($\text{stroke\_w}$):**
   $$\text{stroke\_w} = 2 \cdot \max_{r,c} D(M)_{r,c}$$
   Di mana $D(M)$ adalah jarak Euclidean terdekat dari setiap piksel goresan menuju piksel latar `0` (`ndimage.distance_transform_edt`). Mengalikan jarak maksimum dari pusat garis ke tepi dengan angka $2$ menghasilkan perkiraan diameter/ketebalan goresan maksimum dalam satuan piksel.
4. **Tingkat Ketajaman (*Blur Variance*):**
   $$\text{blur} = \text{Var}(\nabla^2 I)$$
   Varians dari hasil filter Laplacian `ndimage.laplace(I)` (turunan kedua spasial). Gambar tajam bertepi tegas memiliki varians tinggi, sedangkan gambar kabur memiliki varians rendah.

---

### Topik 3: Transformasi Augmentasi & Transformasi Inferensi (`src/augment.py`)

#### A. Transformasi Affine dalam `StrongAugmentation._affine`
Untuk sudut rotasi $\theta \in [-15^\circ, 15^\circ]$, kemiringan $\phi \in [-12^\circ, 12^\circ]$, faktor skala $s \in [0,82, 1,20]$, serta pergeseran $(t_y, t_x)$ sebesar $\pm 10\%$ dari $(H, W)$, matriks transformasi `m` dihitung di `src/augment.py` baris 48-54 sebagai:

$$m = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix} \begin{bmatrix} 1 & \tan\phi \\ 0 & 1 \end{bmatrix} \begin{bmatrix} s & 0 \\ 0 & s \end{bmatrix}$$

Dengan pusat rotasi di $\mathbf{c} = \left(\frac{H-1}{2}, \frac{W-1}{2}\right)^T$, offset agar putaran berpusat di tengah karakter sebelum digeser $(t_y, t_x)$ adalah:

$$\text{offset} = \mathbf{c} - m\mathbf{c} + \begin{bmatrix} t_y \\ t_x \end{bmatrix}$$

*Catatan teoritis penting:* Karena `scipy.ndimage.affine_transform` menerapkan pemetaan koordinat terbalik (*inverse coordinate mapping* dari koordinat output ke input), matriks `m` tersebut memetakan posisi target kembali ke gambar asal. Batas gambar diisi nilai `0.0` (`mode="constant", cval=0.0`) agar konsisten dengan latar gelap gambar (`~0`).

#### B. Distorsi Elastis (`_elastic`), Morfologi, & Random Erasing (`_erase`)
- **Distorsi Elastis:** Menghasilkan dua medan acak seragam $U_x, U_y \sim \text{Uniform}(-1, 1)$ berukuran $(64, 64)$, dihaluskan oleh filter Gaussian bersimpangan $\sigma = 6,0$, lalu dikalikan faktor kekuatan $\alpha = 4,0$ untuk menggeser koordinat tiap piksel lewat interpolasi bilinear (`order=1`).
- **Morfologi Greyscale (`_morphology`):** Pada probabilitas `0,35` dilakukan *grey dilation* (`size=3`), dan jika tidak berdilasi, pada probabilitas `0,25` dilakukan *grey erosion* (`size=3`). Dilasi memperluas nilai piksel terang ke ketetanggaan $3\times 3$ (menebalkan goresan), sedangkan erosi mempersempitnya (menipiskan goresan).
- **Random Erasing (`_erase`):** Jika ada piksel terang (`img > 100`), memilih titik acak di kotak pembatas goresan lalu menolkan persegi acak berukuran $[4, 11] \times [4, 11]$ piksel (karena `rng.integers(4, 12)` eksklusif di batas atas).

---

### Topik 4: Perbandingan Tiga Arsitektur CNN (`src/train.py`)

| Aspek | `BaselineCNN` | `ImprovedCNN` (v1) | `ResNetCNN` (v2) |
| :--- | :--- | :--- | :--- |
| **Ekstraktor Fitur** | 3 blok tunggal (`Conv 3x3 -> BN -> ReLU -> MaxPool 2x2`) | 4 tahap *double conv* (`Conv 3x3 -> BN -> ReLU` x2 + `MaxPool` + `Dropout2d`) kecuali tahap ke-4 (`1` conv) | Stem `Conv 7x7 stride 2 -> BN -> ReLU -> MaxPool 3x3` + 4 stage masing-masing `2 BasicBlock` |
| **Lebar Channel** | `1 -> 32 -> 64 -> 128` | `1 -> 32 -> 64 -> 128 -> 256` | `1 -> 32 -> 32 -> 64 -> 128 -> 256` |
| **Dropout Spasial** | Tidak ada | `0.10, 0.15, 0.20` | `0.00, 0.05, 0.10, 0.15` |
| **Skip Connection** | Tidak ada | Tidak ada | Ada di setiap `BasicBlock` (termasuk proyeksi `1x1 Conv` bila `stride != 1` atau `in_ch != out_ch`) |
| **Pooling Akhir** | `MaxPool(2)` menghasilkan `8x8` | `AdaptiveAvgPool2d(4)` -> `4x4` | `AdaptiveAvgPool2d(1)` -> `1x1` |
| **Head Klasifikasi** | `Flatten (8.192) -> Linear(256) -> ReLU -> Dropout(0.3) -> Linear(15)` | `Flatten (4.096) -> Linear(512) -> ReLU -> Dropout(0.4) -> Linear(128) -> ReLU -> Dropout(0.2) -> Linear(15)` | `Flatten (256) -> Dropout(0.3) -> Linear(15)` |
| **Peran di Proyek** | Pembanding awal sederhana | Model versi 1 (`improved_cnn_best.pth`, skor validasi resmi `0,92`) | Model utama versi 2 (`resnet_fold1..5`, `resnet_final_seed*`) |

**Rumus di dalam `BasicBlock` (`src/train.py` baris 150-155):**
$$z = \text{Dropout2d}(\text{ReLU}(\text{BN}_1(\text{Conv}_1(x))))$$
$$h = \text{BN}_2(\text{Conv}_2(z))$$
$$y = \text{ReLU}(h + \text{Shortcut}(x))$$
Jika $s = 1$ dan $C_{\text{in}} = C_{\text{out}}$, maka $\text{Shortcut}(x) = x$. Jika tidak, $\text{Shortcut}(x) = \text{BN}(\text{Conv}_{1\times 1, \text{stride}=s}(x))$.

---

### Topik 5: Regularisasi, Optimasi, dan Pemilihan Checkpoint (`02_training.ipynb` & `src/train.py`)

1. **Cross-Entropy Loss dengan *Label Smoothing* (`LABEL_SMOOTHING = 0.05`):**
   Untuk $K = 15$ kelas dan label benar $y$, distribusi target lunak $q_k$ adalah:
   $$q_k = \begin{cases} 1 - \varepsilon + \frac{\varepsilon}{K}, & \text{jika } k = y \\ \frac{\varepsilon}{K}, & \text{jika } k \neq y \end{cases}$$
   Dengan $\varepsilon = 0,05$ dan $K = 15$, maka target kelas benar bukan `1,0000` melainkan $0,95 + \frac{0,05}{15} \approx 0,9533$, dan 14 kelas lainnya masing-masing bernilai $\frac{0,05}{15} \approx 0,0033$. Nilai loss batch dirumuskan sebagai $-\sum_{k=1}^K q_k \log p_k$, di mana $p_k = \text{softmax}(\text{logit})_k$.
   - *Tujuan:* Mencegah bobot/logit tumbuh tak terhingga untuk mengejar probabilitas `1,0` mutlak (mengurangi *overconfidence* dan *overfitting*), walaupun konsekuensinya probabilitas maksimum output ikut turun di bawah `1,0` dan `loss` memiliki batas minimum positif (sekitar `~0,31-0,32` pada riwayat training).
   - *Mari cek batas minimum teoretis label smoothing (teori standar):* Entropi target $H(q) = -(0,9533 \ln 0,9533 + 14 \times 0,0033 \ln 0,0033) \approx 0,236$, cocok sebagai batas bawah loss yang wajar jika model sangat yakin!

2. **Optimizer `AdamW`:**
   Dipakai dengan `lr = 2e-3` (`0,002`) dan `weight_decay = 1e-4` (`0,0001`), memisahkan *weight decay* (penalti agar bobot model tidak membesar ekstrem) dari pembaruan gradien adaptif.

3. **Cosine Annealing Scheduler dengan Linear Warmup (`02_training.ipynb` sel 22):**
   Untuk indeks epoch $e \in \{0, 1, \dots, E-1\}$ (dengan `E = 20` dan `warmup_epochs = 2`), pengali *learning rate* $\lambda(e)$ adalah:
   $$\lambda(e) = \begin{cases} \frac{e + 1}{2}, & \text{jika } e < 2 \\ \frac{1}{2}\left(1 + \cos\left(\pi \cdot \frac{e - 2}{18}\right)\right), & \text{jika } e \ge 2 \end{cases}$$
   - Epoch 1 ($e=0$): `lr = 0,002 * 0,5 = 0,001`.
   - Epoch 2 ($e=1$): `lr = 0,002 * 1,0 = 0,002` (puncak).
   - Epoch 3 s.d. 20 ($e=2 \dots 19$): meluruh halus mengikuti kurva kosinus menuju $0$.

4. **Kriteria Seleksi Checkpoint `combo` (`src/train.py` baris 427-433):**
   Untuk 5-fold CV, setiap akhir epoch dihitung:
   $$\text{score}_{\text{combo}} = 0,5 \cdot (\text{val\_acc} + \text{val\_acc\_shifted})$$
   Di mana `val_acc_shifted` diukur pada `domain_shift_images(X_va_f, dilate=1, blur_sigma=0.7)`. Jika `score_combo` naik melewati rekor terbaik, model disimpan ke `resnet_fold{k}_best.pth`. Jika selama `PATIENCE = 8` epoch berturut-turut tidak ada perbaikan skor, pelatihan berhenti lebih awal (*early stopping*), seperti yang terjadi pada Fold 2 (berhenti di epoch 19 karena skor terbaik tercapai di epoch 11, lalu epoch 12-19 = 8 epoch tanpa kenaikan melewati puncak ep 11).

---

### Topik 6: Metrik Proxy Tanpa Label (`src/proxy.py`)

1. **Entropi Shannon (`model_confidence` baris 68):**
   $$H(\mathbf{p}) = -\sum_{k=0}^{14} p_k \log(p_k + 10^{-12})$$
   - Jika semua probabilitas merata (`1/15`), entropi maksimal ($\ln 15 \approx 2,708$ nat), artinya model bingung total.
   - Jika satu kelas sangat dominan, entropi mendekati $0$.
2. **Margin Probabilitas (baris 72):**
   $$\text{margin} = p_{(1)} - p_{(2)}$$
   Selisih probabilitas kelas peringkat-1 ($p_{(1)}$) dengan peringkat-2 ($p_{(2)}$). Jika `margin < 0.5`, prediksinya masuk kategori ragu (`official_frac_undecided`).
3. **Alpha Blending (`blend_styles` baris 77-105):**
   Mengambil gambar $A$ milik penulis $w_i$ dan gambar $B$ milik penulis lain $w_j \neq w_i$ pada **kelas karakter yang sama**, lalu menggabungkannya:
   $$I_{\text{blend}} = \text{clip}\big((\alpha A + (1 - \alpha) B) \cdot 255,\ 0,\ 255\big)$$
   Default fungsi menggunakan $\alpha = 0,4$ (`02_training.ipynb` sel 28 menggunakan `alpha = 0.5`).

---

## 5. Practical Implementation

### Alur Kerja Sistem End-to-End

```
[Exploratory Data Analysis: 01_eda.ipynb]
   Input : train_labels.csv (10.500), classes.csv (15), gambar latih & data_validasi
   Proses: Cek kualitas -> Distribusi kelas/penulis -> Hist intensitas -> Style features (ink, stroke_w, blur, n_cc)
   Output: Visualisasi EDA (tertanam di sel output notebook) & kesimpulan desain v2

[Training & Evaluasi: 02_training.ipynb + src/{augment,train,proxy}.py]
   Input : 10.500 citra (64x64 uint8) + label + writer_id
   Proses:
     1) Split GroupShuffleSplit (80:20) & 5-Fold GroupKFold (56 writer vs 14 writer)
     2) Bentuk data shifted validasi (dilate=1, blur=0.7)
     3) Training ResNetCNN (AdamW, Cosine Warmup, Label Smoothing 0.05, combo score)
     4) Evaluasi Proxy (stress_transform, blend_styles, entropy/margin pada validasi resmi)
     5) Training 3 model final pada 100% data (seed 42, 143, 244, 20 epoch)
   Output: 8 checkpoint (.pth) + 8 file (*_history.json) di folder models/

[Inference & Submission: 03_prediction_submission.ipynb + src/{data_utils,predict}.py]
   Input : models/inference_config_v2.json + data_test/test/ (2.902 PNG) + sample_submission.csv
   Proses:
     1) Muat checkpoint sesuai config['checkpoints'] (saat ini: resnet_fold1_best.pth)
     2) Baca 2.902 PNG -> (2902, 64, 64) -> /255.0 -> (1, 64, 64) di RTX 2050
     3) predict_proba(..., tta=None karena use_tta=false) -> argmax & confidence
     4) Validasi ID, kolom ['id','label'], tipe int, rentang 0-14, tidak ada null/duplikat
   Output: outputs/predictions/predictions.csv -> dikemas ke root ZIP outputs/predictions/submission.zip
           + ringkasan outputs/test_predictions_summary.json
```

### Pemetaan Fungsi Modul `src/`
- **`src/data_utils.py`:** Mendefinisikan konstanta (`IMG_SIZE=64`, `NUM_CLASSES=15`, `RANDOM_SEED=42`), peta kelas bawaan `DEFAULT_CLASSES`, pembaca citra `load_single_image`, praproses normalisasi `preprocess_for_model` / `preprocess_single_image`, dan validator ketat `validate_submission_csv`.
- **`src/augment.py`:** Implementasi kelas `StrongAugmentation` (augmentasi pelatihan) dan `TTATransform` (generasi varian putaran/skala/geser saat uji).
- **`src/train.py`:** Implementasi `ChineseCharDataset`, `SimpleAugmentation`, tiga model (`BaselineCNN`, `ImprovedCNN`, `ResNetCNN` + `BasicBlock`), fungsi training standar (`train_model`) vs berbantuan shifted validation (`train_model_enhanced`), loader checkpoint (`load_model`), pembangkit data tergeser (`domain_shift_images`), serta inferensi `predict_proba`.
- **`src/proxy.py` & `src/proxy_params.json`:** Implementasi metrik pengganti tanpa label resmi (`style_transform`, `model_confidence`, `blend_styles`, `evaluate_proxies`, `format_report`).
- **`src/predict.py`:** Helper praktis (`predict_folder`, `save_predictions`, `create_submission_zip`) yang memanggil `validate_submission_csv` sebelum membungkus ZIP.

### Catatan Kejujuran Kode & Perbedaan Antar-Berkas (Wajib Diketahui!)
Berdasarkan pemeriksaan seluruh file di dalam folder `Final Project`, ditemukan beberapa perbedaan dan keterbatasan teknis aktual:

1. **Perbedaan `README.md` vs Konfigurasi Aktual `inference_config_v2.json`:**
   - `README.md` menuliskan seolah `03_prediction_submission.ipynb` memuat **8 model ensemble** dan memakai **TTA**.
   - Namun isi aktual `models/inference_config_v2.json` dan output eksekusi `03_prediction_submission.ipynb` menunjukkan konfigurasi aktif adalah **1 model (`resnet_fold1_best.pth`, `n_models: 1`)** dengan **`use_tta: false`** (alasan di kolom `notes`: konfigurasi ringan target akurasi `~0.83-0.85`). Kedelapan model tersimpan di `models/` dan terdaftar di kunci `all_checkpoints`.
2. **Bug Implementasi pada `src/augment.py` Baris 120:**
   - Di dalam `StrongAugmentation.__call__`, baris `103-118` memodifikasi variabel `out` melalui `_affine`, `_elastic`, `_morphology`, blur, dan `_erase`. Namun pada baris `120` tertulis:
     `f = img.astype(np.float32)` (mengambil kembali gambar asli `img`, **bukan** `out`!) lalu fungsi mengembalikan `np.clip(f, 0, 255)`.
   - Artinya, pada kondisi file `src/augment.py` yang tersimpan saat ini, keluaran `StrongAugmentation.__call__` hanya menerapkan perubahan kontras, kecerahan, dan noise Gaussian terhadap `img`, sedangkan hasil perubahan geometri/morfologi di `out` tertimpa oleh baris 120. (Tidak diketahui apakah file `src/augment.py` diedit setelah training checkpoint selesai atau sejak training berlangsung, karena sel kode `02_training.ipynb` saat ini berisi error lingkungan `ModuleNotFoundError: No module named 'torch'`.)
3. **Sel Error pada `02_training.ipynb` dan File Referensi yang Tidak Ada di Folder:**
   - Output tersimpan di sel 2 `02_training.ipynb` menunjukkan `ModuleNotFoundError: No module named 'torch'`, sehingga sel 4–44 belum memuat log output yang tercetak ulang di `.ipynb`, meskipun delapan file `.pth` dan delapan file `*_history.json` sudah ada di `models/` dan sukses dievaluasi di `03_prediction_submission.ipynb` menggunakan GPU `NVIDIA GeForce RTX 2050`.
   - Folder `data_latih/`, `data_validasi/`, serta folder `outputs/figures/` dan `outputs/metrics/` (`confusion_matrix_v2.png`, `metrics_summary_v2.json`, dll.) tidak tersedia secara fisik di dalam `Final Project` saat ini (kemungkinan diabaikan oleh `.gitignore` atau dipisahkan). Catat bahwa `src/data_utils.py` pada salinan repositori ini telah disederhanakan untuk inferensi (`DATA_DIR = TEST_DIR`), berbeda dengan `01_eda.ipynb` dan `02_training.ipynb` yang masih mengimpor fungsi `TRAIN_IMG_DIR`, `load_labels`, dan `load_images_and_labels` (yang sudah tidak ada di `src/data_utils.py` versi saat ini).
4. **Ketiadaan Bukti Skor Codabench & File PPT Lokal di Folder:**
   - Angka skor akhir Codabench (`0,8401` Peringkat 15) tidak tersimpan di berkas mana pun dalam folder `Final Project`, melainkan hanya bersumber dari tangkapan layar leaderboard yang diunggah pengguna di luar folder (di folder hanya tertulis perkiraan target `~0.83-0.85` di `models/inference_config_v2.json`). Tidak ada file `.ppt`/`.pptx` fisik di dalam folder `Final Project`.

---

## 6. Results & Analysis

### A. Hasil Diagnosis Model v1 (`02_training.ipynb` Sel 0 & `src/proxy_params.json`)

| Kelompok Evaluasi | Jumlah Gambar ($n$) | Fraksi Confidence < 0,9 | Akurasi | Sumber Data di Folder |
| :--- | :---: | :---: | :---: | :--- |
| Penulis yang sudah dilihat model (train) | 8.400 | 0,52% | 0,9988 | Tabel markdown `02_training.ipynb` sel 0 |
| Penulis yang belum dilihat model (held-out) | 2.100 | 0,76% | 0,9962 | Tabel markdown `02_training.ipynb` sel 0 |
| Data validasi resmi Codabench (v1) | 2.466 | 10,10% | 0,9200 | `02_training.ipynb` sel 0 & `src/proxy_params.json` |
| Kalibrasi *Stress Test* v1 (`shear=18.0, dilate=1`) | - | 0,0581 (5,81%) | 0,9738 | `src/proxy_params.json` |

*Interpretasi:* Penurunan dari `0,9962` ke `0,9200` disertai lonjakan ketidakpastian (`conf < 0,9`) sekitar **13 kali lipat** (`0,76% -> 10,10%`). Hal ini menjadi bukti terkuat bahwa akar masalah v1 adalah ketidakmampuan menghadapi gaya tulis baru yang tebal dan kursif.

### B. Rekapitulasi Pelatihan 8 Model `ResNetCNN` (`models/*_history.json`)

| Berkas Riwayat | Skema Data | Epoch Dijalankan | Epoch Terbaik (`combo` / `clean`) | `val_acc` Terbaik | `val_acc_shifted` di Epoch Terbaik | `val_loss` Minimum |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `resnet_fold1_history.json` | GroupKFold Fold 1 | 20 | Epoch 12 | 0,9952 | 0,9943 | 0,3288 |
| `resnet_fold2_history.json` | GroupKFold Fold 2 | 19 (Early Stop) | Epoch 11 | 0,9986 | 0,9976 | 0,3181 |
| `resnet_fold3_history.json` | GroupKFold Fold 3 | 20 | Epoch 17 | 0,9929 | 0,9929 | 0,3341 |
| `resnet_fold4_history.json` | GroupKFold Fold 4 | 20 | Epoch 15 | 0,9962 | 0,9933 | 0,3277 |
| `resnet_fold5_history.json` | GroupKFold Fold 5 | 20 | Epoch 20 (`combo`=0,9960; ep 17 `val_loss` min & shifted=0,9952) | 0,9962 | 0,9957 (ep 20) / 0,9952 (ep 17) | 0,3271 |
| **Rata-rata 5-Fold CV** | Evaluasi `unseen writers` | - | - | **0,9958 (99,58%)** | **0,9948 (99,48%)** *(di ep 17 fold 5: 99,47%)* | - |
| `resnet_final_seed42_history.json` | 100% Train (70 writer) | 20 | Epoch 17 | 0,9995 *(eval train)* | - | 0,3154 |
| `resnet_final_seed143_history.json` | 100% Train (70 writer) | 20 | Epoch 18 | 0,9997 *(eval train)* | - | 0,3141 |
| `resnet_final_seed244_history.json` | 100% Train (70 writer) | 20 | Epoch 15 | 0,9997 *(eval train)* | - | 0,3152 |

*Cara Membaca & Insight:*
1. Seluruh fold bertahan di atas **`99,29%`** baik pada citra asli (`clean`) maupun citra yang dipertebal serta diblur (`shifted`). Selisih rata-rata `clean` dan `shifted` hanya sekitar `0,1%`.
2. Nilai `val_loss` konvergen di kisaran `0,318 - 0,334` pada Fold 1–5 dan tidak turun mendekati nol karena efek `label_smoothing = 0,05`.
3. **Hati-hati interpretasi 3 model final (`seed 42, 143, 244`):** Karena pada `02_training.ipynb` sel 34 parameter `val_loader` diisi `final_loader` (`images` penuh), nilai `0,9995 - 0,9997` merupakan akurasi pada **data latih sendiri** (*in-sample*), bukan akurasi pada penulis baru!

### C. Hasil Prediksi Data Uji (`outputs/test_predictions_summary.json` & `03_prediction_submission.ipynb`)

- **Konfigurasi eksekusi:** 1 model (`resnet_fold1_best.pth`, epoch 12), `use_tta = false`, dijalankan di GPU `NVIDIA GeForce RTX 2050`.
- **Total gambar uji:** **`2.902`** (`test_00001` s.d. `test_02902`), seluruh ID cocok dengan `sample_submission.csv`, 0 nilai kosong, 0 duplikat.
- **Statistik Keyakinan Model:**
  - *Mean confidence:* **`0,8238`**
  - *Median confidence:* **`0,9407`**
  - *Proporsi confidence < 0,9:* **`38,80%`** (sekitar `1.126` gambar)
  - *Makna perbedaan Mean vs Median:* Median yang jauh lebih tinggi daripada rata-rata (`0,9407` vs `0,8238`) menandakan distribusi confidence miring ke kiri (*left-skewed*): separuh lebih data uji ditebak dengan sangat yakin (`>= 94%`), sementara sekelompok gambar sulit (tulisan sangat kursif/cair) menarik nilai rata-rata turun cukup jauh.

- **Sebaran Prediksi 15 Kelas pada 2.902 Data Uji (`outputs/test_predictions_summary.json`):**

| Label | 0 (零) | 1 (一) | 2 (二) | 3 (三) | 4 (四) | 5 (五) | 6 (六) | 7 (七) | 8 (八) | 9 (九) | 10 (十) | 11 (百) | 12 (千) | 13 (万) | 14 (亿) | **Total** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Jumlah Prediksi** | 34 | 339 | 346 | 304 | 273 | 126 | 372 | 202 | 193 | 137 | 297 | 110 | 60 | 94 | 15 | **2.902** |
| **Proporsi (%)** | 1,17 | 11,68 | 11,92 | 10,48 | 9,41 | 4,34 | 12,82 | 6,96 | 6,65 | 4,72 | 10,23 | 3,79 | 2,07 | 3,24 | 0,52 | **100%** |

*Keterbatasan:* Karena kunci label data uji (`2.902` citra) dipegang Codabench dan tidak ada di lokal, kita tidak bisa mengetahui apakah ketimpangan kelas prediksi ini (banyak kelas `6, 2, 1, 3, 10` dan sangat sedikit kelas `14` dan `0`) berasal dari distribusi asli soal ujian atau karena bias kesalahan tebak model 1-fold tanpa TTA terhadap tulisan kursif tertentu.

---

## 7. Important Terminologies

| Istilah | Definisi | Fungsi / Peran dalam Proyek |
| :--- | :--- | :--- |
| **`writer_id`** | Identitas unik tiap penulis tangan (total 70 penulis di data latih). | Dasar pengelompokan saat split data agar penulis latih dan validasi terpisah. |
| ***Writer Leakage*** | Kondisi sampel dari penulis yang sama masuk ke train dan val sekaligus. | Membuat skor validasi lokal tampak palsu lebih tinggi dari kemampuan sebenarnya. |
| **`GroupKFold`** | Validasi silang $K$-lipatan yang mengelompokkan sampel berdasarkan ID grup (`writer_id`). | Menghasilkan 5 model berbeda dan evaluasi OOF bebas kebocoran penulis. |
| ***Domain Shift*** | Perbedaan distribusi karakteristik gaya antara data latih dan data evaluasi resmi/uji. | Penyebab turunnya skor model v1 (`0,9962` -> `0,9200`). |
| ***Ink Ratio*** | Proporsi piksel goresan terang (`> 128`) terhadap total piksel gambar. | Metrik EDA kuantitatif untuk membandingkan kepadatan tinta data latih vs validasi. |
| ***Distance Transform*** | Jarak setiap piksel putih ke tepi latar hitam terdekat (`stroke_w = 2 * dt.max()`). | Mengukur ketebalan maksimum goresan tulisan tangan. |
| **`n_cc`** | Jumlah komponen piksel terang yang terhubung (`connected components`). | Penanda tulisan kursif; tulisan menyambung membuat `n_cc` turun. |
| ***Laplacian Variance*** | Varians hasil turunan spasial orde-2 pada gambar. | Mengukur tingkat ketajaman vs kekaburan (*blur*) citra. |
| ***Shear*** | Transformasi kemiringan jajaran genjang (sejajar sumbu horisontal). | Mensimulasikan tulisan tangan miring/kursif pada `StrongAugmentation` & stress test. |
| ***Morphology (Dilation/Erosion)*** | Operasi perluasan atau pengikisan intensitas piksel dalam jendela $3\times 3$. | Menebalkan atau menipiskan goresan untuk simulasi variasi kuas/pena. |
| ***Skip Connection*** | Jalur pintas penjumlahan langsung input blok ke output lapisan konvolusi. | Mencegah degradasi gradien pada `ResNetCNN`. |
| **`AdaptiveAvgPool2d(1)`** | Pooling yang merata-ratakan seluruh peta spasial tiap channel menjadi $1\times 1$. | Merangkum 256 peta fitur menjadi vektor 256-dimensi yang hemat parameter. |
| ***Label Smoothing*** | Melunakkan label target biner (`1` menjadi `0,95 + eps/K`). | Mengurangi *overconfidence* dan mencegah *overfitting* pada label latih. |
| ***Cosine Warmup*** | Menaikkan `lr` secara linear di awal, lalu menurunkan mengikuti kurva kosinus. | Menstabilkan awal latihan dan memperhalus konvergensi di akhir epoch. |
| ***Combo Score*** | Rata-rata merata (`0,5 * (val_acc + val_acc_shifted)`). | Kriteria memilih checkpoint terbaik yang kuat di data bersih maupun tergeser. |
| ***Proxy Metric*** | Ukuran pengganti lokal yang terkalibrasi ketika label asli data evaluasi tidak tersedia. | Mengevaluasi dan membandingkan model v1 vs v2 secara objektif di laptop. |
| **Entropi & Margin** | Ukuran ketidakpastian sebaran peluang & selisih $p_{(1)} - p_{(2)}$. | Menilai ketegasan tebakan model pada data resmi tanpa terpengaruh *label smoothing*. |
| ***TTA*** | *Test-Time Augmentation* (rata-rata probabilitas dari beberapa variasi gambar uji). | Meningkatkan ketahanan prediksi saat inferensi (rotasi ±6° x skala `0,95/1/1,05`). |

---

## 8. Relationships Between Topics

Seluruh bagian proyek membentuk rantai sebab-akibat yang saling bergantung:

1. **Karakteristik Data (`01_eda.ipynb`) -> Aturan Pembagian (`02_training.ipynb`):** Fakta bahwa tiap penulis dari 70 writer menulis seluruh 15 karakter memaksa digunakannya `GroupShuffleSplit` & `GroupKFold`, bukan `train_test_split` acak.
2. **Analisis Gaya (`ink, stroke_w, n_cc`) + Diagnosis v1 (`10,10%` ragu) -> Desain `StrongAugmentation` & `ResNetCNN`:** Karena v1 gagal akibat variasi ketebalan dan gaya kursif, v2 menggabungkan augmentasi affine/elastis/morfologi/blur/erasing dengan arsitektur residual yang memakai *skip connection* dan `Dropout2d`.
3. **Penggunaan `Label Smoothing` (`0,05`) -> Kebutuhan Entropi & Margin di `src/proxy.py`:** Karena *label smoothing* memang sengaja menurunkan nilai maksimum softmax (`confidence`), menilai model tidak boleh hanya melihat *confidence* tinggi, melainkan menggunakan margin top-1 vs top-2, entropi, serta *stress test* (`style_transform`) dan *blend_styles*.
4. **Ketahanan *Domain Shift* -> Skor `combo`:** Karena tujuan akhirnya adalah skor di Codabench (bukan di tulisan rapi saja), pemilihan checkpoint tidak mengandalkan `val_acc` murni melainkan keseimbangan 50:50 dengan `val_acc_shifted`.
5. **Pengaturan Aktif `inference_config_v2.json` -> Hasil di `outputs/test_predictions_summary.json`:** Meskipun training telah menyiapkan 8 model (5 fold + 3 full-data) dan TTA 9 varian, setelan inferensi ringan 1 model (`resnet_fold1_best.pth`, tanpa TTA) menjelaskan mengapa output test mencantumkan target kisaran `0,83 - 0,85` dengan `38,80%` sampel ber-confidence `< 0,9`.

---

## 9. Frequently Asked Questions

**Q1: Kenapa gambar latih tidak dilakukan inversi warna (latar putih tulisan hitam)?**
Karena `01_eda.ipynb` sel 24 membuktikan rata-rata intensitas piksel seluruh data `10.500` gambar hanya `39,14` (latar gelap mendekati `0`, goresan terang mendekati `255`). Normalisasi seragam cukup dibagi `255,0`, dan latar `0` sangat nyaman saat `ndimage.affine_transform` mengisi area tepi baru dengan `cval=0.0` tanpa menimbulkan garis batas putih buatan.

**Q2: Mengapa flip horizontal dan vertikal dilarang keras di proyek ini?**
Berbeda dengan klasifikasi foto kucing atau mobil, karakter tulisan Mandarin bersifat asimetris dan bergantung pada arah serta posisi goresan. Membalik huruf secara horizontal atau vertikal menghasilkan bentuk yang bukan lagi huruf Mandarin yang valid atau berisiko mengacaukan struktur antar-karakter.

**Q3: Kenapa tidak langsung memakai 100% data latih sejak awal saja?**
Jika tidak menyisakan kelompok penulis untuk validasi (*held-out*), kita tidak memiliki cara jujur untuk mengukur kemampuan model menghadapi penulis baru dan mendeteksi *overfitting*. Karena itu di `02_training.ipynb` terlebih dahulu dijalankan `GroupShuffleSplit` dan `5-Fold GroupKFold` untuk mendapatkan skor validasi jujur dan menentukan `EPOCHS = 20`, baru kemudian 3 model final (`seed 42, 143, 244`) dilatih pada 100% data.

**Q4: Kenapa nilai *loss* validasi di `*_history.json` mentok di kisaran `0,32` dan tidak turun ke `0,01`?**
Karena training memakai `CrossEntropyLoss(label_smoothing=0.05)`. Target jawaban benarnya diturunkan dari `1,0` menjadi `~0,9533` dan kelas lain diberi target `~0,0033`. Secara matematis, nilai entropi dari distribusi target ini sendiri sudah bernilai positif (~0,24), sehingga meskipun akurasinya `99,86%`, loss memang tidak akan pernah menyentuh `0,0`.

**Q5: Apa beda `val_acc_shifted` (`domain_shift_images`) dengan `stress_acc` (`style_transform`)?**
Keduanya sama-sama memodifikasi gambar validasi internal, namun fungsinya berbeda:
- `domain_shift_images` (`dilate=1, blur_sigma=0.7`) dipakai **saat loop training setiap epoch** untuk memilih checkpoint terbaik lewat skor `combo`.
- `style_transform` (`shear=18.0, dilate=1` sesuai kalibrasi `proxy_params.json`) dipakai **setelah training selesai** sebagai tolok ukur perbandingan lintas model (misal v1 vs v2) yang tingkat kesulitannya disetarakan dengan hasil validasi resmi.

**Q6: Mengapa di `models/` ada 8 file `.pth`, tetapi `test_predictions_summary.json` hanya menyebut `resnet_fold1_best.pth`?**
Di `models/inference_config_v2.json`, terdapat konfigurasi aktif `checkpoints: ["resnet_fold1_best.pth"]` dan `use_tta: false` yang dipilih sebagai konfigurasi ringan (target `~0.83-0.85`). Seluruh 8 model tetap tersimpan rapi pada daftar `all_checkpoints` sehingga dapat diaktifkan kembali kapan saja bila ingin menjalankan inferensi ensemble penuh.

---

## 10. Self-Assessment

Cobalah jawab seluruh pertanyaan di bawah ini tanpa melihat kunci jawaban terlebih dahulu.

### Soal Latihan
1. **(Definisi)** Jelaskan apa yang dimaksud dengan *writer leakage* pada dataset tulisan tangan, dan mengapa *random split* standar memicu masalah ini pada dataset yang memiliki 70 `writer_id`?
2. **(Pemahaman Konsep)** Mengapa metrik *raw confidence* (probabilitas maksimum softmax) tidak adil digunakan sebagai satu-satunya pembanding antara dua model apabila salah satu atau keduanya dilatih dengan `label_smoothing = 0.05`? Metrik pengganti apa yang dipakai di `src/proxy.py`?
3. **(Analisis Data)** Pada `02_training.ipynb` sel 0 tercatat akurasi validasi internal v1 `0,9962` (`conf < 0,9` sebesar `0,76%`) dan validasi resmi `0,9200` (`conf < 0,9` sebesar `10,10%`). Jelaskan dua kesimpulan penting yang bisa ditarik dari empat angka tersebut!
4. **(Perhitungan Sederhana)** Diketahui pada Fold 4 `GroupKFold`, pada epoch ke-15 diperoleh `val_acc = 0,9962` dan `val_acc_shifted = 0,9933`. Berapakah skor `combo` yang dicatat oleh `train_model_enhanced`? Dan jika `LABEL_SMOOTHING = 0,05` untuk `NUM_CLASSES = 15`, berapa nilai target probabilitas lunak $q_k$ untuk kelas yang benar?
5. **(Implementasi Kode)** Perhatikan file `src/augment.py`. Sebutkan dua langkah penting agar gambar dari dataset masuk ke `ResNetCNN` dengan format yang benar, serta jelaskan anomali kode yang terjadi pada baris `120` fungsi `StrongAugmentation.__call__`!
6. **(Evaluasi Kritis)** Pada `models/resnet_final_seed143_history.json` tercatat `val_acc = 0,9997`. Bolehkah angka `99,97%` ini dilaporkan kepada dosen sebagai bukti bahwa model final jauh lebih akurat pada penulis baru dibanding rata-rata 5-Fold CV (`99,58%`)? Jelaskan alasan teknisnya dari kode `02_training.ipynb` sel 34!

---

### Kunci Jawaban & Pembahasan

1. **Jawaban No. 1:**
   *Writer leakage* adalah bocornya contoh tulisan dari penulis yang sama ke data latih dan validasi secara bersamaan. Karena di dataset ini setiap dari 70 penulis menggambar lengkap 15 kelas (150 gambar/orang), *random split* per gambar akan memasukkan ~80% tulisan orang X ke train dan ~20% tulisan orang X ke validasi. Akibatnya model bisa menebak karakter berdasar ciri gaya pribadi penulis X, bukan menggeneralisasi pola karakter ke penulis baru. Solusinya adalah `GroupShuffleSplit` dan `GroupKFold(groups=writer_ids)`.

2. **Jawaban No. 2:**
   Karena `label_smoothing = 0.05` memaksa model memprediksi probabilitas target kelas benar sebesar `0,9533` alih-alih `1,0000`, sehingga nilai *confidence* mentah model yang terlatih dengan regularisasi ini akan turun secara alami meski prediksinya benar. Metrik penggantinya di `src/proxy.py` adalah **entropi Shannon** dan **margin probabilitas** ($p_{(1)} - p_{(2)}$), ditambah metrik berlabel *stress test* (`style_transform`) dan *style blend* (`blend_styles`).

3. **Jawaban No. 3:**
   (a) Penurunan dari `0,9962` ke `0,9200` **bukan** disebabkan oleh bug format file submission atau salah pemetaan ID, melainkan karena data resmi jauh lebih sulit (ketidakpastian model melonjak ~13x lipat dari `0,76%` menjadi `10,10%`). (b) Model v1 hanya dilatih dengan noise sederhana sehingga belum kebal terhadap perbedaan gaya tulisan tebal dan menyambung (kursif) di data resmi (*domain shift*).

4. **Jawaban No. 4:**
   - Skor `combo` = $0,5 \times (0,9962 + 0,9933) = 0,5 \times 1,9895 = 0,99475$ (~`0,9948`).
   - Target kelas benar = $1 - 0,05 + \frac{0,05}{15} = 0,95 + 0,00333 = 0,9533$ (4 desimal).

5. **Jawaban No. 5:**
   Dua langkah penting: (1) gambar dibaca sebagai `uint8` `(64, 64)` terlebih dahulu saat augmentasi (karena morfologi dan blur bekerja pada rentang `0-255`), lalu (2) dinormalisasi dibagi `255,0` bertipe `float32` menjadi `(1, 64, 64)`.
   Anomali baris `120` `src/augment.py`: meski baris `103-118` mengolah variabel `out`, baris `120` justru menulis `f = img.astype(np.float32)` alih-alih `out.astype(np.float32)`, sehingga hasil return di baris `128` (`np.clip(f, ...)`) menimpa transformasi `out` dan hanya mengembalikan `img` dengan variasi kontras, kecerahan, dan noise.

6. **Jawaban No. 6:**
   **Tidak boleh.** Pada `02_training.ipynb` sel 34, panggilan `train_model_enhanced` mengisi kedua argumen `train_loader=final_loader` dan `val_loader=final_loader` (karena 100% dari 70 penulis dipakai untuk melatih model final). Artinya metrik `val_acc = 0,9997` tersebut sejatinya adalah evaluasi pada data latihnya sendiri (*in-sample training accuracy*), bukan evaluasi pada penulis yang belum dilihat.

---

## 11. Final Review / Cheat Sheet

- **Dataset:** `10.500` latih (`15 kelas x 700`, `70 penulis x 150`), `2.902` uji (`data_test/test/`), `64 x 64` grayscale, latar gelap (`mean 39,14`) -> praproses `/ 255.0`.
- **Gap v1:** `ImprovedCNN` + noise -> `0,9962` internal (`0,76%` `<0,9`) vs **`0,9200`** validasi resmi (`10,10%` `<0,9`, naik ~13x) akibat gaya tulisan tebal/kursif.
- **Solusi v2:**
  - Split adil: `GroupShuffleSplit` & `5-Fold GroupKFold(groups=writer_id)`.
  - Augmentasi target: Affine (`±15°`, `±10%`, `0,82-1,2x`, shear `±12°`), Elastis (`4/6`), Dilasi/Erosi `3x3`, Blur, Random Erasing, **NO Flip**.
  - Arsitektur: `ResNetCNN` (`Stem 7x7` + `4 stage BasicBlock (32-64-128-256)` + `AdaptiveAvgPool2d(1)` + `Dropout(0,3)` + `Linear(256->15)`).
  - Training: `AdamW (lr=2e-3, wd=1e-4)`, `Cosine + 2 epoch warmup`, `CrossEntropy(label_smoothing=0,05)`, `20 epoch`, `batch 128`, seleksi `0,5 * (val_acc + val_acc_shifted)`.
- **Hasil CV & Test di Folder:**
  - 5-Fold CV rata-rata: `clean 99,58%`, `shifted 99,47%-99,48%` (semua fold `>= 99,29%`).
  - 3 Model Final 100% data: `99,95% - 99,97%` *(wajib diingat: eval di data latih!)*.
  - Prediksi Test (`2.902` citra, mode aktif 1 model `resnet_fold1_best.pth` tanpa TTA): `mean conf 0,8238`, `median 0,9407`, **`38,80% < 0,9`**, target config `~0,83-0,85`.
- **Kesalahan Pemahaman yang Harus Dihindari:**
  1. Menganggap `val_acc` pada `resnet_final_seed*.json` adalah akurasi pada data baru (padahal itu evaluasi pada `final_loader` / data latih).
  2. Menganggap `submission.zip` saat ini memakai 8 model + TTA sesuai `README.md` (faktanya `inference_config_v2.json` aktif memakai 1 model `resnet_fold1_best.pth` dengan `use_tta: false`).
  3. Menganggap *confidence* lebih rendah akibat *label smoothing* berarti akurasi model lebih buruk.
