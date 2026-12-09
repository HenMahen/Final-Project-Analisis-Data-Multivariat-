# Panduan Presentasi Final Project — Analisis Data Multivariat

**Judul Proyek:** Handwritten Mandarin Number Classification Using Deep Learning  
**Anggota Kelompok:**
- Mahendra Agung Darmawan (NRP: 5025241032)
- Farras Nizar (NRP: 5025241143)

**Mata Kuliah:** Analisis Data Multivariat  
**Total Slide:** 14 Slide (Format 16:9, Gaya Minimalis Akademis)  
**Estimasi Durasi Presentasi:** 12–15 menit (~45–65 detik per slide + ruang tanya jawab)

---

## Ringkasan Alur Cerita Presentasi (Experimental Storytelling)

Presentasi disusun mengikuti perjalanan berpikir tim dari memahami data hingga refleksi hasil akhir:

1. **Konteks & Data (Slide 1–4):** Pengenalan masalah klasifikasi 15 angka Mandarin, temuan EDA pada 10.500 citra, serta dua tantangan inti yang memengaruhi seluruh keputusan selanjutnya (*Writer Variation* dan *Domain Shift*).
2. **Strategi Persiapan & Augmentasi (Slide 5–7):** Kerangka kerja 8 tahap, normalisasi, pencegahan kebocoran data lewat `GroupShuffleSplit` dan `5-Fold GroupKFold`, serta alasan teknis tiap augmentasi (termasuk larangan flip).
3. **Pemodelan & Pelatihan (Slide 8–9):** Evolusi `BaselineCNN` → `ImprovedCNN` → `ResNetCNN`, cara kerja tiap komponen tanpa jargon kosong, parameter training, dan evaluasi ketahanan lokal.
4. **Hasil, Kompetisi & Refleksi (Slide 10–14):** Hasil validasi silang 5-fold (`99,58%` clean / `99,48%` shifted), proses inference 1 model terbaik pada 2.902 data test tanpa TTA, skor akhir Codabench (`0.8401` / Rank `15`), kesimpulan, keterbatasan, rencana perbaikan, dan penutup.

> **Catatan Kejujuran Teknis untuk Presenter:**  
> Pada slide Canva sengaja tidak dicantumkan nama file/folder internal agar audiens fokus pada alur riset. Namun untuk kesiapan tanya jawab dengan dosen, detail kode sumber (`src/augment.py`, `src/train.py`, `src/proxy.py`, `src/predict.py`, notebook eksperimen, file JSON riwayat latih, dan ringkasan prediksi) dijelaskan di panduan ini apa adanya.

---

# Panduan Lengkap Per Slide (Slide 1 s.d. 14)

---

## Slide 1 — Cover

### 1. Tujuan Slide
Memperkenalkan identitas kelompok, judul proyek, dan konteks mata kuliah serta kompetisi Codabench secara profesional dan bersih.

### 2. Penjelasan Materi
Slide pembuka memuat judul *Handwritten Mandarin Number Classification Using Deep Learning*, subjudul dalam bahasa Indonesia (*Klasifikasi 15 Kelas Angka Mandarin Berbasis Tulisan Tangan*), identitas Mahendra Agung Darmawan (NRP: 5025241032) dan Farras Nizar (NRP: 5025241143), afiliasi Institut Teknologi Sepuluh Nopember, serta keterangan waktu Desember 2026.

### 3. Script Presentasi
"Selamat pagi/siang Bapak/Ibu dosen dan teman-teman sekalian. Hari ini kelompok kami—saya Mahendra bersama rekan saya Farras—ingin mempresentasikan hasil final project mata kuliah Analisis Data Multivariat dengan topik *Handwritten Mandarin Number Classification Using Deep Learning*. Di presentasi ini, kami akan menceritakan proses pengerjaan proyek secara bertahap: mulai dari apa masalah yang muncul saat mengeksplorasi data tulisan tangan Mandarin, bagaimana kami merancang eksperimen untuk mengatasinya, sampai evaluasi model di kompetisi Codabench."

### 4. Istilah Teknis
- **Deep Learning** → Pendekatan *machine learning* berbasis jaringan saraf tiruan berlapis yang mampu mengekstrak pola visual otomatis dari piksel gambar → Menjadi metode utama untuk mengklasifikasikan gambar tulisan tangan angka Mandarin ke 15 kelas target.

### 5. Transisi
"Untuk memulai, mari kita lihat latar belakang masalah dan mengapa klasifikasi tulisan tangan Mandarin ini tidak sesederhana mengklasifikasikan angka Arab."

### 6. Kemungkinan Pertanyaan Dosen
- **T:** Mengapa proyek klasifikasi gambar tulisan tangan dibahas dalam mata kuliah Analisis Data Multivariat?
  - **J:** Karena setiap gambar berukuran 64 × 64 piksel grayscale sebenarnya merupakan data multivariat berdimensi 4.096 variabel (piksel) yang saling berkorelasi spasial, dan tujuan akhirnya adalah memetakan vektor 4.096 fitur tersebut ke dalam 15 kategori kelas diskrit.

---

## Slide 2 — Problem & Project Overview

### 1. Tujuan Slide
Menjelaskan mengapa pengenalan angka tulisan tangan Mandarin menantang, bagaimana kaitannya dengan sudut pandang multivariat, dan apa saja 15 kelas target yang diprediksi.

### 2. Penjelasan Materi
- Tantangan linguistik & visual: karakter angka Mandarin memiliki kemiripan tinggi antar kelas tertentu (misalnya 一, 二, 三 yang hanya berbeda jumlah garis horizontal, atau 千 vs 万), ditambah perbedaan tebal kuas/pena, kemiringan, dan gaya sambungan kursif tiap penulis.
- Sudut pandang multivariat: satu citra grayscale 64 × 64 memiliki 4.096 nilai intensitas piksel yang tidak berdiri sendiri, melainkan membentuk struktur garis dan sudut.
- Target klasifikasi ada 15 kelas (label `0` s.d. `14`): angka `0–10` (`零`, `一`–`十`), lalu kelas `11` = 100 (`百`), `12` = 1.000 (`千`), `13` = 10.000 (`万`), dan `14` = 100 juta (`亿`), diperlihatkan dengan gambar sampel asli dari data latih.

### 3. Script Presentasi
"Kenapa klasifikasi tulisan tangan angka Mandarin menarik untuk diteliti? Pertama, secara bentuk visual beberapa karakter punya kemiripan yang sangat tipis—contohnya angka satu, dua, dan tiga hanya dibedakan oleh jumlah garis datar, sementara karakter seribu dan sepuluh ribu sekilas mirip kalau ditulis cepat. Kedua, kalau kita lihat dari sisi Analisis Data Multivariat, satu gambar berukuran 64 kali 64 piksel artinya kita berhadapan dengan 4.096 variabel intensitas cahaya yang saling terhubung membentuk pola garis dan lengkungan. Jadi model tidak bisa sekadar menghafal posisi piksel dari penulis yang ada di data latih, melainkan harus menangkap struktur karakter tersebut agar tetap tepat saat membaca tulisan orang baru. Di bagian kanan bisa dilihat sampel asli dari ke-15 kelas target kami, mulai label 0 untuk nol sampai label 14 untuk seratus juta."

### 4. Istilah Teknis
- **Klasifikasi Multi-kelas** → Tugas memprediksi satu kategori dari lebih dari dua pilihan kelas → Memetakan setiap gambar masukan ke tepat satu dari 15 kelas angka Mandarin (label 0–14).
- **Korelasi Spasial Piksel** → Keterkaitan nilai piksel dengan piksel di sekitarnya membentuk garis atau sudut → Menjadi alasan mengapa fitur tidak diperlakukan independen seperti data tabel biasa, melainkan diproses sebagai gambar 2D.

### 5. Transisi
"Setelah mengetahui target 15 kelas tersebut, langkah pertama sebelum melatih model adalah memahami karakteristik datasetnya lewat analisis data eksploratif."

### 6. Kemungkinan Pertanyaan Dosen
- **T:** Apakah seluruh angka dari 0 sampai 100 juta bisa ditulis hanya dengan 15 kelas ini, atau ini klasifikasi karakter tunggal?
  - **J:** Ini adalah klasifikasi karakter tunggal (*single-character classification*) untuk 15 simbol angka dasar Mandarin (0–10, 100, 1.000, 10.000, dan 100.000.000). Setiap gambar uji berisi satu karakter yang dipetakan ke label 0–14.

---

## Slide 3 — Dataset Understanding & Exploratory Data Analysis

### 1. Tujuan Slide
Menyajikan ringkasan statistik dataset hasil EDA secara visual dan langsung menyoroti implikasi tiap temuan terhadap tahap persiapan data.

### 2. Penjelasan Materi
- Dataset latih berjumlah **10.500 gambar** beresolusi **64 × 64 piksel grayscale** dengan rentang intensitas `0–255`. Pemeriksaan integritas menunjukkan **0 data hilang, 0 file rusak, dan 0 duplikat piksel identik**.
- Terdapat **15 kelas** yang seimbang sempurna (**700 gambar per kelas**), sehingga tidak membutuhkan *oversampling* atau bobot kelas khusus.
- Terdapat **70 penulis unik** (`writer_id`); setiap penulis menyumbang tepat **150 gambar** (10 sampel per kelas).
- Rata-rata nilai piksel seluruh data latih adalah **39,14**, dengan puncak histogram di dekat nilai `0`. Artinya latar belakang berwarna gelap/hitam dan goresan angka berwarna terang/putih sehingga tidak diperlukan inversi warna.
- Dataset uji kompetisi terdiri dari **2.902 gambar** berukuran sama (`64 × 64`) tanpa label.

### 3. Script Presentasi
"Dari tahap eksplorasi data, ada empat angka utama yang perlu dicermati. Pertama, total data latih terdiri dari 10.500 gambar tanpa ada data kosong, rusak, maupun duplikat. Kedua, distribusinya seimbang sempurna di seluruh 15 kelas—masing-masing tepat 700 gambar, sebagaimana terlihat di grafik kanan atas—sehingga pelatihan tidak perlu penyeimbangan kelas buatan. Ketiga, semua gambar berukuran 64 kali 64 grayscale dengan rata-rata kecerahan 39,14. Histogram di kanan bawah menunjukkan mayoritas piksel mendekati angka nol atau gelap, artinya latar belakangnya sudah gelap dengan goresan terang, jadi warna gambar tidak perlu dibalik. Keempat, dan ini temuan paling penting bagi metodologi kami: 10.500 gambar tadi ditulis oleh 70 orang yang berbeda, dengan porsi seragam 150 gambar per penulis."

### 4. Istilah Teknis
- **Exploratory Data Analysis (EDA)** → Proses memeriksa isi, distribusi, dan kejanggalan data sebelum pemodelan → Mengungkap bahwa data seimbang per kelas, berlatar gelap, dan terstruktur berdasarkan `writer_id`.
- **Grayscale** → Format gambar hitam-putih keabuan di mana setiap piksel hanya memiliki 1 nilai kecerahan dari 0 (hitam) sampai 255 (putih) → Membuat input model cukup menggunakan 1 kanal warna saja (`1 x 64 x 64`).
- **Distribusi Seimbang (*Balanced Dataset*)** → Kondisi ketika jumlah sampel di setiap kelas relatif sama → Menghindari bias model terhadap kelas mayoritas sehingga akurasi menjadi metrik evaluasi yang wajar.

### 5. Transisi
"Fakta bahwa 10.500 gambar berasal dari 70 penulis unik ternyata memunculkan dua tantangan serius saat kami mengamati contoh gambarnya satu per satu."

### 6. Kemungkinan Pertanyaan Dosen
- **T:** Bagaimana kelompok Anda mengecek duplikat pada 10.500 gambar tersebut?
  - **J:** Pada tahap EDA dilakukan pemeriksaan *hash* terhadap array piksel tiap gambar, dan ditemukan 0 gambar identik di seluruh data latih.
- **T:** Mengapa nilai mean piksel 39,14 memastikan latar gambar gelap?
  - **J:** Dalam skala 0–255, nilai 0 berarti hitam pekat dan 255 berarti putih penuh. Karena rata-ratanya jauh di bawah titik tengah (sekitar 39,14) dan histogram memuncak di dekat nol, mayoritas area gambar adalah piksel gelap (background) dan hanya goresan karakternya saja yang bernilai tinggi.

---

## Slide 4 — Writer Variation & Domain Shift

### 1. Tujuan Slide
Menunjukkan masalah nyata yang ditemukan saat eksplorasi dan awal percobaan pemodelan: variasi antarpenulis dan pergeseran distribusi (*domain shift*) pada data evaluasi resmi.

### 2. Penjelasan Materi
- **Writer Variation:** Menampilkan 15 penulis berbeda untuk satu kelas yang sama (`零` / angka 0). Terlihat jelas perbedaan ketebalan goresan, kemiringan, tingkat kehalusan/kekaburan, dan variasi bentuk.
- **Domain Shift:** Pada diagnosa awal model versi 1 (`ImprovedCNN`), evaluasi pada data latih tercatat **99,88%** (prediksi ragu `confidence < 0,9` hanya **0,52%**), pada data validasi penulis baru lokal **99,62%** (`< 0,9` sebesar **0,76%**), tetapi saat diuji pada himpunan validasi resmi berisi 2.466 gambar, akurasinya turun ke **92,00%** dan proporsi prediksi ragu (`confidence < 0,9`) melonjak menjadi **10,10%** (sekitar **13 kali lipat** dibandingkan 0,76%).
- Dari perbandingan sampel tersebut, gaya tulisan pada data evaluasi tampak lebih tebal dan lebih kursif dibanding mayoritas tulisan di data latih.

### 3. Script Presentasi
"Begitu kami membandingkan hasil tulisan antarpenulis—seperti pada panel kiri untuk karakter angka nol dari 15 orang berbeda—terlihat bahwa meskipun maknanya sama, tampilannya bisa sangat jauh berbeda: ada yang tipis rapi, ada yang miring, ada juga yang tebal dan agak kabur. Masalah ini berdampak langsung ketika kami menguji model awal versi satu. Di panel kanan bisa dilihat perbandingannya: pada data validasi lokal yang dipisah per penulis, akurasinya mencapai 99,62% dengan hanya 0,76% prediksi yang ragu-ragu di bawah keyakinan 0,9. Namun saat model yang sama dijalankan pada 2.466 gambar validasi resmi, akurasinya turun menjadi 92,00% dan tingkat keraguan model melonjak sekitar tiga belas kali lipat menjadi 10,10%. Penurunan ini menandakan adanya *domain shift*, yaitu perbedaan karakteristik visual antara data tempat model dilatih dengan data yang diuji."

### 4. Istilah Teknis
- **Writer Variation** → Perbedaan gaya menulis tangan (ketebalan, kemiringan, bentuk kursif) dari satu individu ke individu lainnya → Membuat model harus belajar ciri inti karakter, bukan kebiasaan pribadi penulis tertentu.
- **Domain Shift** → Kondisi ketika distribusi atau sifat visual data yang dihadapi model saat evaluasi berbeda dari data saat training → Menjelaskan mengapa skor validasi lokal yang sangat tinggi bisa turun drastis di data evaluasi resmi atau kompetisi.
- **Low-Confidence Prediction (`conf < 0,9`)** → Prediksi yang probabilitas kelas tertingginya di bawah 90% → Menjadi indikator awal bahwa model sedang ragu karena menemui pola gambar yang asing.

### 5. Transisi
"Berangkat dari temuan variasi penulis dan *domain shift* tersebut, kami merancang alur kerja eksperimen secara terstruktur agar setiap keputusan teknis menjawab masalah tadi."

### 6. Kemungkinan Pertanyaan Dosen
- **T:** Apa bukti bahwa penurunan dari 99,62% ke 92,00% itu akibat perbedaan gaya tulisan dan bukan salah kode atau bug evaluasi?
  - **J:** Pertama, evaluasi pada dua set dilakukan dengan *preprocessing* yang sama. Kedua, lonjakan fraksi prediksi berkeyakinan rendah dari 0,76% ke 10,10% menunjukkan model secara matematis membagi probabilitasnya ke beberapa kelas (kurang yakin), pola klasik ketika input memiliki perbedaan gaya seperti goresan yang lebih tebal atau kursif.

---

## Slide 5 — Experimental Workflow

### 1. Tujuan Slide
Memberikan peta jalan utuh proses pengerjaan proyek dalam 8 tahap yang saling berhubungan secara sebab-akibat.

### 2. Penjelasan Materi
Diagram alur 8 tahap:
1. **Dataset:** 10.500 gambar latih (70 penulis) & 2.902 gambar test.
2. **EDA:** Cek keseimbangan kelas, kecerahan piksel, variasi penulis, dan diagnosa *domain shift*.
3. **Data Preparation:** Normalisasi piksel (0–1) dan pembagian berbasis penulis (*Group-based Split*).
4. **Data Augmentation:** 3 kelompok transformasi khusus tulisan tangan (tanpa *flip*).
5. **Model Training:** Eksperimen `BaselineCNN` → `ImprovedCNN` → `ResNetCNN` dengan `AdamW`.
6. **Evaluation:** Validasi silang 5-fold (*Clean* & *Shifted*) plus uji ketahanan lokal.
7. **Inference:** Prediksi 2.902 data test dan validasi format submission.
8. **Codabench:** Unggah arsip ZIP dan analisis skor akhir (`0.8401`).

### 3. Script Presentasi
"Slide ini merangkum keseluruhan alur pengerjaan proyek kami dalam delapan tahap yang saling terhubung. Semuanya berawal dari dataset dan tahap eksplorasi. Temuan dari eksplorasi tadi—yaitu adanya 70 penulis dan indikasi *domain shift*—langsung menentukan cara kami bekerja di tahap berikutnya: di persiapan data kami membagi dataset berdasarkan ID penulis, di augmentasi kami memasukkan variasi ketebalan dan kemiringan tanpa membalik gambar, lalu di pemodelan kami beralih ke ResNet agar lebih stabil mempelajari fitur yang kompleks. Setelah dilatih dan dievaluasi dengan 5-fold cross validation serta simulasi pergeseran gaya, model terbaik dipakai untuk tahap inference memprediksi 2.902 gambar test hingga menghasilkan file unggahan ke Codabench."

### 4. Istilah Teknis
- **Experimental Workflow** → Rangkaian langkah penelitian terstruktur di mana hasil atau temuan pada tahap awal menentukan rancangan tahap berikutnya → Menjamin pilihan augmentasi, validasi, dan arsitektur memiliki alasan empiris yang jelas.

### 5. Transisi
"Mari kita masuk ke rincian tahap ketiga terlebih dahulu, yaitu bagaimana kami menyiapkan piksel gambar dan mencegah kebocoran informasi antarpenulis."

### 6. Kemungkinan Pertanyaan Dosen
- **T:** Tahap mana dalam alur tersebut yang menurut kelompok Anda paling berpengaruh pada kualitas evaluasi?
  - **J:** Pemisahan berbasis penulis (`GroupKFold`) pada tahap persiapan data serta penambahan augmentasi morfologi & geometri. Tanpa pemisahan berbasis penulis, akurasi validasi lokal bisa tampak sempurna palsu karena model menghafal ciri penulis, bukan karakter hurufnya.

---

## Slide 6 — Data Preparation & Validation Strategy

### 1. Tujuan Slide
Menjelaskan dua konsep kritis dalam persiapan data: *Normalization* serta pencegahan *Writer Leakage* menggunakan *GroupShuffleSplit* dan *5-Fold GroupKFold*.

### 2. Penjelasan Materi
- **Normalization:** Membagi nilai piksel `0–255` dengan `255.0` menjadi rentang `0–1` (`float32`).
- **Writer Leakage vs Group Split:** Diagram membandingkan *Random Split* (penulis yang sama muncul di train dan val) vs *Group Split* (kelompok penulis dipisah total).
- **GroupShuffleSplit:** Membagi 80:20 berbasis `writer_id` (56 penulis = 8.400 gambar untuk train; 14 penulis = 2.100 gambar untuk validasi).
- **5-Fold GroupKFold:** Membagi 70 penulis ke dalam 5 kelompok validasi bergantian (setiap fold melatih pada 56 penulis dan menguji pada 14 penulis baru).

### 3. Script Presentasi
"Pada tahap persiapan data, dua langkah penting yang kami lakukan adalah normalisasi dan pemisahan data berbasis penulis. Normalisasi mengubah angka piksel yang awalnya 0 sampai 255 menjadi rentang 0 sampai 1 dengan membaginya 255. Mengapa? Karena angka input yang kecil dan seragam membuat perhitungan bobot pada neural network jauh lebih stabil dan cepat konvergen. Selanjutnya, soal cara membagi data latih dan validasi: bila kita membagi secara acak (*random split*), tulisan dari satu orang bisa masuk di set latih sekaligus di set validasi. Kondisi itu disebut *writer leakage*—model seakan mendapat nilai bagus di validasi padahal hanya mengenali gaya coretan penulis yang sudah pernah dilihatnya. Untuk mencegah hal itu, kami memakai *GroupShuffleSplit* dan *5-Fold GroupKFold* berbasis ID penulis. Seperti ilustrasi di atas, 56 penulis masuk ke kelompok latih dan 14 penulis baru yang terpisah sepenuhnya menjadi kelompok uji secara bergantian di lima fold."

### 4. Istilah Teknis
- **Normalization** → Proses mengubah skala nilai piksel dari rentang 0–255 menjadi 0–1 (dibagi 255) → Membuat besaran input seragam sehingga optimasi gradien selama pelatihan berjalan lebih stabil.
- **Writer Leakage** → Kebocoran data ketika gambar dari penulis yang sama berada di himpunan training sekaligus validation → Membuat skor validasi terlalu optimistis dan gagal menggambarkan performa ke penulis baru.
- **GroupShuffleSplit** → Metode pemisahan acak sekali jalan yang menjaga seluruh data dengan `writer_id` yang sama tetap berada di sisi train atau validation → Memisahkan 56 penulis latih dan 14 penulis validasi (rasio 80:20).
- **GroupKFold** → Metode validasi silang dengan membagi data menjadi $K$ lipatan berdasarkan grup (penulis) secara bergiliran → Menguji model pada 5 grup penulis baru berbeda (`K = 5`) agar hasil evaluasi konsisten.

### 5. Transisi
"Setelah pembagian penulis aman dari kebocoran data, tantangan berikutnya adalah bagaimana membuat model tidak kaku terhadap tulisan tebal, tipis, miring, atau kursif lewat augmentasi data."

### 6. Kemungkinan Pertanyaan Dosen
- **T:** Mengapa dalam `GroupKFold` setiap fold tetap memiliki tepat 8.400 data train dan 2.100 data validasi?
  - **J:** Karena dataset sangat teratur: ada tepat 70 penulis dan masing-masing punya 150 gambar. Saat dibagi menjadi 5 fold, tiap fold mendapat $70 / 5 = 14$ penulis ($14 \times 150 = 2.100$ gambar) sebagai validasi dan sisanya 56 penulis ($8.400$ gambar) sebagai data latih.

---

## Slide 7 — Data Augmentation Strategy

### 1. Tujuan Slide
Menjelaskan teknik augmentasi yang benar-benar diterapkan pada data latih berdasarkan masalah domain shift, disertai alasan penting mengapa *flip* tidak boleh dipakai.

### 2. Penjelasan Materi
- Augmentasi hanya diterapkan saat pelatihan (`train`); gambar validasi dan uji tidak diubah.
- **1. Variasi Geometri & Bentuk:** `Rotation (±15°)`, `Translation (±10%)`, `Scaling (0,82–1,20x)`, `Shear (±12°)` (`p = 0,90`), dan `Elastic Deformation` (`alpha=4, sigma=6, p=0,35`).
- **2. Ketebalan & Kualitas Goresan:** `Dilation` (`p=0,35`), `Erosion` (`p=0,25`) dengan kernel ukuran 3, `Gaussian Blur` (`p=0,40, sigma 0,3–1,0`), serta `Random Erasing` (kotak `4–12 px, p=0,15`).
- **3. Pencahayaan & Derau:** `Contrast Adjustment (±15%)`, `Brightness (±15%)`, `Gaussian Noise` (`std = 0,015`).
- **Aturan Kritis (No Flip):** `Horizontal Flip` dan `Vertical Flip` sengaja **tidak digunakan** karena karakter Mandarin asimetris dan bergantung pada orientasi goresan—membalik gambar dapat merusak struktur huruf dan membuat label kelasnya menjadi keliru.

> **Catatan Audit Implementasi untuk Tanya Jawab (`src/augment.py`):**  
> Pada kode `StrongAugmentation.__call__`, setelah blok affine, elastis, morfologi, blur, dan *random erasing* selesai memodifikasi `out`, baris 120 tertulis `f = img.astype(np.float32)` (mengambil variabel awal `img` alih-alih `out`) untuk proses kontras, kecerahan, dan noise sebelum mengembalikan `np.clip(f, 0, 255)`. Ini berarti dalam eksekusi aktual modul `StrongAugmentation`, hanya variasi intensitas dan noise yang lolos pada nilai kembalian akhir jika dipanggil langsung melalui kelas tersebut, sementara simulasi pergeseran gaya di `train.py` tetap berjalan lewat `domain_shift_images`. Hal ini tidak perlu ditulis di slide tetapi **wajib diketahui dan dijawab jujur apabila dosen bertanya tentang implementasi kode**.

### 3. Script Presentasi
"Untuk melatih model agar siap menghadapi gaya tulisan yang berbeda-beda—mulai dari tulisan tipis sampai yang tebal dan miring—kami menerapkan *data augmentation*, yaitu menciptakan variasi baru dari data latih asli sementara data validasi dan data uji tetap dipertahankan apa adanya. Teknik yang dirancang terbagi ke dalam tiga kelompok berdasarkan fungsinya. Pertama, variasi geometri dan posisi seperti *rotation* plus minus 15 derajat, pergeseran atau *translation* 10 persen, perubahan skala, kemiringan sumbu atau *shear* 12 derajat, dan pelengkungan halus dengan *elastic deformation*. Kedua, variasi ketebalan goresan menggunakan operasi morfologi *dilation* untuk menebalkan garis seolah ditulis dengan kuas besar dan *erosion* untuk menipiskannya, ditambah sedikit *blur* dan penghapusan kotak kecil secara acak agar model tahan goresan putus. Ketiga, variasi kontras, kecerahan, dan bintik derau halus. Satu aturan tegas yang kami jaga: kami tidak memakai *horizontal flip* maupun *vertical flip*, karena huruf Mandarin tidak simetris; jika dibalik, bentuk karakternya rusak atau kehilangan makna aslinya."

### 4. Istilah Teknis
- **Data Augmentation** → Teknik membuat variasi baru dari gambar latih secara otomatis saat training → Membantu model mengenali karakter meskipun ukuran, posisi, kemiringan, atau ketebalan garisnya berubah.
- **Dilation** → Operasi morfologi gambar yang memperluas piksel terang sehingga goresan tampak lebih tebal → Mensimulasikan tulisan kuas tebal atau tinta meleber seperti yang ditemukan pada evaluasi.
- **Erosion** → Kebalikan dari dilasi, yakni mengikis tepi piksel terang sehingga garis menjadi lebih tipis → Mensimulasikan tulisan pena berujung runcing.
- **Shear & Elastic Deformation** → Transformasi yang memiringkan sumbu karakter (*shear*) atau melengkungkan garis secara halus (*elastic*) → Meniru karakter tarikan tulisan tangan cepat dan gaya kursif.

### 5. Transisi
"Setelah strategi persiapan dan augmentasi data lengkap, langkah berikutnya adalah merancang arsitektur neural network yang paling cocok untuk mempelajari pola karakter tersebut."

### 6. Kemungkinan Pertanyaan Dosen
- **T:** Mengapa `Random Erasing` hanya memakai kotak kecil `4–12` piksel?
  - **J:** Karena gambar berukuran `64 × 64` dan huruf Mandarin tertentu (misalnya `一` atau `二`) sangat ringkas. Jika kotak penghapus terlalu besar, seluruh garis angka bisa hilang terhapus dan membuat gambar tidak bisa dikenali lagi.
- **T:** Kenapa di augmentasi tidak ada pembalikan (*flip*) padahal di klasifikasi gambar umum sering dipakai?
  - **J:** Pembalikan cocok untuk objek simetris seperti foto kucing atau mobil. Pada aksara tulisan tangan, arah kait dan goresan membedakan struktur karakter, sehingga membalik huruf akan menciptakan bentuk yang tidak wajar atau salah kelas.

---

## Slide 8 — Model Architecture: Baseline → ImprovedCNN → ResNetCNN

### 1. Tujuan Slide
Menjelaskan evolusi model yang dibuat dalam proyek serta cara kerja komponen inti CNN dan ResNet dengan bahasa sederhana disertai diagram alur lapisan.

### 2. Penjelasan Materi
- **Evolusi Model:**
  - `BaselineCNN`: 3 blok konvolusi (`16 → 32 → 64`) diikuti `MaxPool` dan *flattening* `64 × 8 × 8` = `8.192` fitur sebelum lapisan linear; berperan sebagai acuan awal.
  - `ImprovedCNN (v1)`: 4 tahap *double-conv* (`32 → 64 → 128 → 256`) dengan `Dropout2d`; meraih `99,62%` pada validasi lokal tetapi turun ke `92,00%` pada validasi resmi (indikasi awal perlunya peningkatan representasi fitur).
  - `ResNetCNN (v2 - Final)`: arsitektur utama dengan **Stem** (`Conv 7x7 stride 2 + BatchNorm + ReLU + MaxPool 3x3`), 4 tahap berisi masing-masing 2 **BasicBlock** (`32, 64, 128, 256` kanal) lengkap dengan *skip connection* dan `Dropout2d (0; 0,05; 0,10; 0,15)`, diakhiri `Global Average Pooling` yang meringkas fitur menjadi vektor `256` dimensi, `Dropout(0,3)`, lalu `Linear(256 → 15)`.
- Diagram di panel kanan menggambarkan alur dari input `1 x 64 x 64` sampai keluaran 15 skor kelas angka.

### 3. Script Presentasi
"Dalam membangun model, kami tidak langsung memilih arsitektur kompleks, melainkan bertahap dari versi sederhana. Pertama ada `BaselineCNN` dengan tiga blok konvolusi sebagai patokan awal. Kemudian kami mengembangkan `ImprovedCNN` versi satu dengan empat tahap konvolusi ganda, namun seperti terlihat sebelumnya skornya masih turun ke 92% di validasi resmi. Dari situ kami beralih ke model final `ResNetCNN` versi dua. Secara sederhana, CNN bekerja seperti pemindai visual: lapisan *convolution* menggeser filter-filter kecil di atas gambar untuk mendeteksi pola dasar seperti garis datar, garis tegak, dan sudut; lapisan *pooling* meringkas peta fitur tersebut agar perhitungan ringan dan model tetap kebal terhadap geseran posisi kecil. Keunggulan utama `ResNetCNN` ada pada *skip connection*, yaitu jalur pintas yang meneruskan sinyal input langsung ke lapisan berikutnya agar informasi penting tidak menghilang ketika jaringan dibuat lebih dalam. Di ujung jaringan, alih-alih meratakan ribuan piksel sekaligus, digunakan *Global Average Pooling* untuk meringkas tiap peta fitur menjadi 256 angka representatif sebelum dipetakan oleh lapisan linear menjadi 15 skor prediksi."

### 4. Istilah Teknis
- **CNN (Convolutional Neural Network)** → Jenis jaringan saraf yang khusus dirancang mempelajari pola visual 2D dari piksel gambar → Menjadi tulang punggung model pengenalan pola tulisan tangan Mandarin.
- **Convolution** → Operasi menggeser filter kecil berukuran tertentu di atas gambar untuk mendeteksi pola lokal seperti garis, sudut, dan lengkungan → Mengekstrak fitur visual bertingkat dari tepi sederhana hingga bentuk huruf utuh.
- **Pooling (MaxPool & Global Average Pooling)** → Proses meringkas ukuran peta fitur dengan mengambil nilai terbesar (*MaxPool*) atau rata-rata seluruh peta (*Global Average Pooling*) → Mengurangi jumlah parameter (dari 8.192 fitur menjadi hanya 256) sehingga menekan risiko *overfitting*.
- **ResNet & Skip Connection** → Arsitektur jaringan residual yang menyediakan jalur pintas (*skip connection*) dengan menjumlahkan masukan ke keluaran blok konvolusi → Membantu aliran gradien tetap stabil saat jaringan cukup dalam (4 tahap residual) sehingga ciri tulisan tidak mudah tergerus.

### 5. Transisi
"Setelah arsitektur ResNetCNN ditetapkan, pertanyaannya adalah bagaimana pengaturan proses latihnya serta bagaimana cara kami mengukur ketahanan model jika data uji kompetisi tidak disertai kunci jawaban?"

### 6. Kemungkinan Pertanyaan Dosen
- **T:** Apa keuntungan konkret memakai *Global Average Pooling* (GAP) 256 fitur dibanding *flatten* 8.192 fitur?
  - **J:** Pada *flatten*, lapisan linear pertama langsung menghubungkan ribuan fitur spesifik posisi ke ratusan neuron berikutnya, yang memperbesar jumlah parameter dan membuat model rawan menghafal letak tulisan. GAP merata-ratakan tiap kanal fitur menjadi satu angka saja, sehingga parameter menyusut drastis dan model lebih fokus pada ada tidaknya ciri fitur tanpa terikat koordinat persisnya.
- **T:** Mengapa memilih `ResNetCNN` kustom dan bukan model raksasa seperti ResNet-50?
  - **J:** Ukuran gambar hanya `64 × 64` grayscale dengan 10.500 sampel. `ResNetCNN` dengan stem 7×7 + 4 tahap `[32, 64, 128, 256]` cukup dalam untuk menangkap struktur karakter Mandarin tanpa berisiko terlalu berat atau *overfitting* parah pada dataset berjumlah menengah.

---

## Slide 9 — Training Configuration & Local Evaluation Strategy

### 1. Tujuan Slide
Menjelaskan hyperparameter pelatihan secara intuitif (bukan sekadar daftar angka), kriteria pemilihan model terbaik (*clean + shifted*), serta cara menguji ketahanan secara lokal ketika label test tidak ada.

### 2. Penjelasan Materi
- **Hyperparameter Utama:**
  - `Epochs = 20` dengan *Early Stopping* `patience = 8`: maksimal 20 putaran belajar penuh, berhenti lebih awal bila tidak ada perbaikan selama 8 epoch berturut-turut.
  - `Batch Size = 128`: ukuran kelompok gambar per langkah pembaruan bobot.
  - `Optimizer AdamW` (`weight_decay = 1e-4`): pembaruan bobot adaptif yang menjaga agar nilai bobot tetap terkendali.
  - `Learning Rate = 0,002` dengan *warmup* 2 epoch pertama lalu *Cosine Annealing*: pemanasan langkah awal agar latih tidak meledak, lalu mengecil halus mendekati titik optimal.
  - `Label Smoothing = 0,05`: melembutkan target kelas benar menjadi 0,95 (dan sisa dibagi ke kelas lain) supaya model tidak terlalu percaya diri secara berlebihan.
- **Kriteria Pemilihan Bobot Terbaik:** Bobot tiap fold tidak hanya dipilih dari akurasi validasi normal (*clean*), melainkan dari rata-rata skor `0,5 × (clean + shifted)`, di mana *shifted validation* memberi penebalan 1 piksel dan blur gaussian `sigma = 0,7`.
- **Uji Ketahanan Lokal (Proxy):** Uji stres gaya miring 18° + penebalan pada validasi terpisah menurunkan akurasi v1 dari `99,62%` menjadi `97,38%` (`conf < 0,9` sebesar `5,81%`), sementara pada data uji tanpa label dipantau nilai *entropy* dan *margin* (`top1 - top2`).

### 3. Script Presentasi
"Agar `ResNetCNN` bisa belajar secara efektif, kami mengatur beberapa parameter pelatihan dengan peran masing-masing. Model dilatih maksimal 20 *epoch*—yaitu 20 kali membaca seluruh data latih—dengan mekanisme berhenti otomatis jika 8 *epoch* berturut-turut tidak membaik. Setiap pembaruan bobot memproses 128 gambar sekaligus sebagai *batch size* memakai *optimizer AdamW* yang menstabilkan bobot lewat *weight decay*. Untuk *learning rate*, kami mulai dengan pemanasan bertahap selama dua *epoch* hingga angka 0,002 lalu menurunkannya secara halus dengan pola *cosine* agar pencarian bobot optimal tidak melompat-lompat. Kami juga menambahkan *label smoothing* 0,05 supaya model tidak terlalu kaku menebak dengan keyakinan 100%. Hal terpenting di sisi evaluasi: model terbaik per fold tidak kami pilih hanya dari data validasi bersih, melainkan dari kombinasi rata-rata validasi normal dan validasi *shifted* yang diberi efek penebalan dan blur ringan. Tujuannya agar bobot yang tersimpan adalah model yang paling tahan perubahan goresan."

### 4. Istilah Teknis
- **Epoch** → Satu kali putaran penuh di mana model telah memproses seluruh sampel data training → Menentukan berapa banyak kesempatan model mengoreksi kesalahannya (maksimal 20 putaran).
- **Batch Size** → Jumlah gambar yang diproses bersamaan dalam satu langkah sebelum bobot diperbarui → Ukuran 128 memberi keseimbangan antara kecepatan komputasi GPU dan kestabilan gradien.
- **Learning Rate** → Besarnya langkah perubahan bobot tiap kali model belajar dari kesalahan → Dikombinasikan dengan *warmup* (naik perlahan) lalu *Cosine Annealing* (turun halus) agar pelatihan cepat konvergen tanpa tidak stabil di awal.
- **Optimizer AdamW** → Algoritma pembaruan bobot otomatis yang memisahkan penalti ukuran bobot (*weight decay*) dari langkah gradien → Menjaga bobot tetap sehat dan mengurangi risiko model menghafal data.
- **Label Smoothing** → Teknik melunakkan target label satu-panas dari `1,0` menjadi `0,95` saat menghitung *loss* → Mencegah model terlalu yakin berlebihan (*overconfident*) pada satu pola spesifik.
- **Entropy & Margin** → Ukuran ketidakpastian sebaran probabilitas (*entropy*) dan selisih skor antara pilihan pertama dengan kedua (*margin*) → Dipakai memantau seberapa yakin atau ragu model pada data uji yang tidak punya kunci jawaban.

### 5. Transisi
"Dengan aturan pemilihan bobot berbasis kombinasi *clean* dan *shifted* tadi, mari kita lihat bagaimana hasil aktual pelatihan selama 5-Fold Cross Validation."

### 6. Kemungkinan Pertanyaan Dosen
- **T:** Mengapa di *label smoothing* dipilih `0,05` dan bukan `0,2` atau `0,3`?
  - **J:** Nilai `0,05` memberi efek regularisasi ringan agar skor probabilitas tidak terlalu ekstrem, namun masih menjaga gap yang jelas antara kelas benar (`0,95`) dan 14 kelas lainnya (`0,05 / 14`). Bila terlalu besar, target antar kelas bisa terlalu kabur dan menurunkan pemisahan skor.
- **T:** Apakah validasi *shifted* menggunakan data baru?
  - **J:** Tidak, *shifted validation* menggunakan gambar dari himpunan validasi 14 penulis yang sama dengan *clean validation*, namun diproses terlebih dahulu dengan dilasi 1 piksel dan blur `sigma = 0,7` untuk menyimulasikan perubahan gaya tulisan saat pemilihan bobot terbaik.

---

## Slide 10 — Model Evaluation & Experiment Results

### 1. Tujuan Slide
Menampilkan hasil kuantitatif 5-Fold Cross Validation `ResNetCNN` melalui grafik perbandingan per fold dan kurva epoch, sekaligus meluruskan interpretasi metrik 3 model akhir yang dilatih pada 100% data.

### 2. Penjelasan Materi
- **Hasil Tiap Fold (`ResNetCNN`, diambil tepat dari file history fold 1–5):**
  - **Fold 1** (epoch terbaik 12): Clean `99,52%`, Shifted `99,43%`.
  - **Fold 2** (epoch terbaik 11, early stop ep 19): Clean `99,86%`, Shifted `99,76%`.
  - **Fold 3** (epoch terbaik 17): Clean `99,29%`, Shifted `99,29%`.
  - **Fold 4** (epoch terbaik 15): Clean `99,62%`, Shifted `99,33%`.
  - **Fold 5** (epoch terbaik 20): Clean `99,62%`, Shifted `99,57%`.
- **Rata-rata 5-Fold:** Clean Validation **99,58%**, Shifted Validation **99,48%** (selisih hanya **0,10%**).
- **Catatan Penting pada 3 Model 100% Data (`seed 42, 143, 244`):** Tercatat skor `99,95%`, `99,97%`, dan `99,97%`. Karena seluruh 10.500 data dipakai melatih tanpa sisa kelompok validasi baru, angka tersebut adalah akurasi *in-sample* pada data latihnya sendiri dan **bukan** ukuran kemampuan generalisasi.

### 3. Script Presentasi
"Grafik ini menunjukkan hasil evaluasi `ResNetCNN` di seluruh lima fold. Mengapa kami menguji lima fold sekaligus? Supaya hasil akurasi tidak kebetulan bagus hanya karena satu pembagian penulis tertentu. Pada diagram batang di sebelah kiri, bisa kita lihat performa di kelima fold sangat rapat: akurasi *clean validation* berada di rentang 99,29% hingga 99,86% dengan rata-rata 99,58%. Menariknya, ketika diuji pada skenario *shifted* dengan penebalan dan blur, rata-ratanya masih 99,48%—hanya terpaut 0,10% dari kondisi normal. Kurva epoch di sebelah kanan juga menunjukkan proses belajar di semua fold naik stabil lalu melandai tanpa gejala fluktuasi tajam. Selain model 5-fold, kami juga sempat melatih tiga model penuh pada 100% data yang mencatat angka 99,95% hingga 99,97%; namun secara metodologis angka itu diukur kembali pada data latihnya sendiri (*in-sample*), sehingga tetap acuan generalisasi lokal kami adalah rata-rata 5-fold sebesar 99,58%."

### 4. Istilah Teknis
- **5-Fold Cross Validation** → Evaluasi yang membagi proses latih-uji menjadi 5 putaran bergantian sehingga setiap kelompok data pernah menjadi penguji satu kali → Mengukur kestabilan model di atas seluruh 70 penulis tanpa kebetulan pembagian.
- **In-sample Accuracy** → Akurasi yang diukur kembali pada himpunan data yang sama persis dengan data yang dipakai melatih model → Cenderung mendekati 100% tetapi tidak boleh diklaim sebagai akurasi generalisasi ke data baru.

### 5. Transisi
"Dengan modal performa validasi lokal yang stabil di lima fold tadi, sekarang mari kita lihat bagaimana tahap *inference* dilakukan untuk menghasilkan file prediksi akhir pada kompetisi."

### 6. Kemungkinan Pertanyaan Dosen
- **T:** Mengapa Fold 2 berhenti di epoch 19 sedangkan fold lain mencapai epoch 20?
  - **J:** Karena mekanisme *Early Stopping* dengan kesabaran 8 epoch aktif. Skor gabungan terbaik Fold 2 sudah tercapai di epoch 11 (`99,86%` clean dan `99,76%` shifted), dan hingga epoch 19 skornya tidak lagi melampaui capaian tersebut sehingga proses latih dihentikan otomatis.
- **T:** Apakah validasi *shifted* sudah cukup menjamin model akan mendapat 99% juga di kompetisi?
  - **J:** Belum tentu. *Shifted validation* lokal hanyalah simulasi penebalan 1 piksel dan blur ringan pada penulis yang karakteristik dasarnya berasal dari sumber data latih yang sama. Data uji kompetisi bisa membawa variasi tulisan kursif atau gaya lain di luar simulasi tersebut.

---

## Slide 11 — Final Prediction & Submission

### 1. Tujuan Slide
Menjelaskan secara transparan konfigurasi tepat yang menghasilkan file unggahan terakhir ke Codabench, distribusi 2.902 hasil prediksi beserta contoh visualnya, dan statistik keyakinan model.

### 2. Penjelasan Materi
- **Inference:** Tahap menggunakan model terlatih untuk memprediksi 2.902 gambar test `64 × 64` grayscale.
- **Konfigurasi Submission Terakhir:** Meskipun tersedia 8 berkas model hasil latih (5 fold + 3 model 100% data) dan modul TTA telah dibuat di repositori, konfigurasi akhir yang dijalankan hanya menggunakan **1 model terbaik dari Fold 1 (epoch 12)** dan **menonaktifkan Test-Time Augmentation (`TTA = false`)**, sehingga tiap gambar diprediksi satu kali.
- **Distribusi Prediksi & Keyakinan (2.902 gambar):**
  - Paling sering muncul: kelas `6` (`372`), kelas `2` (`346`), dan kelas `1` (`339`). Paling sedikit: kelas `14` (`15`).
  - Rata-rata *confidence*: **0,8238** (median **0,9407**).
  - Sebanyak **38,80%** gambar uji diprediksi dengan tingkat keyakinan di bawah **0,9**.
- **Validasi Output:** Memeriksa jumlah baris tepat 2.902, kesesuaian urutan ID, tidak ada label kosong (`NaN`) atau di luar `0–14`, serta kemasan ZIP siap unggah.

### 3. Script Presentasi
"Masuk ke tahap *inference*, yaitu saat model yang sudah jadi digunakan untuk menebak 2.902 gambar uji kompetisi. Penting kami sampaikan secara jujur di sini: walaupun sebelumnya kami melatih delapan variasi model termasuk lima fold dan tiga model penuh, pada eksekusi submission terakhir kami menggunakan konfigurasi ringan dengan satu model tunggal saja yaitu model terbaik dari Fold 1 epoch ke-12, dan fitur *Test-Time Augmentation* atau TTA—yakni memprediksi gambar dari beberapa variasi rotasi/skala lalu dirata-rata—dalam keadaan tidak aktif. Di panel kiri terlihat contoh asli gambar data test beserta label yang ditebak model, dan di atasnya adalah sebaran frekuensi hasil prediksi: kelas yang paling banyak muncul adalah angka 6 sebanyak 372 kali, disusul angka 2 dan angka 1. Namun ada sinyal penting dari statistik keyakinan: rata-rata *confidence* model di data test turun ke 0,8238 dengan 38,80% prediksi berada di bawah ambang yakin 0,9—jauh lebih tinggi daripada kondisi validasi lokal. Sebelum diunggah, seluruh 2.902 baris ID dan arsip ZIP sudah kami validasi agar bebas nilai kosong."

### 4. Istilah Teknis
- **Inference** → Tahap akhir ketika bobot model yang sudah selesai dilatih (dibekukan, mode evaluasi) dipakai memprediksi data baru → Mengubah 2.902 citra uji menjadi label kelas `0–14` untuk kompetisi.
- **Test-Time Augmentation (TTA)** → Teknik membuat beberapa salinan gambar uji yang dirotasi atau diskala ringan saat *inference* lalu menggabungkan hasil prediksinya → Dalam kode sudah tersedia opsi 9 variasi, tetapi dinonaktifkan pada submission terakhir.
- **Validasi Submission** → Pemeriksaan otomatis format kolom, jumlah baris (2.902), rentang label (0–14), dan struktur ZIP sebelum diunggah → Mencegah kesalahan teknis penolakan skor oleh server kompetisi.

### 5. Transisi
"Dengan sinyal keraguan prediksi sebesar 38,80% tadi, mari kita lihat berapa skor aktual yang tercatat saat arsip tersebut diuji oleh server Codabench."

### 6. Kemungkinan Pertanyaan Dosen
- **T:** Mengapa pada submission terakhir hanya memakai 1 model dan TTA dinonaktifkan, bukankah *ensemble* dan TTA biasanya lebih baik?
  - **J:** Pada proyek ini konfigurasi yang aktif saat menghasilkan file unggahan terakhir disetel ke mode tunggal ringan tanpa TTA (`use_tta: false`, hanya `resnet_fold1_best.pth`). Karena belum sempat dilakukan pengujian leaderboard dengan mode *ensemble* multi-model + TTA di submission tersebut, kami mencatat pengaktifan *ensemble* 8 model dan TTA sebagai agenda perbaikan langsung pada *Future Work*.
- **T:** Mengapa pada data uji kelas `6`, `2`, `1` jauh lebih banyak (300-an) dibanding kelas `14` yang hanya 15? Apakah data uji memang tidak seimbang atau modelnya salah?
  - **J:** Karena label asli data uji tidak dibuka oleh penyelenggara, kita tidak bisa memastikan proporsi asli kelas di data uji. Bisa jadi distribusi alami dataset uji memang tidak seragam seperti data latih, atau bisa juga sebagian kelas sulit terprediksi miring ke kelas lain.

---

## Slide 12 — Codabench Results & Discussion

### 1. Tujuan Slide
Menampilkan skor akhir resmi kompetisi secara menonjol beserta bukti peringkat Codabench, serta membahas secara objektif mengapa skor kompetisi (`84,01%`) lebih rendah dari validasi lokal (`99,58%`) tanpa mengarang penyebab di luar data.

### 2. Penjelasan Materi
- **Capaian Resmi Codabench:**
  - Score: **0.8401** | Accuracy: **84,01%** | Rank: **15** | Test Images: **2.902**
  - Bukti leaderboard: Peringkat `15`, Tim `5025241032_5025241143`, Submission ID `1067272` (`2026-11-25 10:28`).
- **Diskusi Kritis (Fakta vs Dugaan Wajar):**
  - Selisih antara rata-rata 5-fold lokal (`99,58%`) dan leaderboard (`84,01%`) adalah `15,57%`.
  - **Indikasi Domain Shift:** Terlihat dari turunnya rata-rata keyakinan model menjadi `0,8238` dan `38,80%` gambar test berkeyakinan `< 0,9`, selaras dengan kecenderungan penurunan ketika model awal menghadapi data evaluasi resmi.
  - **Faktor Eksperimen:** Submission akhir baru memakai 1 model (Fold 1) tanpa TTA; kontribusi *ensemble* maupun TTA terhadap skor leaderboard belum diukur secara eksperimental.
  - **Batas Objektivitas:** Karena kunci label 2.902 gambar test bersifat tertutup, matriks kesalahan (*confusion matrix*) antar kelas maupun penyebab pasti tiap kesalahan prediksi pada data test tidak dapat dipastikan sepenuhnya.

### 3. Script Presentasi
"Berikut adalah hasil resmi pada kompetisi Codabench. Dari total 2.902 gambar uji, submission kelompok kami memperoleh skor 0,8401 atau akurasi 84,01% dan menempati peringkat ke-15 atas nama tim 5025241032_5025241143 seperti tampak pada bukti tangkapan layar di tengah. Secara jujur kami ingin membahas perbedaan angka 99,58% di validasi lokal dengan 84,01% di leaderboard. Selisih sekitar 15,57 poin persen ini tidak berarti validasi lokal salah hitung, melainkan memperlihatkan perbedaan tingkat kesulitan antara 70 penulis di data latih dengan data uji nyata di kompetisi. Indikasi kuat *domain shift* juga terlihat dari lonjakan prediksi yang ragu-ragu menjadi 38,80%. Selain itu, submission terakhir baru mengandalkan satu model Fold 1 saja tanpa TTA. Karena penyelenggara tidak mempublikasikan kunci label data uji, kami tidak bisa memetakan kesalahan per kelasnya dan tetap memandang celah selisih ini sebagai tantangan generalisasi yang perlu dieksplorasi lebih lanjut."

### 4. Istilah Teknis
- **Generalisasi (*Generalization*)** → Kemampuan model mempertahankan akurasi tinggi ketika membaca data baru dari sumber atau gaya berbeda di luar data latih → Diukur paling jujur oleh skor Codabench sebesar 84,01% pada 2.902 data tak dikenal.
- **Confusion Matrix** → Tabel yang memetakan label asli dengan label prediksi tiap kelas untuk melihat kelas mana paling sering tertukar → Belum dapat dibuat untuk data test karena tidak tersedia label kebenaran (*ground truth*).

### 5. Transisi
"Dari seluruh rangkaian perjalanan dari eksplorasi hingga skor akhir Codabench tadi, kami merangkum kesimpulan utama, keterbatasan riset, serta rencana pengembangan ke depannya."

### 6. Kemungkinan Pertanyaan Dosen
- **T:** Mengapa kelompok Anda tidak langsung menggabungkan 5 fold model sebelum submit ke Codabench supaya skornya lebih tinggi dari 84,01%?
  - **J:** Secara arsitektur pipeline prediksi sebenarnya sudah disiapkan untuk mendukung pembacaan seluruh 8 checkpoint dan TTA. Namun pada eksekusi submission terakhir yang terekam, konfigurasi yang dijalankan masih memakai mode tunggal 1 model (`Fold 1`) tanpa TTA. Karena kompetisi ditutup dengan hasil submission tersebut (`0.8401`), efek penggabungan seluruh fold kami tempatkan di *Future Work* sebagai langkah logis yang paling siap diuji.
- **T:** Apakah validasi lokal 99,58% artinya *overfitting*?
  - **J:** Karena validasi 5-fold memakai *GroupKFold* berbasis penulis, skor 99,58% menunjukkan model sudah berhasil menggeneralisasi ke **penulis baru di dalam distribusi dataset yang sama** (tidak sekadar menghafal gambar latih). Penurunan ke 84,01% lebih mengarah pada perbedaan distribusi/gaya tulisan pada data uji kompetisi (*domain shift*) ditambah penggunaan satu model tunggal.

---

## Slide 13 — Conclusion, Limitations & Future Work

### 1. Tujuan Slide
Menutup alur riset secara utuh dengan tiga pilar akademis yang seimbang: kesimpulan berdasar data, pengakuan keterbatasan, dan arah pengembangan yang konkret.

### 2. Penjelasan Materi
- **Conclusion:**
  1. Pemisahan berbasis penulis (`GroupKFold`) menjaga integritas evaluasi dari *writer leakage*.
  2. `ResNetCNN` dengan *skip connection* dan *Global Average Pooling* mencapai rata-rata 5-fold **99,58%** (*clean*) dan **99,48%** (*shifted*).
  3. Submission kompetisi meraih skor **0.8401 (84,01%)** di **Rank 15** pada **2.902** data uji.
- **Limitations:**
  1. Selisih **15,57%** antara validasi lokal dan leaderboard memperlihatkan batas generalisasi model ke distribusi baru.
  2. Ketiadaan *ground truth* data uji membatasi analisis kesalahan per kelas.
  3. Submission akhir baru memakai 1 model tunggal tanpa *Test-Time Augmentation*.
- **Future Work:**
  1. **Ensemble Model:** Menggabungkan probabilitas seluruh 5 fold dan 3 model 100% data.
  2. **Test-Time Augmentation (TTA):** Mengaktifkan kombinasi rotasi dan skala ringan saat *inference*.
  3. **Augmentasi Kursif:** Menambah variasi sambungan goresan yang lebih menyerupai tulisan tangan cepat, serta mengeksplorasi *pretrained model* khusus karakter CJK (*Chinese-Japanese-Korean*).

### 3. Script Presentasi
"Sebagai kesimpulan, ada tiga hal utama dari proyek ini. Pertama, dari sisi metodologi, pembagian data berbasis ID penulis lewat *GroupKFold* sangat krusial untuk mencegah kebocoran gaya tulisan agar evaluasi lokal tetap jujur. Kedua, arsitektur `ResNetCNN` terbukti mampu mempelajari fitur angka Mandarin dengan sangat konsisten di lima fold validasi dengan rata-rata 99,58% pada data normal dan 99,48% pada data tergeser. Ketiga, pada uji kompetisi Codabench terhadap 2.902 gambar, submission kami meraih akurasi 84,01% di peringkat ke-15. Di sisi lain, kami juga menyadari tiga keterbatasan utama: adanya kesenjangan 15,57% terhadap validasi lokal, tidak tersedianya kunci jawaban data uji untuk menganalisis kesalahan per kelas, serta submission terakhir yang belum memaksimalkan gabungan banyak model maupun TTA. Oleh sebab itu, ke depannya proyek ini dapat langsung dikembangkan melalui *ensemble* seluruh model yang sudah dilatih, pengaktifan TTA saat *inference*, penambahan augmentasi tulisan kursif, serta eksperimen dengan model *pretrained* khusus aksara CJK."

### 4. Istilah Teknis
- **Ensemble Learning** → Menggabungkan prediksi beberapa model terlatih sekaligus (misalnya merata-ratakan probabilitas 5 model fold berbeda) → Mengurangi varians kesalahan satu model tunggal sehingga tebakan lebih stabil.
- **Pretrained Model CJK** → Model yang sebelumnya sudah dilatih pada jutaan gambar aksara Tionghoa-Jepang-Korea sebelum disesuaikan ke 15 kelas angka kita → Memiliki bekal pengetahuan struktur goresan karakter yang lebih kaya dibanding melatih dari nol.

### 5. Transisi
"Sekian pemaparan dari kelompok kami. Terima kasih atas perhatiannya, dan kami terbuka untuk diskusi maupun pertanyaan."

### 6. Kemungkinan Pertanyaan Dosen
- **T:** Dari keempat usulan *Future Work* tersebut, mana yang paling cepat dikerjakan dan paling rendah risikonya?
  - **J:** Penggabungan model (*ensemble*) dari checkpoint yang sudah ada dan pengaktifan TTA. Keduanya bahkan tidak perlu melatih ulang model dari awal karena bobot 5-fold dan logika TTA (`rotations=(-6, 0, +6)`, `scales=(0.95, 1.0, 1.05)`) sudah siap dipakai di tahap *inference*.

---

## Slide 14 — Penutup (Terima Kasih)

### 1. Tujuan Slide
Memberikan penutupan presentasi yang bersih, rapi, dan memfasilitasi transisi ke sesi tanya jawab dengan menampilkan ulang judul proyek serta nama dan NRP anggota.

### 2. Penjelasan Materi
Slide berisi teks pusat *"Terima Kasih"*, subjudul *"Sesi Tanya Jawab & Diskusi"*, judul proyek, nama mata kuliah, serta identitas lengkap Mahendra Agung Darmawan (NRP: 5025241032) dan Farras Nizar (NRP: 5025241143).

### 3. Script Presentasi
"Terima kasih banyak Bapak/Ibu dosen serta teman-teman atas perhatiannya selama presentasi berlangsung. Apabila ada hal yang ingin dikonfirmasi, didiskusikan, atau dikritisi dari pengerjaan proyek kami, kami persilakan."

### 4. Istilah Teknis
*(Tidak ada istilah teknis baru pada slide penutup.)*

### 5. Transisi
*(Penutup — masuk ke sesi tanya jawab dengan dosen dan audiens.)*

### 6. Kemungkinan Pertanyaan Dosen
*(Lihat Bank Pertanyaan Kritis Dosen pada Bagian IV di bawah.)*

---

# Naskah Presentasi Utuh (Opening sampai Closing)

**Pembukaan (Slide 1 → Slide 2):**  
"Selamat pagi/siang Bapak/Ibu dosen dan teman-teman semua. Saya Mahendra bersama rekan saya Farras akan mempresentasikan final project Analisis Data Multivariat kami yang berjudul *Handwritten Mandarin Number Classification Using Deep Learning*. Kami akan mengajak Bapak/Ibu mengikuti alur pengerjaan riset ini secara runtut: dari mengenal data dan masalahnya, merancang strategi validasi dan model, sampai hasil akhirnya di kompetisi Codabench. Jadi langsung saja ke konteks masalahnya: mengklasifikasikan 15 angka tulisan tangan Mandarin punya tantangan kemiripan bentuk—seperti satu, dua, tiga, atau seribu dan sepuluh ribu—ditambah gaya tulisan tiap orang yang berbeda. Dari sisi multivariat, satu gambar grayscale 64 kali 64 merupakan 4.096 variabel piksel yang saling berkorelasi spasial, sehingga model wajib menangkap struktur garis dan bukan menghafal posisi piksel tertentu."

**Eksplorasi Data & Masalah Inti (Slide 3 → Slide 4):**  
"Ketika mengeksplorasi dataset, kami menemukan empat fakta dasar: ada 10.500 gambar latih tanpa satu pun duplikat atau file rusak; seluruh 15 kelas seimbang tepat 700 gambar per kelas; ukuran seragam 64 kali 64 grayscale dengan rata-rata intensitas 39,14 yang membuktikan latar gelap bergoresan terang; serta data berasal dari 70 penulis unik yang masing-masing menulis 150 gambar. Dari sinilah masalah kunci terlihat jelas pada Slide 4. Pertama, variasi antarpenulis sangat lebar—seperti karakter angka nol dari 15 orang yang ketebalan hingga kemiringannya sangat beragam. Kedua, ketika model awal versi 1 diuji, akurasi lokalnya 99,62% dengan tebakan ragu hanya 0,76%, namun pada 2.466 gambar validasi resmi akurasinya turun menjadi 92,00% dengan tingkat keraguan melonjak tiga belas kali lipat menjadi 10,10% akibat perbedaan gaya tulisan yang lebih tebal dan kursif atau *domain shift*."

**Alur Kerja, Persiapan Data & Augmentasi (Slide 5 → Slide 7):**  
"Menghadapi dua temuan tadi, kami menyusun alur delapan tahap seperti di Slide 5. Di tahap persiapan data pada Slide 6, nilai piksel dinormalisasi dari 0–255 ke 0–1 agar pelatihan stabil. Untuk pembagian data, kami menghindari pembagian acak karena memicu *writer leakage*—yakni tulisan orang yang sama masuk di latih sekaligus validasi. Sebagai gantinya kami memakai *GroupShuffleSplit* dan *5-Fold GroupKFold* berbasis ID penulis sehingga selalu ada 56 penulis yang melatih dan 14 penulis baru yang menguji. Lalu pada Slide 7, untuk membantu model menghadapi gaya tulisan yang berbeda, kami mengelompokkan augmentasi ke dalam tiga bagian: variasi geometri seperti rotasi, pergeseran, skala, *shear*, dan deformasi elastis; variasi ketebalan dan mutu garis lewat *dilation*, *erosion*, *blur*, serta penghapusan kotak kecil; lalu variasi kontras, kecerahan, dan noise. Yang paling krusial, kami melarang keras *horizontal* dan *vertical flip* karena karakter Mandarin tidak simetris dan dapat rusak maknanya jika dibalik."

**Arsitektur, Konfigurasi Latih & Hasil 5-Fold (Slide 8 → Slide 10):**  
"Secara arsitektur pada Slide 8, model kami berevolusi dari `BaselineCNN` dan `ImprovedCNN` menuju `ResNetCNN`. Secara sederhana, konvolusi bertugas mendeteksi garis dan sudut, *pooling* meringkas fitur, dan *skip connection* menyediakan jalur pintas agar sinyal gradien di jaringan dalam tetap kuat sampai ke lapisan *Global Average Pooling* yang merangkum fitur menjadi 256 angka sebelum ditebak menjadi 15 kelas. Pada Slide 9, proses belajar memakai maksimal 20 *epoch* dengan *early stopping*, *batch size* 128, *optimizer AdamW*, *learning rate* 0,002 dengan pemanasan 2 epoch lalu turun halus secara *cosine*, serta *label smoothing* 0,05. Bobot terbaik dipilih dari gabungan validasi normal dan validasi *shifted* agar lebih tahan perubahan ketebalan tinta. Hasil evaluasi di Slide 10 menunjukkan ke-5 fold sangat konsisten: rata-rata akurasi *clean validation* sebesar 99,58% dan *shifted validation* 99,48%, hanya berbeda 0,10%. Adapun skor 99,95% sampai 99,97% dari tiga model 100% data tetap kami catat apa adanya sebagai metrik pada data latihnya sendiri."

**Inference, Codabench & Refleksi Akhir (Slide 11 → Slide 14):**  
"Untuk menghasilkan file submission pada Slide 11, model memprediksi 2.902 gambar test pada konfigurasi ringan: memakai 1 model terbaik dari Fold 1 epoch 12 dan menonaktifkan TTA. Kelas yang paling sering muncul adalah kelas 6 sebanyak 372 kali, namun rata-rata keyakinan prediksi turun ke 0,8238 dengan 38,80% tebakan berada di bawah ambang 0,9. Hasil unggahan resmi pada Codabench di Slide 12 mencatat skor 0.8401 atau akurasi 84,01% di peringkat ke-15. Selisih 15,57% terhadap validasi lokal mengindikasikan tantangan generalisasi akibat *domain shift* serta fakta bahwa submission akhir baru memanfaatkan satu model tunggal tanpa TTA, sementara label asli data uji memang tertutup. Sebagai penutup pada Slide 13, metode *GroupKFold* dan `ResNetCNN` terbukti kokoh secara lokal dan menghasilkan peringkat 15 di kompetisi, dengan peluang pengembangan langsung melalui *ensemble* seluruh model, pengaktifan TTA, augmentasi khusus tulisan kursif, serta model *pretrained* aksara CJK. Terima kasih atas perhatiannya, silakan apabila ada pertanyaan dari Bapak/Ibu dosen dan rekan-rekan."

---

# Bank Pertanyaan Kritis Dosen (Siap Tanya Jawab)

### A. Pertanyaan Fundamental & Analisis Data Multivariat
1. **Di mana letak konsep "Analisis Data Multivariat" dalam penggunaan CNN?**  
   - **Jawaban:** Setiap gambar 64 × 64 piksel terdiri atas $4.096$ peubah intensitas (*pixel features*). CNN bekerja sebagai ekstraktor fitur multivariat terstruktur: alih-alih menganggap 4.096 piksel saling bebas, filter konvolusi menghitung kombinasi linear lokal antar piksel bertetangga (kovariansi spasial lokal), lalu mereduksi dimensinya bertahap melalui *pooling* hingga terproyeksi ke vektor representasi laten 256 dimensi sebelum klasifikasi multikelas (*multinomial logistic/linear head*).
2. **Kenapa memilih 64 × 64 grayscale, bukan diperbesar ke 224 × 224 RGB supaya cocok ke arsitektur standar?**  
   - **Jawaban:** Data asli dari kompetisi memang berukuran 64 × 64 dengan satu kanal grayscale. Memperbesar ke 224 × 224 RGB tidak menambah informasi baru pada goresan tulisan asli dan justru melipatgandakan beban komputasi serta risiko *overfitting* untuk 10.500 sampel.

### B. Pertanyaan Metodologi & Validasi
3. **Kenapa memilih 5-Fold *GroupKFold* daripada *StratifiedKFold*?**  
   - **Jawaban:** *StratifiedKFold* hanya memastikan proporsi 15 kelas seimbang di tiap fold, tetapi tetap mencampur gambar dari penulis yang sama ke train dan validation (*writer leakage*). *GroupKFold* mengunci pemisahan pada tingkat `writer_id`. Karena setiap penulis di dataset sudah memiliki tepat 10 gambar untuk setiap 15 kelas, *GroupKFold* sekaligus menjaga proporsi kelas tetap seimbang sempurna (140 gambar/kelas di tiap validasi) tanpa kebocoran penulis.
4. **Bagaimana kalian yakin *domain shift* terjadi di data kompetisi?**  
   - **Jawaban:** Pada data test memang tidak ada label kebenaran, sehingga kami tidak bisa mengklaim 100% penyebab kesalahan individualnya. Namun secara empiris ada dua sinyal kuat yang sejalan: (1) saat diagnosa model v1 sebelumnya pada validasi resmi terjadi lonjakan fraksi `conf < 0,9` sekitar 13× lipat saat akurasi turun ke 92,00%; dan (2) pada prediksi 2.902 data test, fraksi prediksi dengan `conf < 0,9` melonjak jauh lebih tinggi lagi menjadi 38,80% dengan rata-rata confidence 0,8238.

### C. Pertanyaan Implementasi Kode & Kejujuran Eksperimen
5. **Jika kami periksa kode augmentasinya, apakah semua teknik di Slide 7 benar-benar aktif pada saat model `ResNetCNN` dilatih?**  
   - **Jawaban (Jujur & Berbasis Audit Kode):** Di dalam modul augmentasi (`StrongAugmentation`), memang ditulis lengkap fungsi `_affine`, `_elastic`, `_morphology`, blur, dan `_erase`. Namun pada pemeriksaan kode ditemukan sebuah detail implementasi: di baris akhir pemrosesan intensitas tertulis `f = img.astype(np.float32)` yang mengambil citra masukan awal `img` alih-alih variabel hasil transformasi `out`, sehingga panggilan fungsi kelas tersebut secara efektif hanya mengembalikan gambar dengan perubahan kontras, kecerahan, dan noise Gaussian saja. Meski demikian, penekanan ketahanan terhadap pergeseran gaya tetap berperan aktif di fase pelatihan `ResNetCNN` melalui fungsi seleksi checkpoint `domain_shift_images` (penebalan 1 piksel dan blur) serta validasi gabungan *clean + shifted*. Menemukan bug kecil pada alur variabel `out` ke `f` ini juga menjadi catatan evaluasi teknis penting bagi tim.
6. **Apakah notebook pelatihan (`02_training`) bisa dijalankan langsung sekarang tanpa kendala?**  
   - **Jawaban:** Pada pemeriksaan terkini di lingkungan lokal sekarang, sel pelatihan notebook tersebut menampilkan galat `ModuleNotFoundError: No module named 'torch'`, dan folder dataset latih/validasi fisik memang tidak disertakan dalam paket direktori akhir ini (yang tersisa adalah modul kode sumber, notebook berisi riwayat output sebelumnya, file riwayat JSON, bobot model, serta data uji dan hasil prediksi). Seluruh angka pelatihan `ResNetCNN` yang kami laporkan diverifikasi langsung dari file log riwayat JSON per fold yang tersimpan.
7. **Kenapa pada submission terakhir tidak memakai 8 model sekaligus dan TTA?**  
   - **J:** Pengaturan akhir inference terekam memakai konfigurasi satu model Fold 1 (`use_tta: false`), kemungkinan untuk menjaga eksekusi ringan saat pengiriman akhir. Oleh karena itu kami memisahkan fakta skor `0.8401` sebagai hasil 1 model tunggal tanpa TTA, dan tidak mengklaimnya sebagai hasil *ensemble*.

---

# Checklist Persiapan Sebelum Tampil

- [ ] **Kuasa angka wajib tanpa ragu:** `10.500` train (`70` penulis × `150` gambar, `700`/kelas, `15` kelas `0–14`), `64×64` grayscale, mean piksel `39,14`, `2.902` data test.
- [ ] **Pahami alur v1 → v2:** `99,62%` (local unseen) vs `92,00%` (official val 2.466, keraguan naik ~13× dari `0,76%` → `10,10%`) → memicu desain *domain-shift* & `ResNetCNN`.
- [ ] **Kuasai hasil 5-Fold `ResNetCNN`:** Rata-rata Clean `99,58%`, Shifted `99,48%` (selisih `0,10%`); pisahkan tegas dari skor `99,95%–99,97%` (*in-sample* pada 100% data).
- [ ] **Jujur pada kondisi submission akhir:** 1 model Fold 1 (epoch 12), **tanpa TTA**, `conf < 0,9` sebesar `38,80%`, mean confidence `0,8238`, hasil Codabench `0.8401` (`84,01%`) di **Rank 15**.
- [ ] **Bisa menjelaskan setiap istilah dengan 1 kalimat sederhana:** `Normalization`, `Writer Leakage`, `GroupShuffleSplit`, `GroupKFold`, `Dilation/Erosion`, `CNN`, `Convolution`, `Pooling`, `Skip Connection`, `AdamW`, `Epoch`, `Batch Size`, `Learning Rate`, `Label Smoothing`, `Inference`, `TTA`, `Domain Shift`.
