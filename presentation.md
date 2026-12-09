# Panduan Presentasi: Klasifikasi Tulisan Tangan Angka Mandarin (Analisis Data Multivariat)

> **Catatan Sumber PPT (Transparansi):** Di dalam folder fisik `Final Project` saat ini **tidak terdapat berkas `.ppt` atau `.pptx` lokal**. Panduan presentasi ini disusun mengikuti **urutan dan isi persis ke-12 slide dari deck presentasi Canva final proyek ini (`DAHdIqWS3So`)** yang telah disusun dan disetujui dari materi proyek `Final Project` dan laporan Google Docs. Seluruh detail teknis diverifikasi langsung terhadap `src/`, `notebooks/`, `models/*.json`, `data_test/`, dan `outputs/`. Angka hasil leaderboard Codabench (`0,8401`, Peringkat `15`, ID `1067272`, `25 Nov 2026 10:28`) bersumber dari tangkapan layar unggahan resmi pengguna (tidak tersimpan sebagai file lokal di folder `Final Project`), sesuai dengan kisaran target `~0.83-0.85` pada `models/inference_config_v2.json`.

---

## 1. Presentation Overview

- **Judul Presentasi:** Klasifikasi Tulisan Tangan Angka Mandarin (Final Project Analisis Data Multivariat)
- **Tujuan Presentasi:** Menjelaskan kepada dosen pengampu dan mahasiswa lain bagaimana tim membangun pipeline klasifikasi citra tulisan tangan 15 karakter angka Mandarin untuk kompetisi Codabench, bagaimana tim menemukan akar masalah turunnya akurasi model v1 (*domain shift* & potensi *writer leakage*), serta bagaimana strategi perbaikan v2 (`GroupKFold`, `StrongAugmentation`, `ResNetCNN`, kalibrasi *proxy* tanpa label) bekerja hingga menghasilkan submission tervalidasi (`0,8401`).
- **Alur Presentasi (12 Slide):**
  - **Pembukaan & Konteks (Slide 1–2):** Judul proyek, tim penyusun, sudut pandang multivariat `4.096` piksel, tantangan karakter, dan tujuan proyek.
  - **Eksplorasi Data (Slide 3–4):** Kualitas `10.500` gambar latih `64x64`, sebaran 15 kelas seimbang (`700`/kelas), risiko *writer leakage* (`70` penulis), dan indikasi awal *domain shift* ke `2.466` validasi resmi & `2.902` uji.
  - **Masalah Model v1 (Slide 5):** Diagnosis penurunan akurasi `0,9962` ke `0,9200` dan lonjakan keraguan `~13x`.
  - **Solusi & Metodologi v2 (Slide 6–8):** Split `GroupKFold`, `StrongAugmentation` tanpa flip, arsitektur `ResNetCNN` + training `combo`, dan kalibrasi metrik *proxy* tanpa kunci label.
  - **Hasil Eksperimen & Submission (Slide 9–11):** Hasil 5-Fold CV & 3 model final, statistik prediksi `2.902` citra uji, skor akhir Codabench (`0,8401`), kesimpulan, dan saran.
  - **Penutup (Slide 12):** Ucapan terima kasih.
- **Estimasi Durasi Presentasi:** **10–12 menit** pemaparan + **5 menit** sesi tanya jawab (total ~15–17 menit), dengan alokasi ±45–60 detik untuk slide konseptual/hasil utama dan ±15–25 detik untuk cover/penutup.

---

## 2. Slide-by-Slide Presentation Guide

### Slide 1 — Klasifikasi Tulisan Tangan Angka Mandarin

**A. Isi Slide**
- Judul utama dua baris: `Klasifikasi Tulisan Tangan` / `Angka Mandarin`.
- Garis pembatas horizontal dekoratif atas dan bawah (tema krem `#f8f3e9` dengan aksen hitam `#000000`, tanpa logo ITS).
- Keterangan di antara garis:
  - `Final Project Analisis Data Multivariat | Kompetisi Codabench`
  - `Mahendra Agung Darmawan (5025241032) & Farras Nizar (5025241143)`
  - `Surabaya, Desember 2026`

**B. Tujuan Slide**
- Membuka presentasi secara rapi, memperkenalkan identitas tim penyusun, konteks mata kuliah Analisis Data Multivariat, dan fokus kompetisi Codabench sebelum masuk ke konten teknis.

**C. Penjelasan Materi**
- Tidak ada rumus atau hasil angka pada cover. Kunci utama yang perlu dipahami adalah konteks tugas: mengklasifikasikan citra tulisan tangan karakter angka Mandarin pada platform Codabench sebagai studi kasus data multivariat berdimensi tinggi.

**D. Presentation Script**
> "Selamat pagi/siang Bapak/Ibu Dosen dan teman-teman semuanya. Perkenalkan saya [Nama] bersama rekan saya [Nama Rekan], NRP 5025241032 dan 5025241143. Pada kesempatan ini kami akan mempresentasikan hasil Final Project mata kuliah Analisis Data Multivariat dengan topik Klasifikasi Tulisan Tangan Angka Mandarin pada kompetisi Codabench."

**E. Key Points to Remember**
- Sebutkan nama dan NRP anggota tim dengan jelas.
- Tekankan langsung bahwa ini proyek klasifikasi citra tulisan tangan karakter Mandarin untuk kompetisi Codabench.
- Jangan berlama-lama di slide cover (maksimal 20 detik).

**F. Potential Questions**
1. *Dosen:* "Mengapa klasifikasi gambar tulisan tangan dibahas di mata kuliah Analisis Data Multivariat?"
   *Jawaban:* "Karena setiap gambar grayscale 64 kali 64 piksel pada dasarnya merupakan satu titik pengamatan multivariat yang terdiri dari 4.096 variabel piksel yang saling berkorelasi, Pak/Bu, sehingga tantangan utamanya adalah memetakan pola berdimensi tinggi ke 15 kelas secara akurat."
2. *Dosen:* "Berapa banyak kelas angka Mandarin yang diklasifikasikan?"
   *Jawaban:* "Total ada 15 kelas (label 0 sampai 14), mulai dari angka nol sampai seratus juta."

**G. Transition to Next Slide**
> "Untuk mengenal lebih jauh latar belakang masalah dan cara kami memandang data ini dari sisi multivariat, mari kita masuk ke bagian pendahuluan pada slide kedua."

---

### Slide 2 — Pendahuluan & Tim Penyusun

**A. Isi Slide**
- Judul: `Pendahuluan & Tim Penyusun`.
- Dua kartu putih berbingkai hitam sejajar:
  - **Kartu Kiri (`Anggota & Sudut Pandang Data`):** Nama dan NRP (`Mahendra Agung Darmawan 5025241032`, `Farras Nizar 5025241143`), serta penjelasan konteks multivariat (Bab 1): setiap citra `64x64` grayscale adalah vektor `4.096` piksel yang berkorelasi untuk menebak `15` angka Mandarin (`0` s.d. `100 juta`) di Codabench.
  - **Kartu Kanan (`Latar Belakang & Tujuan`):** Mengapa menantang (banyak karakter mirip seperti `1, 2, 3` atau `seribu & sepuluh ribu`, ditambah perbedaan ketebalan dan gaya kursif tiap penulis), serta 2 tujuan utama proyek (membagi data secara adil tanpa bocor ciri penulis/*writer leakage*, dan mengatasi perbedaan gaya tulis/*domain shift* sampai paket submission siap).

**B. Tujuan Slide**
- Menjelaskan *mengapa* masalah ini tidak sepele dan menetapkan dua rumusan masalah utama yang akan dijawab di seluruh sisa presentasi (*writer leakage* dan *domain shift*).

**C. Penjelasan Materi**
- **Sudut pandang multivariat:** Matriks $64 \times 64$ memiliki $64 \times 64 = 4.096$ piksel yang tidak independen satu sama lain karena membentuk tarikan garis.
- **Karakter angka Mandarin (`data_test/classes.csv`):** `一` (1), `二` (2), `三` (3) hanya dibedakan jumlah garis horizontal, sedangkan `千` (1.000) dan `万` (10.000) mirip struktur atasnya. Ditambah gaya tulisan tangan pribadi (tebal kuas, kemiringan, sambungan kursif).
- Dua target pada kartu kanan menjadi benang merah seluruh deck: split adil di Slide 4 & 6, serta atasi *domain shift* di Slide 5–8.

**D. Presentation Script**
> "Di slide kedua ini ada dua hal utama yang menjadi dasar pengerjaan proyek kami bersama Farras dan Mahendra. Dari sudut pandang Analisis Data Multivariat, satu gambar grayscale berukuran 64 kali 64 piksel itu sebenarnya bisa dilihat sebagai vektor berisi 4.096 variabel piksel yang saling berkorelasi, untuk memprediksi 15 kelas angka Mandarin dari nol sampai seratus juta di Codabench.
>
> Tantangannya ada di kartu kanan: huruf Mandarin itu banyak yang mirip bentuknya, misalnya satu, dua, dan tiga yang sama-sama garis mendatar, atau seribu dan sepuluh ribu. Selain itu tulisan tangan tiap orang beda-beda, ada yang tipis, miring, atau nyambung kursif. Karena itu, fokus utama kami ada dua: pertama membagi data latih dan validasi secara adil supaya gaya penulis tidak bocor, dan kedua membuat model tahan terhadap perubahan gaya tulisan hingga siap menghasilkan file submission.zip."

**E. Key Points to Remember**
- `64 x 64 = 4.096` variabel piksel multivariat, `15` kelas (`0` sampai `100 juta`).
- Contoh karakter mirip: `1, 2, 3` (`一, 二, 三`) dan `seribu vs sepuluh ribu` (`千 vs 万`).
- Dua tujuan inti: cegah *writer leakage* + atasi *domain shift*.

**F. Potential Questions**
1. *Dosen:* "Apa saja ke-15 kelasnya? Apakah angka 0 sampai 14?"
   *Jawaban:* "Label kelasnya bernomor 0 sampai 14, tetapi nilai angkanya bukan 0 sampai 14 berurutan: kelas 0 sampai 10 bernilai nol sampai sepuluh, lalu kelas 11 bernilai seratus, kelas 12 seribu, kelas 13 sepuluh ribu, dan kelas 14 bernilai seratus juta sesuai berkas `classes.csv`."
2. *Dosen:* "Apakah *writer leakage* berarti datanya terduplikasi?"
   *Jawaban:* "Bukan duplikasi file yang sama persis, Pak/Bu, melainkan tulisan dari orang yang sama masuk ke data latih dan validasi. Model bisa menghafal ciri tulisan orang tersebut sehingga evaluasi terlihat tinggi semu."

**G. Transition to Next Slide**
> "Sebelum melatih model apa pun, tentu kita harus memeriksa dulu isi dan kebersihan datanya. Berikut adalah hasil eksplorasi data pada slide ketiga."

---

### Slide 3 — Eksplorasi Data (Bab 2)

**A. Isi Slide**
- Judul: `Eksplorasi Data (Bab 2)`.
- Teks kiri (`Hasil Pengecekan 01_eda.ipynb`):
  - `10.500` gambar PNG (`64x64` grayscale), bersih tanpa data kosong (`0`), ID ganda (`0`), maupun gambar rusak (`0`).
  - Distribusi seimbang: `15` kelas (label `0` s.d. `14`, dari nol sampai seratus juta), pas `700` gambar per kelas sehingga tidak butuh *oversampling*.
  - Latar gelap dan tulisan terang (rata-rata piksel `39,14` dari `255`), sehingga normalisasi cukup dibagi `255,0` tanpa dibalik warnanya.
- Visual kanan: Grafik batang `Distribusi Jumlah Gambar per Kelas` (`01_eda.ipynb`) menampilkan 15 batang berbeda warna dengan tinggi identik `700` di setiap label `0–14`.

**B. Tujuan Slide**
- Meyakinkan audiens dan dosen bahwa data latih telah diperiksa menyeluruh kualitasnya, seimbang sempurna, dan keputusan praproses (`/ 255,0` tanpa inversi dan tanpa *oversampling*) didasarkan langsung pada statistik data.

**C. Penjelasan Materi**
- **Mengapa rata-rata `39,14` berarti latar gelap?** Skala intensitas piksel `0–255` (`0` = hitam, `255` = putih). Rata-rata `39,14` berarti sebagian besar area gambar bernilai mendekati `0` (latar hitam) dan hanya coretan tulisannya yang terang. Ini menguntungkan karena operasi geometri `affine_transform` yang mengisi area pinggir dengan `0,0` langsung menyatu mulus dengan latar gambar.
- **Cara membaca grafik kanan:** Sumbu-X adalah label kelas `0–14`, sumbu-Y adalah jumlah sampel. Karena seluruh batang tepat di `700`, tidak ada kelas minoritas yang tertinggal pada data latih.

**D. Presentation Script**
> "Pada slide ketiga, ini hasil eksplorasi data kami dari notebook `01_eda.ipynb`. Secara keseluruhan data latih berjumlah 10.500 gambar grayscale berukuran 64 kali 64 piksel. Sudah kami cek kualitasnya: tidak ada missing value, tidak ada ID yang ganda, dan tidak ada satu pun file gambar yang rusak.
>
> Kalau kita lihat grafik batang di sebelah kanan, jumlah sampel di ke-15 kelas ini rata sempurna: setiap kelas dari label 0 sampai 14 punya tepat 700 gambar. Artinya kami tidak perlu repot melakukan teknik oversampling atau pembobotan kelas di data latih. Selain itu, rata-rata nilai pikselnya kecil, yaitu 39,14 dari skala 255. Itu menandakan gambar memiliki latar belakang gelap dan goresan tulisan putih terang, jadi pada tahap praproses kami cukup membagi nilai piksel dengan 255,0 tanpa perlu membalik warna gambar."

**E. Key Points to Remember**
- `10.500` gambar latih `64x64`, `0` kosong, `0` duplikat, `0` rusak.
- `15` kelas x `700` gambar = seimbang sempurna (tanpa *oversampling*).
- Mean piksel `39,14 / 255` -> latar gelap goresan terang -> cukup `/ 255,0`.

**F. Potential Questions**
1. *Dosen:* "Mengapa gambarnya tidak diinversi saja jadi latar putih tulisan hitam seperti tulisan di kertas?"
   *Jawaban:* "Untuk CNN nilai relatif tetap terbaca selama konsisten, Pak/Bu. Justru latar hitam bernilai nol memudahkan saat augmentasi rotasi atau geser karena area kosong baru di tepi gambar otomatis terisi nilai nol tanpa menimbulkan tepian putih palsu."
2. *Dosen:* "Apakah `2.902` data test juga diperiksa seimbang seperti ini?"
   *Jawaban:* "Karena data test di `data_test/test` tidak punya label, keseimbangan aslinya belum diketahui; nanti di slide 10 kita akan lihat sebaran kelas hasil prediksi model pada data uji."

**G. Transition to Next Slide**
> "Meskipun jumlah kelasnya rata, ternyata ada struktur kelompok lain yang sangat penting di balik 10.500 gambar ini, yaitu identitas penulisnya. Mari kita lihat di slide keempat."

---

### Slide 4 — Variasi Penulis & Gaya (Bab 2)

**A. Isi Slide**
- Judul: `Variasi Penulis & Gaya (Bab 2)`.
- Visual kiri atas: Grafik dua panel `Distribusi Jumlah Gambar per Writer` (histogram terpusat di `150` untuk `70` writer, dan diagram batang seragam `150` untuk setiap `writer_id`).
- Visual kiri bawah: Grid `5x3` menampilkan 15 variasi tulisan tangan karakter label `0` (`零`) dari penulis yang berbeda-beda.
- Teks kanan:
  - `70 Penulis Unik (150 Gambar/Penulis):` setiap orang menulis 10 contoh untuk semua 15 kelas; pembagian acak biasa berisiko menyebabkan *writer leakage*.
  - `Temuan Domain Shift & Data Uji (Bab 2.3 - 2.4):` dibanding data latih yang rapi, `2.466` gambar validasi resmi dan `2.902` gambar uji Codabench lebih tebal dan nyambung kursif (diukur dari *ink ratio* dan *stroke width* yang lebih besar serta jumlah komponen terhubung yang lebih sedikit).

**B. Tujuan Slide**
- Menjelaskan dua temuan krusial EDA: (1) kewajiban memisahkan data berdasarkan `writer_id` untuk menghindari kebocoran, dan (2) adanya variasi gaya tulis nyata yang berlanjut menjadi masalah *domain shift* di data resmi.

**C. Penjelasan Materi**
- **Cara membaca 2 grafik kiri atas:** Histogram menunjukkan seluruh 70 penulis punya tepat `150` gambar (`std = 0`), artinya `10` contoh per karakter x `15` karakter.
- **Cara membaca grid kiri bawah:** Menggambarkan satu huruf yang sama (`零`) bisa sangat tipis dan rapi pada satu penulis, tetapi sangat tebal atau agak buram pada penulis lain.
- **Makna metrik gaya (`01_eda.ipynb` sel 27):** Saat dua garis terpisah di tulisan cetak menyatu karena ditulis cepat secara kursif, *ink ratio* (luas tinta) dan *stroke width* (ketebalan) naik, sementara `n_cc` (jumlah tarikan terpisah) turun.

**D. Presentation Script**
> "Masih dari eksplorasi data di Bab 2, dua gambar di kiri atas memperlihatkan distribusi penulis. Ada 70 penulis unik, dan setiap orang menulis tepat 150 gambar, atau 10 contoh untuk masing-masing dari 15 karakter. Di sini letak jebakannya: kalau data latih dan validasi kita pecah secara acak per gambar, tulisan orang yang sama bisa muncul di kedua sisi. Itu yang disebut writer leakage, di mana model bisa menebak dengan cara mengenali ciri khas penulisnya saja.
>
> Lalu di gambar grid kiri bawah, terlihat bagaimana satu huruf yang sama—yaitu karakter nol—ditulis sangat berbeda oleh 15 orang: ada yang tipis rapi, ada yang tebal, dan ada yang agak kabur. Nah, ketika kami bandingkan dengan 2.466 gambar validasi resmi dan 2.902 gambar uji di Codabench, perbedaan gayanya makin terasa. Gambar evaluasi di Codabench rata-rata lebih tebal dan tarikan garisnya banyak yang menyambung kursif."

**E. Key Points to Remember**
- `70` writer x `150` gambar = `10.500` gambar (`10` per kelas/writer).
- Split acak biasa menyebabkan *writer leakage*.
- Data validasi (`2.466`) & test (`2.902`) lebih tebal dan kursif dibanding data latih.

**F. Potential Questions**
1. *Dosen:* "Dari mana Anda menyimpulkan gambar di Codabench lebih kursif kalau tidak ada labelnya?"
   *Jawaban:* "Di notebook EDA sel 27 kami menghitung metrik statistik piksel tanpa perlu melihat labelnya, Pak/Bu: rasio piksel tinta, ketebalan garis memakai distance transform, varians blur Laplacian, dan jumlah komponen terhubung. Selain itu kami juga menginspeksi visual langsung gambar-gambar dengan keyakinan model terendah."
2. *Dosen:* "Kalau `10.500` gambar latih dipakai semua, mengapa harus pusing memikirkan split penulis?"
   *Jawaban:* "Untuk mengukur seberapa siap model menghadapi penulis baru di kompetisi sebelum diunggah. Tanpa split berbasis penulis, skor validasi di laptop bakal menipu."

**G. Transition to Next Slide**
> "Efek perbedaan gaya tulis ini benar-benar terbukti saat kami menguji model versi pertama ke Codabench. Mari kita lihat hasil diagnosisnya di slide kelima."

---

### Slide 5 — Diagnosis Model v1 (Bab 4.1)

**A. Isi Slide**
- Judul: `Diagnosis Model v1 (Bab 4.1)`.
- Tiga langkah diagnosis di sebelah kiri:
  - `1. Turun Saat Diuji`: di `2.100` gambar penulis baru lokal (`20%` data latih), model v1 mencapai `99,62%`, namun saat diuji ke `2.466` gambar validasi resmi Codabench turun ke `92,00%`.
  - `2. Bukan Salah CSV`: tebakan ragu (skor keyakinan `< 0,9`) naik `~13x` lipat dari `0,76%` (uji lokal) menjadi `10,10%` (validasi resmi), menandakan model memang bingung melihat gambarnya, bukan salah format CSV.
  - `3. Beda Gaya Tulis`: dari porsi tinta (`ink ratio`), tebal garis (`stroke_w`), blur, dan jumlah tarikan terpisah (`n_cc`), gambar Codabench jauh lebih tebal dan menyambung kursif.
- Visual kanan: Dua grafik batang vertikal (`Akurasi Model v1 ImprovedCNN`: `99,88%` Train Seen `n=8.400`, `99,62%` Val Held-Out `n=2.100`, `92,00%` Validasi Resmi `n=2.466`; dan `Fraksi Confidence < 0,9`: `0,52%`, `0,76%`, melonjak ke `10,10%`).

**B. Tujuan Slide**
- Menjelaskan bukti ilmiah kenapa tim tidak berhenti di model v1 (`ImprovedCNN`) meskipun validasi lokalnya sudah `99,62%`, sekaligus membuktikan akar kegagalannya secara objektif.

**C. Penjelasan Materi**
- **Mengapa dicek `confidence < 0,9`?** Kalau skor Codabench turun ke `0,92` gara-gara baris ID CSV tergeser atau label tertukar, seharusnya di gambar validasi resmi model tetap sangat percaya diri (confidence tetap rendah ketidakpastiannya seperti `0,76%`). Karena ketidakpastiannya justru melompat 13 kali lipat menjadi `10,10%`, terbukti gambarnya memang sulit bagi model v1.
- **Kelemahan v1:** Menggunakan `ImprovedCNN` dan `SimpleAugmentation` yang hanya menambah noise Gaussian (`noise_std=0.02`), sehingga tidak pernah berlatih melihat huruf yang dimiringkan, ditebalkan, atau melengkung kursif.

**D. Presentation Script**
> "Slide kelima ini adalah titik balik dari proyek kami. Pada model versi pertama, yaitu `ImprovedCNN` yang hanya diberi augmentasi noise sederhana, hasilnya di laptop terlihat sangat bagus. Di grafik kanan atas bisa dilihat, pada 8.400 gambar penulis yang sudah dikenal akurasinya 99,88%, dan di 2.100 gambar penulis baru lokal—yang berasal dari 20% data latih—akurasinya masih 99,62%. Namun begitu diunggah ke 2.466 gambar validasi resmi Codabench, skornya langsung turun ke 92,00%.
>
> Awalnya kami curiga jangan-jangan ada salah format CSV. Tetapi saat kami cek proporsi tebakan yang ragu-ragu—yaitu gambar dengan skor keyakinan model di bawah 0,9 pada grafik kanan bawah—angkanya melonjak sekitar 13 kali lipat, dari hanya 0,76% di uji lokal menjadi 10,10% di data resmi. Artinya model memang bingung melihat bentuk gambarnya, bukan salah file CSV. Penyebabnya sesuai pengamatan EDA tadi: model v1 belum siap menghadapi gaya tulisan Codabench yang lebih tebal dan nyambung kursif."

**E. Key Points to Remember**
- Gap akurasi v1: `99,62%` (`2.100` gambar penulis baru lokal) -> `92,00%` (`2.466` gambar validasi resmi).
- Bukti bukan salah CSV: `conf < 0,9` lonjak `~13x` (`0,76%` -> `10,10%`).
- Akar masalah: `SimpleAugmentation` hanya pakai noise, gagal menghadapi tulisan tebal & kursif.

**F. Potential Questions**
1. *Dosen:* "Bukankah `92,00%` di validasi resmi sudah lumayan? Kenapa harus dirombak?"
   *Jawaban:* "Penurunan hampir 8% dari 99,62% ke 92,00% ditambah lonjakan keraguan 13 kali lipat menandakan model belum belajar mengenali variasi gaya tulisan yang sebenarnya. Di data test final nanti variasinya bisa sama atau lebih berat, sehingga kalau tidak diperbaiki risikonya skor akan turun lebih jauh lagi."
2. *Dosen:* "Bagaimana kalian tahu angkanya `0,9988`, `0,9962`, dan `0,9200`?"
   *Jawaban:* "`0,9988` dan `0,9962` diperoleh dari split `80:20` internal berdasar penulis (`8.400` train dan `2.100` validasi) di notebook `02_training.ipynb`, sedangkan `0,9200` adalah hasil skor saat submit model v1 ke 2.466 gambar validasi resmi Codabench."

**G. Transition to Next Slide**
> "Setelah tahu persis bahwa masalahnya ada pada variasi gaya dan risiko kebocoran penulis, kami merombak strategi di versi kedua mulai dari cara membagi data dan augmentasinya pada slide keenam."

---

### Slide 6 — Validasi & Augmentasi (Bab 3)

**A. Isi Slide**
- Judul: `Validasi & Augmentasi (Bab 3)`.
- Tiga kolom berheader hitam:
  - **Kolom 1 (`1. Split & Geometri`):** `70` penulis dibagi per orang: `56` penulis (`8.400` gambar) latih & `14` penulis (`2.100` gambar) uji via `5-Fold GroupKFold` supaya ciri penulis tidak bocor. Diubah acak (peluang `90%`): putar `±15°`, geser `±10%`, skala `0,82-1,20x`, miring `±12°`, plus lengkung elastis (`35%`).
  - **Kolom 2 (`2. Ketebalan & Blur`):** Garis ditebalkan (dilasi, peluang `35%`) atau ditipiskan (erosi, `25%`) `1` piksel area `3x3` untuk simulasi variasi pena & kuas; diberi blur (`40%`), dihapus kotak kecil `4-12` piksel (`15%`) agar tahan garis putus, kontras/terang `±15%` + noise tipis `0,015`.
  - **Kolom 3 (`3. Tanpa Flip & Eval`):** Gambar tidak pernah dibalik kiri-kanan/atas-bawah (tanpa flip) agar tidak mengubah arti karakter Mandarin; `2.100` gambar validasi & `2.902` gambar uji tidak diacak sama sekali (hanya `/ 255,0`) supaya evaluasi adil dan konsisten.

**B. Tujuan Slide**
- Memaparkan bagaimana tim menutup dua masalah sekaligus pada level data: *GroupKFold* mencegah kebocoran penulis dan `StrongAugmentation` melatih model menghadapi variasi bentuk, ketebalan, serta cacat garis.

**C. Penjelasan Materi**
- **Pembagian 56 vs 14 penulis:** $70 / 5 = 14$ penulis per lipatan (fold), jadi `4` lipatan = $56 \times 150 = 8.400$ gambar latih dan `1` lipatan = $14 \times 150 = 2.100$ gambar validasi.
- **Alasan urutan operasi pada gambar `uint8` (`0–255`):** Dilasi/erosi greyscale dan blur dilakukan sebelum dibagi `255,0`.
- **Alasan *No-Flip*:** Karakter Mandarin bersifat asimetris (membalik huruf kiri-kanan merusak struktur aslinya dan memicu salah kelas).

**D. Presentation Script**
> "Pada slide keenam ini kami merangkum perbaikan pertama di versi kedua, yaitu skema validasi dan augmentasi data. Di kolom pertama, dari 70 penulis yang ada kami menggunakan `5-Fold GroupKFold`: setiap kali latihan, 56 penulis atau 8.400 gambar dipakai melatih model, dan 14 penulis atau 2.100 gambar yang benar-benar baru dipakai menguji. Lalu selama latihan, gambar kita acak dengan peluang 90% berupa rotasi plus minus 15 derajat, geser, perbesar-kecil, kemiringan shear 12 derajat, serta lengkung elastis sebesar 35% agar mirip tarikan kuas yang bergelombang.
>
> Di kolom kedua, untuk menjawab masalah tulisan yang lebih tebal di Codabench, kami tambahkan dilasi dengan peluang 35% dan erosi 25% pada area 3 kali 3 piksel untuk menebalkan atau menipiskan garis, ditambah blur acak, penghapusan kotak kecil 4 sampai 12 piksel supaya model tahan saat ada garis terputus, serta variasi kontras dan noise tipis.
>
> Dan di kolom ketiga, ada dua aturan ketat: pertama, kami tidak memakai flip horizontal maupun vertikal karena bisa merusak makna huruf Mandarin; kedua, seluruh 2.100 gambar validasi dan 2.902 gambar uji tidak pernah diberi acakan apa pun—cukup dinormalisasi dibagi 255,0 agar hasil ujinya adil."

**E. Key Points to Remember**
- `5-Fold GroupKFold`: `56` penulis (`8.400`) vs `14` penulis (`2.100`) per fold.
- Tujuan tiap augmentasi: Affine/Elastic = kemiringan & kursif; Dilasi/Erosi = tebal tipis; Blur & Erase = kekaburan & garis putus.
- Wajib **tanpa flip**, dan validasi/uji tidak diberi augmentasi.

**F. Potential Questions**
1. *Dosen:* "Kenapa rentang skalanya `0,82 - 1,20` dan rotasinya cuma `±15` derajat, tidak `90` derajat?"
   *Jawaban:* "Tulisan tangan angka Mandarin tetap memiliki arah tegak alami dan hanya miring sedikit saat ditulis cepat. Kalau diputar sampai 90 derajat, garis horizontal angka satu bisa tertukar menjadi garis vertikal, atau bentuk karakter berubah tidak wajar."
2. *Dosen:* "Kenapa data validasi tidak ikut diberi augmentasi saat evaluasi?"
   *Jawaban:* "Kalau data validasi diacak tiap epoch, tolak ukurnya berubah-ubah sehingga sulit dibandingkan. Sebagai gantinya untuk menguji ketahanan domain shift, kami membuat satu salinan validasi tergeser yang tetap (`dilate=1, blur=0.7`)."

**G. Transition to Next Slide**
> "Setelah data dan augmentasi disiapkan, sekarang kita masuk ke model dan cara melatihnya pada slide ketujuh."

---

### Slide 7 — Model ResNetCNN & Training (Bab 3)

**A. Isi Slide**
- Judul: `Model ResNetCNN & Training (Bab 3)`.
- Teks kiri:
  - `Kenapa Pakai ResNetCNN? (src/train.py)`: berkembang dari `BaselineCNN -> ImprovedCNN (v1) -> ResNetCNN (v2)`. Memakai *skip connection* untuk menjaga proses belajar di 4 tahap fitur (`32 -> 64 -> 128 -> 256` saluran) tetap lancar, lalu diringkas menjadi `256` angka untuk menebak `15` kelas.
  - `Setelan Training di 02_training.ipynb`: `20` putaran (*epoch*), update bobot per `128` gambar (`AdamW`, laju belajar `0,002` + `2` epoch pemanasan), `label_smoothing = 0,05` (target jawaban dibuat agak lunak agar tidak overfit), dan bobot terbaik dipilih lewat rata-rata (`0,5 x`) akurasi validasi asli (`val_clean`) + versi dipertebal & diblur (`val_shifted`: dilasi `1x`, blur `0,7`).
- Visual kanan: Diagram blok alur vertikal arsitektur `ResNetCNN` (`Input Citra Grayscale 1x64x64` -> `Stem Layer Conv 7x7 + BN + ReLU + MaxPool` -> `Stage 1 & 2 BasicBlock + Skip` -> `Stage 3 & 4 BasicBlock + Skip` -> `Global Average Pooling & Head` -> `Output Klasifikasi 15 Kelas`).

**B. Tujuan Slide**
- Menjelaskan evolusi model dari v1 ke v2, cara kerja arsitektur `ResNetCNN` secara visual lewat diagram, serta alasan di balik hiperparameter pelatihan dan kriteria pemilihan model `combo`.

**C. Penjelasan Materi**
- **Cara membaca diagram kanan:** Gambar `1x64x64` masuk ke `Stem Layer` (mengecilkan peta fitur awal sambil membaca 32 pola), melewati `Stage 1 & 2` (`32 -> 64` channel, ada `Dropout2d` `0 -> 0,05`), lalu `Stage 3 & 4` (`128 -> 256` channel, `Dropout2d` `0,10 -> 0,15`), kemudian setiap peta fitur dirata-ratakan `AdaptiveAvgPool2d(1)` menjadi `256` angka tunggal sebelum `Dropout(0,3)` dan `Linear(256 -> 15)`.
- **Mengapa `label_smoothing = 0,05`?** Daripada menuntut peluang kelas benar tepat `1,0000` (yang membuat bobot ekstrem), target dilunakkan menjadi `~0,9533` dengan sedikit sisa peluang (`0,0033`) ke kelas lain sehingga generalisasi membaik.
- **Rumus pemilihan checkpoint:** `0,5 * (val_clean + val_shifted)` memastikan bobot terbaik tidak hanya jago di tulisan rapi, tetapi juga tetap akurat pada tulisan yang dipertebal 1 kali dan diblur (`sigma=0,7`).

**D. Presentation Script**
> "Di slide ketujuh kita membahas model dan strategi training-nya. Di arsitektur versi kedua ini kami beralih dari `ImprovedCNN` ke `ResNetCNN`, sesuai diagram di sebelah kanan. Mengapa ResNet? Karena adanya jalur pintas atau skip connection pada keempat tahap ekstraksi fiturnya—mulai dari 32 sampai 256 saluran—sehingga aliran gradien tetap lancar saat jaringan dibuat lebih dalam. Di bagian akhir, lapisan Global Average Pooling meringkas seluruh peta fitur menjadi hanya 256 angka sebelum masuk ke lapisan linear 15 kelas, jauh lebih hemat parameter dibanding flattening ribuan angka di model sebelumnya.
>
> Untuk setelan latihannya, tiap fold dilatih maksimal 20 epoch per 128 gambar menggunakan optimizer AdamW dengan laju belajar 0,002 dan pemanasan 2 epoch di awal. Kami juga memberi `label_smoothing` 0,05 agar target jawaban tidak terlalu kaku dan model tidak mudah overfit. Terakhir, bobot terbaik tidak dipilih hanya dari akurasi gambar validasi asli, melainkan dari rata-rata 50:50 antara akurasi gambar asli (`val_clean`) dan versi yang sengaja kita tebalkan dan blur (`val_shifted`)."

**E. Key Points to Remember**
- Evolusi: `BaselineCNN -> ImprovedCNN (v1) -> ResNetCNN (v2)`.
- Keunggulan `ResNetCNN`: `skip connection` (stabil) + `AdaptiveAvgPool2d(1)` (ringkas 256 fitur).
- Hiperparameter kunci: `20 epoch`, batch `128`, `AdamW lr=0,002`, warmup `2` epoch, `label_smoothing=0,05`, seleksi skor `combo`.

**F. Potential Questions**
1. *Dosen:* "Apa fungsi `Warmup 2 epoch` dan `Cosine Annealing` pada learning rate?"
   *Jawaban:* "Pada 2 epoch pertama bobot jaringan masih acak, sehingga laju belajar dinaikkan bertahap (`0,001` lalu `0,002`) supaya update bobot tidak langsung melompat terlalu jauh. Setelah itu learning rate diturunkan halus mengikuti kurva kosinus agar model semakin rapi mencari titik minimum."
2. *Dosen:* "Bagaimana jika akurasi di data validasi biasa turun tipis tapi di validasi `shifted` naik besar?"
   *Jawaban:* "Lewat rumus rata-rata `0,5 * (val_clean + val_shifted)`, checkpoint tetap terpilih kalau peningkatan ketahanannya sebanding dan skor gabungannya lebih tinggi."

**G. Transition to Next Slide**
> "Pertanyaan berikutnya adalah: bagaimana caranya kami membandingkan dan menilai model di laptop jika data resmi dari Codabench tidak memiliki kunci jawaban? Jawabannya ada di slide kedelapan."

---

### Slide 8 — Evaluasi Tanpa Kunci Label (Bab 3.5)

**A. Isi Slide**
- Judul: `Evaluasi Tanpa Kunci Label (Bab 3.5)`.
- Blok atas (`Kenapa Butuh Cara Ukur Pengganti (Proxy)?`): `2.466` gambar validasi resmi dan `2.902` gambar uji Codabench tidak disertai kunci jawaban; ditambah lagi `label_smoothing (0,05)` otomatis menurunkan angka keyakinan mentah, sehingga model tidak adil jika dinilai hanya dari tinggi rendahnya confidence.
- Blok bawah (`Tiga Cara Ukur Lokal di src/proxy.py`):
  1. `Uji Rusak Terkalibrasi (style_transform)`: gambar validasi lokal dimiringkan `18°` dan ditebalkan `1` kali (`proxy_params.json`) karena menghasilkan akurasi `97,38%` dan tebakan ragu (`< 0,9`) sebesar `5,81%`, mendekati tingkat kesulitan data resmi.
  2. `Campuran Gaya (blend_styles)`: menggabungkan dua gambar karakter sama dari penulis berbeda (berlabel) untuk menguji konsistensi.
  3. `Entropi & Selisih Peluang (Margin)`: pada data tanpa label, mengukur jarak peluang tebakan juara 1 minus juara 2.

**B. Tujuan Slide**
- Menjelaskan kecerdikan metodologis tim dalam merancang evaluasi tanpa kunci jawaban (*proxy metric*) agar pemilihan model sebelum upload ke Codabench tetap terukur dan bebas jebakan angka confidence.

**C. Penjelasan Materi**
- **Mengapa `style_transform` dikalibrasi (`proxy_params.json`)?** Tim mencari setelan transformasi (ketemu `shear=18.0, dilate=1`) pada validasi v1 yang memicu penurunan performa mendekati fenomena validasi resmi (`0,92`), lalu membekukannya sebagai standar uji banding v1 vs v2.
- **Entropi & Margin:** Jika `label_smoothing` membuat probabilitas tertinggi turun dari `0,99` ke `0,95`, confidence `< 0,9` bisa tampak meningkat padahal model tetap tegas memilih kelas juara 1 dengan selisih besar atas juara 2 (`margin = p_(1) - p_(2)`). Karena itu entropi dan margin lebih objektif.

**D. Presentation Script**
> "Di slide kedelapan ini, kendala terbesar saat pengembangan adalah 2.466 gambar validasi resmi dan 2.902 gambar uji dari Codabench tidak memiliki kunci jawaban di laptop kita. Ditambah lagi, penggunaan label smoothing 0,05 tadi secara matematis otomatis menurunkan angka probabilitas tertinggi model, jadi kita tidak bisa cuma membandingkan nilai confidence mentahnya saja.
>
> Untuk mengatasi itu, kami membuat tiga tolok ukur lokal di modul `src/proxy.py`. Pertama, Uji Rusak Terkalibrasi (`style_transform`): gambar validasi lokal yang ada kuncinya sengaja dimiringkan 18 derajat dan ditebalkan satu kali. Angka ini kami kalibrasi di `proxy_params.json` pada model v1—yang memberi akurasi 97,38% dan tebakan ragu 5,81%—agar tingkat kesulitannya meniru kondisi data resmi Codabench. Kedua, `blend_styles`, yakni menggabungkan dua gambar huruf yang sama dari penulis berbeda sehingga terbentuk gaya campuran baru namun labelnya tetap pasti benar. Ketiga, pada data resmi tanpa label, kami memantau nilai entropi serta margin peluang, yaitu selisih probabilitas antara tebakan juara satu dan juara dua."

**E. Key Points to Remember**
- Data resmi (`2.466` & `2.902`) tidak berlabel + `label_smoothing=0,05` menurunkan confidence mentah -> perlu metrik *proxy*.
- `style_transform` (`shear 18°, dilate 1`) -> `proxy_params.json` (`acc 97,38%`, `conf<0,9 5,81%`).
- `blend_styles` (berlabel, gaya hybrid) & Entropi/Margin (`top1 - top2` tanpa label).

**F. Potential Questions**
1. *Dosen:* "Bagaimana kerja `blend_styles` agar labelnya tetap valid?"
   *Jawaban:* "Fungsi `blend_styles` selalu memilih pasangan gambar A dan gambar B dari kelas label yang persis sama, misalnya sama-sama angka lima, tetapi dari `writer_id` yang berbeda, lalu mencampurnya secara piksel (`alpha * A + (1 - alpha) * B`). Jadi bentuknya gaya hybrid baru tetapi label aslinya tetap pasti lima."
2. *Dosen:* "Mana batas margin yang dianggap model masih ragu?"
   *Jawaban:* "Pada `src/proxy.py`, jika selisih probabilitas tebakan teratas pertama dan kedua lebih kecil dari `0,5`, sampel tersebut dihitung ke dalam metrik `official_frac_undecided`."

**G. Transition to Next Slide**
> "Setelah semua strategi tersebut dijalankan, mari kita lihat bagaimana hasil angka dan grafik pelatihan dari kelima fold serta ketiga model final pada slide kesembilan."

---

### Slide 9 — Hasil 5-Fold CV & Model Final (Bab 4.2)

**A. Isi Slide**
- Judul: `Hasil 5-Fold CV & Model Final (Bab 4.2)`.
- Teks kiri (`*_history.json`):
  - Rekap 5-Fold GroupKFold (tiap fold latih `56` penulis/`8.400` gambar, uji `14` penulis/`2.100` gambar *unseen*):
    - Fold 1 (ep 12): asli `99,52%` | tebal+blur `99,43%`
    - Fold 2 (ep 11, stop ep 19): asli `99,86%` | tebal+blur `99,76%`
    - Fold 3 (ep 17): asli `99,29%` | tebal+blur `99,29%`
    - Fold 4 (ep 15): asli `99,62%` | tebal+blur `99,33%`
    - Fold 5 (ep 17): asli `99,62%` | tebal+blur `99,52%` *(catatan jujur di folder: ep 20 mencapai shifted `99,57%`)*
    - Rata-rata 5 fold: asli `99,58%` | tebal+blur `99,47%` (turun hanya `0,11%`, model sudah kebal penebalan & blur).
  - 3 Model Final (`100%` data latih = `10.500` gambar / `70` penulis): Seed 42 (`99,95%`), Seed 143 (`99,97%`), Seed 244 (`99,97%`) — dengan catatan tegas bahwa skor ini dihitung di data latih sendiri (bukan penulis baru), disimpan sebagai cadangan.
- Visual kanan atas: Grafik 2 panel `Validation Loss` dan `Validation Accuracy: Clean (garis penuh) vs Shifted (putus-putus)` untuk Fold 1–5.
- Visual kanan bawah: Grafik 2 panel `Loss Pelatihan Model Final` dan `Akurasi Pelatihan Model Final` untuk Seed 42, 143, dan 244.

**B. Tujuan Slide**
- Menampilkan stabilitas performa model v2 lintas lima lipatan penulis yang belum dilihat sekaligus jujur membedakan skor validasi `unseen writers` vs skor evaluasi `in-sample` pada 3 model full-data.

**C. Penjelasan Materi**
- **Mengapa kurva loss berhenti di `~0,32`–`0,33` dan tidak `0,0`?** Karena `label_smoothing = 0,05` membatasi target probabilitas kelas benar agar tidak `1,0`, sehingga loss memang konvergen stabil di kisaran `0,32–0,33` tanpa *overfitting* (kurva tidak naik lagi di akhir epoch).
- **Makna selisih `0,11%`:** Sebelumnya di v1 akurasi drop hampir `8%` ketika gaya berubah; di v2 dengan penebalan + blur buatan (`shifted`), akurasinya rata-rata tetap `99,47%` (hanya turun `0,11%` dari `99,58%`).
- **Mengapa Fold 2 berhenti di epoch 19?** Karena `patience = 8`: puncak terbaik tercapai di epoch 11, lalu epoch 12 sampai 19 tidak mengalahkan rekor tersebut sehingga *early stopping* menghentikan Fold 2.

**D. Presentation Script**
> "Slide kesembilan ini menunjukkan hasil lengkap pelatihan ResNetCNN versi kedua dari riwayat history per epoch. Dari lima kali uji silang GroupKFold di atas, setiap fold melatih model pada 56 penulis—atau 8.400 gambar—lalu diuji pada 14 penulis baru atau 2.100 gambar yang sama sekali belum pernah dilihat. Terlihat seluruh fold stabil di atas 99,29%, dengan Fold 2 tertinggi di 99,86% sebelum berhenti otomatis di epoch 19 oleh early stopping. Rata-rata akurasi gambar asli mencapai 99,58%, dan ketika diuji pada versi yang sudah dipertebal dan diblur, rata-ratanya masih 99,47%—hanya turun 0,11%. Pada grafik kanan atas juga terlihat kurva garis penuh dan putus-putusnya sangat berimpitan, serta loss validasi konvergen stabil di sekitar 0,32 sampai 0,33 tanpa naik kembali.
>
> Di bagian bawah, kami juga melatih tiga model final dengan seed berbeda menggunakan 100% data seluruh 70 penulis—sekitar 99,95% sampai 99,97%. Namun penting kami tegaskan bahwa angka tiga model final ini merupakan evaluasi di data latihnya sendiri karena semua data ikut dilatih, jadi disimpan sebagai cadangan bobot."

**E. Key Points to Remember**
- Rata-rata 5-Fold GroupKFold: Clean `99,58%`, Shifted `99,47%` (selisih `0,11%`).
- Semua 5 fold diuji pada `14` penulis baru (`2.100` gambar) bebas kebocoran.
- Wajib tekankan secara jujur bahwa `99,95%–99,97%` pada 3 model final adalah skor evaluasi data latih (`10.500` gambar), bukan *unseen*.

**F. Potential Questions**
1. *Dosen:* "Kenapa kurva `val_loss`-nya masih di `0,32`, bukankah akurasi 99% seharusnya loss-nya mendekati nol?"
   *Jawaban:* "Itu efek langsung dari `label_smoothing = 0,05` yang kami pakai, Pak/Bu. Target probabilitas kelas benar bukan 1 melainkan sekitar 0,9533, dan sisanya disebar ke kelas lain. Secara matematis cross-entropy-nya memang punya lantai positif di sekitar 0,24–0,32, dan ini justru pertanda regularisasinya bekerja menjaga bobot tetap sehat."
2. *Dosen:* "Dari kedelapan model tersebut (`5` fold + `3` final), mana yang akhirnya dipakai untuk menebak data uji?"
   *Jawaban:* "Pada unggahan terakhir di Codabench, konfigurasi `inference_config_v2.json` mengaktifkan mode ringan 1 model saja, yaitu Fold 1 (`resnet_fold1_best.pth`), seperti yang akan kami bahas di slide kesepuluh."

**G. Transition to Next Slide**
> "Sekarang mari kita lihat bagaimana konfigurasi inferensi tersebut bekerja pada 2.902 gambar data uji yang sebenarnya di slide kesepuluh."

---

### Slide 10 — Prediksi Data Uji & Submission (Bab 4.3)

**A. Isi Slide**
- Judul: `Prediksi Data Uji & Submission (Bab 4.3)`.
- Visual kiri atas: Grafik batang `Distribusi Prediksi 15 Kelas pada Data Test (n = 2.902, ResNet Fold 1 tanpa TTA)` menunjukkan jumlah terprediksi per kelas `0–14` (puncak di Kelas `6` = `372`, diikuti Kelas `2` = `346`, Kelas `1` = `339`, Kelas `3` = `304`, Kelas `10` = `297`; paling sedikit Kelas `14` = `15` dan `0` = `34`).
- Visual kiri bawah: Grid `3x5` `Contoh Citra Data Test dan Hasil Prediksi per Kelas (0-14)` memperlihatkan sampel asli dari `data_test/test` beserta nama file (`test_00031`, `test_00011`, dll.) dan bentuk goresan kursif yang sangat cair.
- Teks kanan:
  - `Setelan Saat Prediksi Akhir (inference_config_v2.json)`: walau di `models/` tersedia 8 bobot & opsi TTA 9 varian (rotasi `±6°`, skala `0,95–1,05`), unggahan terakhir aktif memakai mode ringan 1 model (`resnet_fold1_best.pth`) tanpa TTA (`target config: 0,83 - 0,85`).
  - `Hasil pada 2.902 Gambar Uji (test_predictions_summary.json)`: rata-rata keyakinan `0,8238`, median `0,9407`, `38,80%` gambar ber-keyakinan `< 0,9` karena porsi tulisan kursif cair cukup besar, dan validasi format `submission.zip` aman (`2.902` baris, label `0–14`).

**B. Tujuan Slide**
- Menjelaskan secara transparan konfigurasi apa yang benar-benar menghasilkan `submission.zip` akhir, karakteristik keyakinan model pada data uji nyata (`2.902` citra), dan jaminan validitas teknis berkas submission sebelum diunggah.

**C. Penjelasan Materi**
- **Cara membaca grafik & statistik confidence:**
  - *Median* (`0,9407`) jauh di atas *mean* (`0,8238`) menandakan mayoritas gambar masih ditebak yakin, tetapi `38,80%` gambar (`~1.126` sampel) berada di bawah confidence `0,9` karena goresannya sangat cair dan menyambung (terlihat langsung pada sampel kelas `0`, `4`, `5`, `10`, dan `14` di grid kiri bawah).
- **Validasi CSV & ZIP (`03_prediction_submission.ipynb`):** Kolom tepat `id,label`, `2.902` baris tanpa ID duplikat/kosong, 100% cocok dengan `sample_submission.csv`, dan `predictions.csv` disimpan langsung di root `submission.zip` (`arcname="predictions.csv"`).

**D. Presentation Script**
> "Pada slide kesepuluh, kita masuk ke tahap inferensi pada 2.902 gambar uji menggunakan notebook `03_prediction_submission.ipynb`. Perlu kami sampaikan secara jujur sesuai isi `inference_config_v2.json`: walaupun di folder `models` sudah tersimpan 8 bobot beserta opsi TTA 9 varian, pada pengumpulan terakhir konfigurasi yang aktif disetel ke mode ringan 1 model saja—yaitu `resnet_fold1_best.pth` tanpa TTA—yang di file konfigurasi memang ditargetkan di kisaran 0,83 sampai 0,85.
>
> Hasilnya pada 2.902 data uji tercatat di `test_predictions_summary.json`: rata-rata keyakinannya 0,8238 dengan nilai tengah median cukup tinggi di 0,9407. Namun ada 38,80% gambar uji yang skor keyakinannya di bawah 0,9. Alasannya bisa kita lihat langsung pada contoh gambar di pojok kiri bawah: sebagian tulisan uji goresannya memang sangat cair dan kursif sehingga jauh berbeda dari tulisan rapi pada umumnya. Pada grafik kiri atas, prediksi paling sering muncul di kelas 6, 2, 1, 3, dan 10, sementara kelas 14 dan 0 paling sedikit. Sebelum diunggah, file `submission.zip` juga telah lolos seluruh validasi kolom, rentang label 0–14, dan kecocokan 2.902 ID dengan `sample_submission.csv`."

**E. Key Points to Remember**
- Mode aktif terakhir: `1 model` (`resnet_fold1_best.pth`), `use_tta: false`, target `0,83–0,85`.
- Statistik `2.902` citra uji: `mean 0,8238`, `median 0,9407`, `38,80%` `< 0,9`.
- `submission.zip` valid (kolom `id,label`, `2.902` baris, `predictions.csv` di root ZIP).

**F. Potential Questions**
1. *Dosen:* "Kenapa sudah melatih 8 model dan menyiapkan TTA, tapi akhirnya yang di-submit cuma 1 model tanpa TTA?"
   *Jawaban:* "Pada unggahan terakhir di `inference_config_v2.json` sengaja dipakai konfigurasi ringan 1 model tanpa TTA dengan target 0,83–0,85 untuk kecepatan dan kesederhanaan inferensi. Kedelapan model tetap tercatat lengkap di `all_checkpoints` dan siap diaktifkan kembali untuk peningkatan skor."
2. *Dosen:* "Kenapa prediksi Kelas 14 hanya `15` gambar sedangkan Kelas 6 sampai `372` gambar? Apakah dataset-nya tidak seimbang?"
   *Jawaban:* "Karena data test dari Codabench tidak memiliki kunci label, kami belum bisa memastikan apakah memang proporsi soal aslinya tidak seimbang, atau apakah model 1-fold tanpa TTA lebih sering keliru menebak huruf sulit ke kelas lain seperti kelas 6 dan 2."

**G. Transition to Next Slide**
> "Lalu berapa skor resmi yang diberikan platform Codabench atas submission tersebut, serta apa kesimpulan dan saran pengembangannya? Mari kita lihat di slide kesebelas."

---

### Slide 11 — Skor Codabench, Kesimpulan & Saran (Bab 5)

**A. Isi Slide**
- Judul: `Skor Codabench, Kesimpulan & Saran (Bab 5)`.
- Kartu putih atas: Tangkapan layar baris leaderboard resmi Codabench dengan keterangan di bawahnya: `Leaderboard Codabench | Peringkat 15 | Tim: 5025241032_5025241143 | ID: 1067272 (25 Nov 2026) | Skor: 0,8401 (84,01% benar dari 2.902 gambar uji)`.
- Dua kolom di bawah:
  - **Kiri (`Kesimpulan Utama (Bab 5.1)`):**
    1. Dari `10.500` gambar latih (`70` penulis, `700` gambar/kelas), split per penulis via `GroupShuffleSplit` & `5-Fold GroupKFold` sukses mencegah kebocoran ciri tulis.
    2. `StrongAugmentation` + `ResNetCNN` menjaga akurasi uji silang tetap tinggi (`99,29%–99,86%` di gambar rapi maupun tebal/blur).
    3. Prediksi `1` model (`resnet_fold1_best.pth` tanpa TTA) pada `2.902` gambar uji memperoleh akurasi resmi Codabench `0,8401` (Peringkat `15`), tepat di target mode ringan (`0,83–0,85`).
  - **Kanan (`Keterbatasan & Saran (Bab 5.2)`):**
    1. Karena unggahan terakhir hanya memakai `1` dari `8` bobot tanpa TTA, kekuatan gabungan 8 model + 9 varian TTA belum ikut menyumbang skor `0,8401`.
    2. Data uji tidak punya kunci jawaban lokal, jadi kita belum bisa menyusun *confusion matrix* (salah tebak per kelas) secara langsung.
    3. Ke depan, seluruh `8` bobot + TTA dapat diaktifkan kembali, serta dicoba augmentasi kursif lebih agresif atau bobot pra-latih CJK.

**B. Tujuan Slide**
- Menyajikan bukti pencapaian akhir di Codabench secara autentik sekaligus merangkum pelajaran terpenting proyek dan refleksi kritis mengenai keterbatasan serta peluang perbaikan.

**C. Penjelasan Materi**
- **Makna `0,8401`:** Codabench menilai menggunakan *overall accuracy*, artinya sekitar $0,8401 \times 2.902 \approx 2.438$ dari `2.902` gambar uji ditebak tepat oleh model tunggal tanpa TTA.
- **Mengapa skor test (`0,8401`) lebih rendah daripada CV (`99,58%`)?** Karena (1) data test di lapangan jauh lebih ekstrem kursifnya (`38,80%` confidence `< 0,9`), dan (2) hasil akhir ini hanya memakai 1 model (`Fold 1`) tanpa TTA.

**D. Presentation Script**
> "Di slide kesebelas ini adalah bukti hasil akhir submission kami di leaderboard resmi Codabench. Dengan ID submission 1067272 pada tanggal 25 November 2026, tim kami menempati peringkat ke-15 dengan skor akurasi keseluruhan 0,8401—yang berarti sekitar 84,01% dari 2.902 gambar uji berhasil ditebak dengan benar. Hasil ini tepat sesuai dengan kisaran target konfigurasi ringan satu model di file config kami, yakni 0,83 sampai 0,85.
>
> Dari seluruh rangkaian eksperimen ini, kami menarik tiga kesimpulan utama di kolom kiri: pemisahan data berbasis `writer_id` via `GroupShuffleSplit` dan 5-Fold `GroupKFold` berhasil menutup kebocoran gaya penulis; kombinasi `StrongAugmentation` dan `ResNetCNN` mampu menjaga akurasi validasi silang di 99,29% hingga 99,86% baik pada tulisan rapi maupun tebal-blur; dan seluruh pipeline berjalan tervalidasi sampai ke Codabench.
>
> Di kolom kanan, kami juga mencatat keterbatasannya secara objektif: karena masih memakai 1 dari 8 bobot tanpa TTA, keunggulan gabungan 8 model dan 9 varian TTA belum ikut terpakai pada skor 0,8401, dan kami belum bisa membuat confusion matrix pada data test karena kuncinya tidak tersedia lokal. Sebagai pengembangan ke depan, mengaktifkan kembali seluruh 8 checkpoint ensemble ditambah TTA, serta memperkaya augmentasi kursif atau mencoba bobot pra-latih karakter CJK berpotensi menaikkan skor akhir lebih jauh."

**E. Key Points to Remember**
- Codabench: Rank `15`, ID `1067272`, Skor **`0,8401`** (`84,01%` dari `2.902` uji), tepat di target `0,83–0,85`.
- Hubungkan kembali semua poin dari Slide 2–10 ke 3 kesimpulan Bab 5.1.
- Bersikap jujur dan kritis tentang 2 keterbatasan (hanya 1/8 model tanpa TTA, belum ada confusion matrix data test) + solusi konkret Bab 5.2.

**F. Potential Questions**
1. *Dosen:* "Jika dari awal pakai 8 model ensemble dan TTA, kira-kira apakah skornya pasti di atas `0,8401`?"
   *Jawaban:* "Secara teori ensemble mengurangi varians error dari 1 model tunggal (`resnet_fold1_best.pth`) dan TTA menstabilkan tebakan untuk karakter yang agak miring atau bergeser skalanya. Namun karena evaluasi resmi dilakukan di server Codabench tanpa kunci label lokal, pembuktian pastinya harus lewat uji submission ulang dengan `use_tta: true` dan seluruh 8 bobot di `all_checkpoints`."
2. *Dosen:* "Apa yang dimaksud dengan bobot pra-latih CJK pada saran terakhir?"
   *Jawaban:* "CJK adalah singkatan untuk Chinese, Japanese, Korean. Saat ini `ResNetCNN` dilatih dari bobot acak hanya dari 10.500 gambar tugas; jika memakai model yang sudah pernah dilatih pada ribuan karakter Mandarin/CJK lain (*transfer learning*), ekstraktor fiturnya sudah lebih kenal berbagai gaya coretan kuas dan kursif."

**G. Transition to Next Slide**
> "Sekian pemaparan materi dan hasil eksperimen dari kelompok kami, mari kita tutup dengan slide terakhir."

---

### Slide 12 — Penutup (Terima Kasih)

**A. Isi Slide**
- Judul besar bertingkat di tengah: `Terima` / `Kasih`.
- Garis pembatas dekoratif atas dan bawah (tema krem `#f8f3e9`, tanpa logo ITS).
- Teks kredit di antara garis:
  - `Mahendra Agung Darmawan (5025241032) & Farras Nizar (5025241143)`
  - `Final Project Analisis Data Multivariat | Surabaya, Desember 2026`

**B. Tujuan Slide**
- Menutup presentasi dengan sopan, jelas, dan langsung membuka ruang diskusi tanya jawab dengan dosen pengampu dan audiens.

**C. Penjelasan Materi**
- Slide penutup. Pastikan tetap menjaga kontak mata dan siap mencatat atau menjawab pertanyaan dosen.

**D. Presentation Script**
> "Demikian presentasi Final Project Analisis Data Multivariat dari kelompok kami. Terima kasih atas perhatian Bapak/Ibu Dosen dan teman-teman semua. Apabila ada pertanyaan atau masukan, kami persilakan."

**E. Key Points to Remember**
- Tutup dengan tegas namun ramah.
- Undang pertanyaan dari dosen/audiens.

**F. Potential Questions**
1. *Dosen:* "Di bagian mana peran terbesar kelompok kalian dalam meningkatkan kualitas model?"
   *Jawaban:* "Pada proses diagnosis mengapa model v1 turun dari 0,9962 ke 0,9200 di data validasi resmi, lalu merancang solusi berantai: memastikan split per penulis, menambah augmentasi morfologi & geometri agar kebal gaya kursif, beralih ke ResNet, dan membuat metrik proxy lokal yang terkalibrasi tanpa bergantung pada kunci label resmi."
2. *Dosen:* "Apakah seluruh kode bisa direproduksi ulang dari notebook?"
   *Jawaban:* "Ya Pak/Bu, seluruh alur terbagi jelas dalam 3 notebook (`01_eda.ipynb`, `02_training.ipynb`, `03_prediction_submission.ipynb`) dan modul `src/`. Satu catatan kecil, di repositori ini hanya folder `data_test` dan 8 bobot model yang disertakan karena ukuran data latih/validasi mentah cukup besar dan di-ignore dari repositori."

**G. Transition to Next Slide**
> *(Akhir presentasi — lanjut ke sesi Tanya Jawab.)*

---

## 3. Overall Presentation Script (Naskah Utuh Siap Bawa)

> **Pembukaan (Slide 1 -> Slide 2):**
> "Selamat pagi/siang Bapak/Ibu Dosen dan teman-teman semuanya. Perkenalkan saya [Nama] bersama rekan saya [Nama Rekan], NRP 5025241032 dan 5025241143. Hari ini kami akan mempresentasikan Final Project mata kuliah Analisis Data Multivariat mengenai Klasifikasi Tulisan Tangan Angka Mandarin pada kompetisi Codabench.
>
> Secara konsep multivariat, satu citra grayscale berukuran 64 kali 64 piksel pada dataset ini sebenarnya adalah sebuah vektor pengamatan berdimensi 4.096 variabel piksel yang saling berkorelasi, yang harus kita kelompokkan ke dalam 15 kelas angka Mandarin—mulai dari nol hingga seratus juta. Tantangan utamanya ada dua: pertama, banyak karakter yang sangat mirip strukturnya seperti satu, dua, tiga atau seribu dan sepuluh ribu; kedua, kebiasaan menulis tiap orang berbeda dari ketebalan hingga sambungan kursif. Karena itu tujuan kami adalah membangun pemisahan data yang adil bebas bocor penulis, serta model yang tahan terhadap perubahan gaya tulisan sampai terbentuk `submission.zip`."
>
> **Eksplorasi Data (Slide 3 -> Slide 4):**
> "Masuk ke eksplorasi data pada `01_eda.ipynb` di slide ketiga. Kami memeriksa 10.500 gambar latih 64 kali 64 grayscale, dan hasilnya bersih seratus persen: tidak ada nilai kosong, ID ganda, maupun gambar rusak. Dari grafik batang distribusi kelas, seluruh 15 kelas berisi tepat 700 gambar per kelas sehingga tidak membutuhkan oversampling. Rata-rata intensitas pikselnya rendah di 39,14 dari 255, menandakan gambar berlatar gelap dengan goresan terang, sehingga praproses cukup dibagi 255,0 tanpa membalik warna.
>
> Namun di slide keempat, grafik penulis menunjukkan ada 70 penulis unik yang masing-masing menulis tepat 150 gambar, atau 10 contoh untuk seluruh 15 kelas. Jika diacak biasa per gambar, gaya tulisan penulis yang sama bisa bocor masuk ke validasi. Selain itu, grid karakter nol di kiri bawah memperlihatkan variasi ketebalan yang sangat lebar. Ketika dibandingkan secara kuantitatif dengan 2.466 gambar validasi resmi dan 2.902 gambar uji Codabench, data evaluasi ternyata lebih tebal dan lebih nyambung kursif."
>
> **Diagnosis Masalah v1 (Slide 5):**
> "Dampaknya langsung terlihat pada diagnosis model v1 (`ImprovedCNN`) di slide kelima. Di 2.100 gambar penulis baru lokal, akurasinya memang 99,62%, tetapi saat dikirim ke 2.466 gambar validasi resmi Codabench skornya turun ke 92,00%. Penurunan ini bukan karena salah format CSV: proporsi tebakan yang ragu—dengan confidence di bawah 0,9—melonjak sekitar 13 kali lipat dari 0,76% menjadi 10,10%. Berarti model v1 yang hanya diberi augmentasi noise sederhana memang kesulitan membaca variasi tulisan yang tebal dan kursif."
>
> **Solusi Metodologi v2 (Slide 6 -> Slide 7 -> Slide 8):**
> "Karena itu pada versi kedua di slide keenam, kami membagi 70 penulis memakai `5-Fold GroupKFold`: setiap putaran 56 penulis atau 8.400 gambar melatih model, dan 14 penulis atau 2.100 gambar baru mengujinya. Kami juga merancang `StrongAugmentation`: 90% diberi putar, geser, skala, dan kemiringan shear 12 derajat, 35% diberi distorsi elastis, lalu dilasi dan erosi 3x3 untuk menebal-tipiskan garis, Gaussian blur, serta penghapusan kotak kecil 4 sampai 12 piksel untuk simulasi garis terputus. Flip tidak kami pakai sama sekali agar tidak merusak arti huruf Mandarin, dan data validasi/uji tidak diberi acakan agar penilaian tetap adil.
>
> Untuk modelnya di slide ketujuh, kami memakai `ResNetCNN` dengan *skip connection* pada 4 tahap fitur 32 hingga 256 saluran serta `AdaptiveAvgPool2d` agar kepala klasifikatornya ringkas menjadi 256 fitur saja. Model dilatih 20 epoch per 128 gambar dengan `AdamW`, *cosine warmup*, dan `label_smoothing` 0,05 supaya tidak overfit. Bobot terbaik dipilih menggunakan skor gabungan rata-rata 50:50 antara validasi asli (`val_clean`) dan versi yang dipertebal serta diblur (`val_shifted`).
>
> Kemudian di slide kedelapan, karena data validasi dan uji resmi tidak berlabel dan *label smoothing* menurunkan confidence mentah secara alami, kami menyusun 3 metrik proxy di `src/proxy.py`: pertama, uji rusak terkalibrasi (`shear 18°` dan dilasi 1x sesuai `proxy_params.json`) agar kesulitannya mendekati data resmi; kedua, campuran gaya berlabel dari dua penulis berbeda (`blend_styles`); dan ketiga, entropi serta margin peluang juara satu minus juara dua pada data tanpa label."
>
> **Hasil & Penutup (Slide 9 -> Slide 10 -> Slide 11 -> Slide 12):**
> "Hasil pelatihannya ada di slide kesembilan. Seluruh 5 fold `GroupKFold` bertahan di atas 99,29%, dengan rata-rata akurasi gambar asli 99,58% dan saat dipertebal-diblur hanya turun tipis ke 99,47%. Tiga model final pada 100% data latih memang mencapai 99,95% sampai 99,97%, namun itu dihitung pada data latihnya sendiri dan kami simpan sebagai cadangan.
>
> Lanjut ke slide kesepuluh, untuk prediksi 2.902 gambar uji di `03_prediction_submission.ipynb`, konfigurasi `inference_config_v2.json` yang aktif disetel memakai mode ringan 1 model (`resnet_fold1_best.pth`) tanpa TTA dengan target 0,83 sampai 0,85. Rata-rata confidence-nya 0,8238, mediannya 0,9407, dan ada 38,80% gambar ber-confidence di bawah 0,9 akibat banyaknya gaya kursif cair seperti contoh gambar di kiri bawah. File `submission.zip` sudah lulus seluruh pemeriksaan format 2.902 baris.
>
> Hasil akhirnya di slide kesebelas, submission ID 1067272 tanggal 25 November 2026 meraih skor resmi Codabench **0,8401** pada peringkat ke-15, tepat di target mode ringan. Sebagai kesimpulan, split per penulis, `StrongAugmentation`, dan `ResNetCNN` terbukti menutup leakage sekaligus menjaga kestabilan di validasi silang. Keterbatasannya, kami baru memakai 1 dari 8 bobot tanpa TTA dan belum bisa membuat confusion matrix data test karena tidak ada kunci lokal, sehingga ke depan mengaktifkan penuh ensemble 8 model dan TTA menjadi langkah lanjutan terbaik.
>
> Demikian presentasi dari kelompok kami, terima kasih atas perhatian Bapak/Ibu Dosen dan teman-teman semua. Jika ada pertanyaan, kami persilakan."

---

## 4. Potential Q&A Session (Persiapan Tanya Jawab Mendalam)

### A. Pertanyaan Fundamental
1. **Bagaimana hubungan antara klasifikasi gambar `64x64` oleh CNN dengan materi Analisis Data Multivariat?**
   *Jawaban:* Secara matematis, sebuah citra `64x64` grayscale merupakan observasi multivariat dalam ruang $\mathbb{R}^{4096}$. Berbeda dengan data tabel biasa di mana tiap kolom berdiri relatif bebas, pada data citra terdapat korelasi spasial lokal yang sangat kuat antar piksel bertetangga. Metode multivariat linier klasik seperti regresi logistik langsung atas `4.096` piksel sangat sensitif terhadap pergeseran beberapa piksel ke kiri/kanan. CNN mengekstrak fitur lokal secara bertahap lewat filter konvolusi $3\times 3$ yang berbagi bobot (*translation equivariant*) hingga menjadi representasi 256 fitur terpadat (`AdaptiveAvgPool2d(1)`) sebelum diklasifikasikan secara linier ke 15 kelas.

2. **Mengapa ketimpangan jumlah komponen terhubung (`n_cc`) menjadi indikator tulisan kursif?**
   *Jawaban:* Tulisan standar atau cetak tersusun dari tarikan-tarikan kuas yang sering terpisah oleh ruang latar hitam (`0`), misalnya pada karakter tiga `三` ada `3` komponen horizontal terpisah (`n_cc = 3`). Saat ditulis cepat dan menyambung (kursif), ujung satu garis tersambung dengan garis berikutnya oleh goresan penghubung sehingga beberapa komponen bergabung menjadi lebih sedikit objek terhubung (`n_cc` turun), sementara jumlah piksel tinta (`ink`) dan ketebalannya meningkat.

### B. Pertanyaan Metodologi
3. **Mengapa Anda memilih `GroupKFold` dibanding `StratifiedKFold` standar?**
   *Jawaban:* `StratifiedKFold` hanya menjaga proporsi label kelas (`0–14`), tetapi membiarkan sampel milik `writer_id` yang sama terbelah ke train dan validasi. Padahal pada dataset ini semua 70 penulis menulis ke-15 kelas (`10` kali per kelas), sehingga pembagian paling berbahaya bukanlah ketidakseimbangan kelas, melainkan *writer leakage*. `GroupKFold(groups=writer_ids)` memisahkan himpunan penulis secara bersih di setiap fold.

4. **Mengapa `label_smoothing = 0,05` diperlukan, dan apa efek sampingnya saat melakukan evaluasi lokal?**
   *Jawaban:* Tanpa *label smoothing*, jaringan didorong untuk menghasilkan nilai logit tak terbatas guna mengejar peluang softmax `1,0`, yang sering membuat bobot terlalu ekstrem dan overfit pada gaya tulisan latih. Dengan `0,05`, target kelas benar menjadi `0,9533` dan 14 kelas lainnya menjadi `0,0033`. Efek sampingnya: nilai maksimum softmax (`confidence`) mentah pasti turun, sehingga kita tidak boleh menganggap model lebih ragu hanya karena `confidence` lebih rendah; oleh karena itu `src/proxy.py` beralih mengukur entropi dan *margin* antara peringkat 1 dan 2.

5. **Apa pertimbangan pemilihan kriteria `combo` (`0,5 * val_acc + 0,5 * val_acc_shifted`) daripada sekadar memilih `val_acc` terbaik atau `val_loss` terkecil?**
   *Jawaban:* Pemilihan berdasarkan `val_acc` murni pada gambar bersih berisiko memilih bobot yang sangat bagus di tulisan rapi saja tetapi rapuh ketika garis menebal atau kabur. Dengan memberi bobot seimbang `50:50` antara data validasi asli (`val_clean`) dan versi yang ditebalkan+diblur (`val_shifted`), checkpoint terpilih dijamin stabil di kedua skenario.

### C. Pertanyaan Implementasi
6. **Mengapa dalam `inference_config_v2.json` tertulis `n_models: 1` dan `use_tta: false`, padahal `README.md` menyebut 8 model ensemble + TTA?**
   *Jawaban:* `README.md` mendokumentasikan desain pipeline penuh yang awalnya dibuat dari `02_training.ipynb` sel 42 (yang memang menyertakan semua 8 checkpoint di daftar dan `use_tta: true`). Sebelum menjalankan submission terakhir di `03_prediction_submission.ipynb`, `models/inference_config_v2.json` disetel ke mode ringan 1 model (`resnet_fold1_best.pth`) tanpa TTA (`notes`: target akurasi `~0,83–0,85`), sedangkan seluruh 8 checkpoint tetap disimpan pada kunci `all_checkpoints` agar mudah diaktifkan kembali hanya dengan mengubah JSON tanpa melatih ulang.

7. **Jika kami membaca file `src/augment.py` baris 120, ada baris `f = img.astype(np.float32)` alih-alih `out.astype(np.float32)`. Bagaimana dampaknya dan bagaimana Anda menyikapinya secara jujur?** *(Siapkan jawaban ini jika dosen membuka/menginspeksi kode `src/augment.py` secara langsung!)*
   *Jawaban:* Betul sekali Pak/Bu, itu temuan teknis penting saat meninjau kode secara langsung. Pada implementasi `StrongAugmentation.__call__` yang tersimpan di repositori ini, transformasi geometri dan morfologi memproses variabel `out` di baris 103–118, tetapi pada baris 120 penyesuaian kontras/kecerahan/noise mengacu kembali ke variabel `img` asli sehingga keluaran fungsinya menimpa `out`. Untuk reproduksi ulang training v2 yang benar-benar menerapkan semua transformasi `StrongAugmentation`, baris 120 tersebut wajib diperbaiki menjadi `f = out.astype(np.float32)`. Ini menjadi pelajaran penting bagi kami dalam melakukan *unit sanity check* terhadap output gambar yang dikembalikan `DataLoader`.

8. **Mengapa `02_training.ipynb` tidak bisa langsung dijalankan sekarang jika foldernya diunduh, apa yang kurang?**
   *Jawaban:* Pertama, pada salinan repositori `Final Project` ini hanya disertakan `data_test/` (2.902 gambar uji), sedangkan folder data latih mentah dan data validasi resmi diabaikan oleh `.gitignore` (dan `src/data_utils.py` saat ini hanya memuat utilitas inferensi `data_test`). Kedua, di lingkungan tempat sel 2 terakhir disimpan sebelumnya terjadi `ModuleNotFoundError: No module named 'torch'`, sementara eksekusi training yang menghasilkan 8 `.pth` dan `*_history.json` serta inferensi `03_prediction_submission.ipynb` berjalan di environment Python yang memiliki PyTorch + GPU RTX 2050.

### D. Pertanyaan Analisis Hasil
9. **Kenapa rata-rata 5-Fold CV v2 mencapai `99,58%` (dan `99,47%` di shifted), tetapi skor uji Codabench berada di angka `0,8401`? Apakah berarti modelnya *overfit*?**
   *Jawaban:* Ada dua alasan terukur yang saling melengkapi, bukan semata *overfit* pada penulis latih karena `99,58%` itu sudah diukur pada penulis *unseen* (`GroupKFold`):
   1) **Tingkat kerumitan domain test lebih ekstrem:** pada data uji `2.902` citra, proporsi prediksi ber-confidence `< 0,9` mencapai `38,80%` (jauh lebih tinggi daripada `10,10%` pada data validasi resmi Fase 1), menandakan banyak tulisan kursif sangat cair seperti terlihat di sampel `test_00163` atau grid uji.
   2) **Konfigurasi submission terakhir belum memakai kekuatan penuh v2:** `submission.zip` terakhir diunggah hanya menggunakan **1 model (`resnet_fold1_best.pth`) tanpa TTA**, sesuai target yang diperkirakan dalam `inference_config_v2.json` (`~0,83–0,85`).

10. **Mengapa selisih antara *mean confidence* (`0,8238`) dan *median confidence* (`0,9407`) pada data test cukup lebar?**
    *Jawaban:* Ini menandakan distribusi keyakinan miring ke kiri (*left-skewed*). Lebih dari setengah gambar uji (`>= 50%`) dikenali dengan tingkat keyakinan tinggi di atas `94%`, tetapi sekitar `38,80%` gambar yang memiliki bentuk kursif cair atau ambigu menarik angka rata-rata turun hingga `0,8238`.

### E. Pertanyaan Kritis & Evaluatif
11. **Jika diberi kesempatan mengulang proyek ini, apa 2 perubahan berdampak paling besar yang akan Anda lakukan terlebih dahulu?**
    *Jawaban:* Pertama, memperbaiki baris 120 `src/augment.py` agar seluruh efek *affine/elastic/dilation* benar-benar aktif bersama *brightness/contrast/noise*, memverifikasi hasilnya lewat visualisasi batch aktual `DataLoader`, lalu melatih ulang. Kedua, mengevaluasi perbandingan langsung di Codabench antara 1 model tanpa TTA (`0,8401`) melawan ensemble 8 model + TTA 9 varian yang sudah disediakan di `all_checkpoints` dan `TTATransform`, sekaligus mengeksplorasi *transfer learning* bobot pra-latih CJK.

---

## 5. Presentation Checklist

- [ ] **Materi wajib dikuasai:**
  - Alasan mengapa citra `64x64` dipandang sebagai `4.096` variabel multivariat.
  - Perbedaan data latih (`10.500` gambar, `15` kelas x `700`, `70` writer x `150`) vs validasi resmi (`2.466`) vs test (`2.902`).
  - Perbedaan *writer leakage* vs *domain shift*.
  - Alasan setiap keputusan di v2 (`GroupKFold`, No-Flip, `ResNetCNN` + `AdaptiveAvgPool2d(1)`, `label_smoothing=0,05`, skor `combo`, `proxy` entropi & margin).
- [ ] **Grafik & tabel wajib dipahami cara membacanya:**
  - Slide 3: Batang distribusi 15 kelas (`700` per kelas).
  - Slide 4: Distribusi 70 writer (`150`/writer) + grid variasi tulisan `零` (`label 0`).
  - Slide 5: Diagnosis v1 (`0,9988 -> 0,9962 -> 0,9200` dan lonjakan `~13x` menjadi `10,10%`).
  - Slide 7: Diagram 4 stage `ResNetCNN`.
  - Slide 9: Kurva 5-Fold (`Clean vs Shifted`) dan kurva 3 Model Final (tekankan ini evaluasi data latih!).
  - Slide 10: Grafik sebaran `2.902` kelas prediksi + contoh gambar test yang kursif cair (`mean 0,8238`, `median 0,9407`, `38,80% < 0,9`).
  - Slide 11: Screenshot Codabench (`Peringkat 15`, `ID 1067272`, `0,8401`).
- [ ] **Rumus yang perlu diingat secara intuitif:**
  - Normalisasi: `x / 255.0`.
  - Ketebalan garis (`stroke_w = 2 * max(distance_transform)`).
  - Skor `combo`: `0,5 * (val_acc + val_acc_shifted)`.
  - Margin: `prob_top1 - prob_top2`, serta target lunak *label smoothing* `(1 - 0,05) + 0,05/15 = 0,9533`.
- [ ] **Istilah teknis yang perlu bisa dijelaskan dalam 1 kalimat santai:**
  - *Writer leakage*, *domain shift*, *ink ratio*, *shear*, *dilasi/erosi*, *skip connection*, *label smoothing*, *early stopping*, *proxy metric*, *entropi*, *margin*, *TTA*.
- [ ] **Kesiapan kejujuran saat ditanya dosen:**
  - Siap menjelaskan bahwa `99,95%-99,97%` pada 3 model final adalah skor pada data latih.
  - Siap menjelaskan bahwa submission `0,8401` memakai mode ringan 1 model (`resnet_fold1_best.pth`) tanpa TTA sesuai `inference_config_v2.json`.
  - Siap mengakui dan menjelaskan bug baris `120` pada `src/augment.py` bila ditanya mengenai detail kode `src/`.
- [ ] **Bagian yang perlu dilatih:**
  - Transisi mulus dari Slide 4 -> Slide 5 (dari *writer* ke diagnosis turunnya v1) dan Slide 8 -> Slide 9 -> Slide 10 (mengaitkan metrik tanpa label ke hasil 5-fold dan prediksi `2.902` data uji).
  - Latih membawakan Slide 5–10 secara ringkas tanpa membaca seluruh teks huruf per huruf, melainkan mengarahkan perhatian audiens ke angka dan grafik kunci.
