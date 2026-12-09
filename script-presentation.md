# Script Presentasi — Final Project Analisis Data Multivariat

**Judul:** Handwritten Mandarin Number Classification Using Deep Learning  
**Anggota:** Mahendra Agung Darmawan (NRP: 5025241032) & Farras Nizar (NRP: 5025241143)  
**Total Slide:** 14 Slide

---

## Slide 1 — Cover
Selamat pagi/siang Bapak/Ibu dosen dan teman-teman semua. Hari ini kami akan mempresentasikan hasil proyek mata kuliah Analisis Data Multivariat dengan topik klasifikasi tulisan tangan 15 kelas angka Mandarin menggunakan Deep Learning. Di sini kami akan menjelaskan alur pengerjaan proyek dari awal eksplorasi data hingga hasil pengujian akhir di kompetisi Codabench.

---

## Slide 2 — Problem & Project Overview
Permasalahan utama dalam mengenali tulisan tangan angka Mandarin adalah kemiripan bentuk antarhuruf, misalnya angka satu, dua, dan tiga, atau perbedaan tipis pada karakter seribu dan sepuluh ribu, ditambah gaya tulisan setiap orang yang berbeda-beda. Dari sudut pandang Analisis Data Multivariat, satu gambar grayscale berukuran 64 kali 64 piksel terdiri atas 4.096 angka intensitas cahaya yang saling berkaitan membentuk garis dan lengkungan. Karena itu, tujuan proyek ini adalah melatih model agar dapat mengelompokkan gambar tulisan tangan ke 15 kelas angka dari nol hingga seratus juta secara tepat pada data dari penulis baru.

---

## Slide 3 — Dataset Understanding & EDA
Sebelum membuat model, kami memeriksa isi dataset terlebih dahulu. Data latih berjumlah 10.500 gambar berukuran 64 kali 64 piksel tanpa ada data kosong, duplikat, maupun rusak. Jumlah gambarnya seimbang di seluruh 15 kelas, yaitu masing-masing 700 gambar, sehingga tidak perlu penambahan paksa pada kelas tertentu. Rata-rata kecerahan pikselnya 39,14 yang menandakan latar belakang berwarna gelap dengan goresan tulisan terang, serta berasal dari 70 penulis unik yang masing-masing menulis 150 gambar.

---

## Slide 4 — Writer Variation & Domain Shift
Dari pemeriksaan contoh gambar di sebelah kiri, satu karakter angka nol yang sama ternyata ditulis sangat beragam oleh 15 orang berbeda, ada yang tipis, tebal, maupun miring. Efek perbedaan ini terlihat saat model awal versi satu diuji: pada penulis baru di data lokal akurasinya mencapai 99,62%, tetapi ketika masuk ke 2.466 gambar validasi resmi, akurasinya turun ke 92,00% dengan tebakan ragu melonjak sekitar tiga belas kali lipat menjadi 10,10%. Penurunan ini menunjukkan adanya *domain shift*, yaitu perbedaan sifat tulisan antara data latih dan data yang diuji.

---

## Slide 5 — Experimental Workflow
Slide ini merangkum delapan tahap pengerjaan proyek kami dari awal sampai akhir. Pertama kami menyiapkan 10.500 gambar dari 70 orang, lalu mengecek kelengkapan dan perbedaan gaya tulisannya. Setelah itu kami merapikan skala warna serta memisahkan penulis latih dan uji, membuat variasi gambar tanpa membalik huruf, melatih model dengan arsitektur ResNet, mengujinya secara adil di lima kelompok penulis baru, menebak 2.902 gambar test, hingga mengirim hasilnya ke Codabench.

---

## Slide 6 — Data Preparation & Validation Strategy
Pada tahap persiapan data, kami melakukan dua hal utama. Pertama adalah menyamakan skala warna tiap piksel dari rentang 0–255 menjadi 0–1 dengan membagi 255 agar hitungan model lebih stabil. Kedua, kami tidak membagi data secara acak karena dapat membocorkan ciri penulis ke data uji (*writer leakage*). Sebagai gantinya, kami memakai pembagian berbasis penulis (*GroupShuffleSplit* dan *5-Fold GroupKFold*): 56 penulis dipakai melatih model dan 14 penulis baru dipakai menguji secara bergantian dalam lima putaran.

---

## Slide 7 — Data Augmentation Strategy
Agar model terbiasa melihat berbagai gaya tulisan, kami menambah variasi gambar khusus pada data latih sementara data validasi dan uji dibiarkan asli. Variasinya meliputi pemutaran dan pergeseran posisi, penebalan atau penipisan garis putih, pengaburan ringan, penutupan kotak kecil 4 sampai 12 piksel secara acak, serta pengaturan terang-gelap dan bintik halus. Satu aturan penting yang kami jaga adalah tidak membalik gambar kiri-kanan maupun atas-bawah, karena karakter Mandarin tidak simetris dan akan rusak artinya jika dibalik.

---

## Slide 8 — Model Architecture
Pilihan arsitektur kami berkembang dari `BaselineCNN` dan `ImprovedCNN` menuju model akhir `ResNetCNN`. Secara sederhana, di dalam CNN ada bagian *convolution* yang memindai gambar untuk mencari garis dan sudut, lalu *pooling* untuk meringkas ukuran hitungan. Keunggulan `ResNetCNN` ada pada *skip connection*, yaitu jalur pintas yang meneruskan informasi masukan ke lapisan berikutnya agar sinyal belajar tidak melemah pada jaringan yang cukup dalam, sebelum akhirnya 256 angka fitur dipetakan ke 15 skor peluang kelas angka.

---

## Slide 9 — Training Configuration & Local Evaluation Strategy
Selama proses belajar, model dilatih maksimal 20 putaran (*epoch*) dengan berhenti otomatis bila 8 putaran tidak membaik, memproses 128 gambar tiap kali pembaruan bobot menggunakan *optimizer AdamW*, serta memakai *label smoothing* 0,05 agar tebakan tidak terlalu kaku. Model terbaik tiap fold dipilih dari rata-rata akurasi data validasi asli dan data yang ditebalkan 1 piksel serta dibuat agak kabur. Karena 2.902 gambar test kompetisi tidak punya kunci jawaban, kami memantau seberapa ragu tebakan model secara lokal sebelum mengirim file.

---

## Slide 10 — Model Evaluation & Experiment Results
Untuk menguji kestabilan model, evaluasi dijalankan lima kali pada lima kelompok penulis berbeda. Hasilnya konsisten di kelima fold dengan rata-rata akurasi 99,58% pada data normal dan 99,48% pada data yang ditebalkan—hanya terpaut 0,10%. Kami juga sempat melatih tiga model memakai seluruh data latih yang mencatat angka 99,95% hingga 99,97%, namun angka tersebut diukur kembali pada data latihnya sendiri sehingga acuan kemampuan pada data baru tetap mengacu ke rata-rata 5-fold sebesar 99,58%.

---

## Slide 11 — Final Prediction & Submission
Pada tahap *inference* untuk menebak 2.902 gambar test, pengiriman hasil terakhir memakai satu model terbaik dari Fold 1 epoch ke-12 tanpa fitur TTA, sehingga tiap gambar ditebak satu kali saja. Angka yang paling sering ditebak adalah kelas 6, kelas 2, dan kelas 1, sementara kelas 14 paling sedikit. Namun rata-rata tingkat keyakinan model turun ke 0,8238 dan 38,80% gambar ditebak dengan keyakinan di bawah 0,9, lalu seluruh 2.902 baris hasil dan arsip ZIP lolos pengecekan sebelum diunggah.

---

## Slide 12 — Codabench Results & Discussion
Dari hasil penilaian resmi di Codabench pada 2.902 gambar test, submission kami meraih skor 0.8401 atau akurasi 84,01% dan menempati peringkat ke-15. Perbedaan dengan skor lokal 99,58% memberi indikasi adanya perubahan karakter data uji (*domain shift*), terlihat dari banyaknya tebakan berkeyakinan di bawah 0,9. Selain itu, pengiriman terakhir baru memakai satu model tunggal tanpa TTA, dan penyebab pasti selisih 15,57% belum bisa dipastikan sepenuhnya karena kunci jawaban data test tidak dipublikasikan.

---

## Slide 13 — Conclusion, Limitations & Future Work
Sebagai kesimpulan, pemisahan data per penulis membuat evaluasi tetap adil, arsitektur `ResNetCNN` mencapai akurasi lokal 5-fold sebesar 99,58%, dan hasil resmi Codabench meraih 84,01% di peringkat ke-15. Keterbatasannya adalah masih adanya selisih skor ke data uji baru, tidak tersedianya kunci jawaban data uji, serta pengiriman terakhir yang baru memakai satu model tunggal. Ke depannya, performa berpeluang ditingkatkan dengan menggabungkan prediksi banyak model (*ensemble*), mengaktifkan TTA, menambah latihan tulisan sambung, serta mencoba model yang sudah terlatih pada aksara Mandarin.

---

## Slide 14 — Penutup
Sekian presentasi dari kelompok kami. Terima kasih atas perhatian Bapak/Ibu dosen dan teman-teman sekalian. Jika ada pertanyaan atau masukan, kami persilakan.
