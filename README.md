<h1 align="center">FuzzyThink: Sistem Inferensi Fuzzy Mamdani untuk Mengatur Mode <i>Thinking</i> dan Anggaran Token Penalaran Qwen3</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/Model-Qwen3--4B-615CED" alt="Model Qwen3-4B">
  <img src="https://img.shields.io/badge/Serving-vLLM-30A2FF" alt="Serving vLLM">
  <img src="https://img.shields.io/badge/Webchat-FastAPI-009688" alt="Webchat FastAPI">
  <img src="https://img.shields.io/badge/Benchmark-ARC--Easy%20%7C%20GSM8K%20%7C%20MATH--500%20%7C%20AIME%202024-F28C28" alt="Benchmark ARC-Easy, GSM8K, MATH-500, AIME 2024">
</p>

<br>

Proyek ini membangun **FuzzyThink**, sistem inferensi fuzzy (FIS) Mamdani yang memutuskan, untuk setiap pertanyaan, apakah Qwen3-4B perlu "berpikir" (mode *thinking*) dan berapa token penalaran yang boleh dipakai. Keputusan diambil dari tiga masukan yang murah dihitung: kompleksitas leksikal pertanyaan (C), ketidakpastian *draft* jawaban singkat model (U), dan risiko domain (R). Pertanyaan utamanya adalah apakah anggaran adaptif ini bisa menghemat token dibanding selalu berpikir penuh tanpa menurunkan akurasi secara signifikan, serta apakah logika fuzzy lebih baik daripada aturan tegas, pengklasifikasi terlatih, dan varian arsitektur alternatif. Pertanyaan ini dijawab melalui enam eksperimen berurutan (**E001–E006**: pengembangan FIS `E001–E004`, perbandingan *baseline* lanjutan `B4–B6` pada `E005`, serta studi ablasi penuh `(i)–(v)` dan penalaan GA pada `E006`) yang memakai model, *split*, dan protokol evaluasi yang sama.

Final Project mata kuliah Kecerdasan Komputasional, semester 3 tahun ajaran 2025/2026, Departemen Teknik Informatika, Institut Teknologi Sepuluh Nopember.

Notebook utama tersedia pada [`notebook/04_e004_3tier_risk_fis.ipynb`](notebook/04_e004_3tier_risk_fis.ipynb) (konfigurasi Mamdani terbaik), [`notebook/05_e005_baselines_b4_b5_b6.ipynb`](notebook/05_e005_baselines_b4_b5_b6.ipynb) (*baseline* B4–B6), dan [`notebook/06_e006_ablations.ipynb`](notebook/06_e006_ablations.ipynb) (studi ablasi i–v & GA). Log semua eksperimen ada di [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## Daftar Isi

- [Daftar Isi](#daftar-isi)
- [Ringkasan Hasil](#ringkasan-hasil)
- [Tujuan Penelitian](#tujuan-penelitian)
- [Benchmark dan Tugas](#benchmark-dan-tugas)
- [Metodologi](#metodologi)
  - [Satu protokol untuk semua eksperimen](#satu-protokol-untuk-semua-eksperimen)
  - [Metode yang dibandingkan](#metode-yang-dibandingkan)
  - [Pipeline FuzzyThink (E004)](#pipeline-fuzzythink-e004)
  - [Eksperimen](#eksperimen)
  - [Evaluasi dan statistik](#evaluasi-dan-statistik)
- [Hasil Eksperimen](#hasil-eksperimen)
  - [Perbandingan per benchmark (E004)](#perbandingan-per-benchmark-e004)
  - [Temuan](#temuan)
- [Webchat Lokal](#webchat-lokal)
- [Struktur Repositori](#struktur-repositori)
- [Artefak yang Dihasilkan](#artefak-yang-dihasilkan)
- [Reproduksibilitas](#reproduksibilitas)
  - [Lingkungan](#lingkungan)
  - [Menjalankan secara lokal](#menjalankan-secara-lokal)
  - [Menjalankan evaluasi](#menjalankan-evaluasi)
  - [API Python](#api-python)
- [Keterbatasan dan Rencana Penelitian Lanjutan](#keterbatasan-dan-rencana-penelitian-lanjutan)
  - [Keterbatasan](#keterbatasan)
  - [Rencana lanjutan](#rencana-lanjutan)
- [Kesimpulan](#kesimpulan)
- [Tim Penyusun](#tim-penyusun)
- [Sumber Dataset dan Model](#sumber-dataset-dan-model)

---

## Ringkasan Hasil

- **Konfigurasi terbaik:** E004, FIS Mamdani 27 aturan dengan risiko domain tiga tingkat. Pada gabungan ARC-Easy, GSM8K, dan MATH-500 (n = 1.855 soal uji), akurasinya **93,05%** dengan rerata **1.145 token** per soal, sedangkan selalu berpikir penuh (B2) mencapai 93,69% dengan 1.565,9 token.
- **Hemat 26,9% token dibanding B2** tanpa penurunan akurasi yang signifikan (McNemar p = 0,18). Hasil tidak signifikan ini **bukan** bukti kesetaraan: selisihnya −0,64 poin persentase.
- **Lebih baik dari anggaran tetap.** E004 menyamai akurasi B3_4096 (93,05%) dengan 260 token lebih sedikit, dan mengungguli B3_2048 sebesar +1,24 poin persentase (p = 0,015) dengan token yang hampir sama.
- **Penghematan terbesar ada pada soal mudah.** ARC-Easy hemat 74,6% token dan GSM8K hemat 38,0%. MATH-500 hanya hemat 9,4%, dan pada AIME 2024 tidak ada penghematan sama sekali.
- **Menghemat token belum tentu aman.** E002 menghemat paling banyak (35,5%) tetapi akurasinya turun signifikan dibanding B2 (p = 0,0005). Konfigurasi yang dipilih adalah yang hemat **dan** tidak turun signifikan.
- **Mengungguli aturan tegas (B4), pengklasifikasi terlatih (B5), dan mode tanpa *budget forcing* (B6).** Pada E005, E004 secara ketat mendominasi B4 (92,24% @ 1.187,3 token), mengungguli regresi logistik + linear B5 secara signifikan (91,37% @ 833,1 token, McNemar p = 0,0010, AIME anjlok ke 26,67%), serta melampaui B6 tanpa kalimat penutup *budget forcing* (92,61% @ 1.546,2 token, AIME 43,33%).
- **Risiko domain dan eskalasi adalah dua pilar paling krusial (E006).** Menghapus risiko domain R menjatuhkan akurasi ke 89,22% (−3,83 pp, p < 10⁻⁶, AIME 6,67%) dan mematikan eskalasi menjatuhkan akurasi ke 89,81% (−3,24 pp, p < 10⁻⁶). Sementara itu, FIS Takagi-Sugeno orde nol mencapai **93,64% @ 1.139,9 token** (−27,20% vs B2, McNemar p = 1,00 vs B2), dan penalaan GA menghemat 40,61% token namun menunjukkan *overfitting* ringan terhadap himpunan kalibrasi (92,13%, p = 0,0006 vs B2).

Rincian angka ada di bagian [Hasil Eksperimen](#hasil-eksperimen).

---

## Tujuan Penelitian

1. Mengukur seberapa besar token penalaran bisa dihemat jika mode *thinking* dan anggarannya dipilih per pertanyaan, dibanding selalu berpikir penuh (B2).
2. Membandingkan anggaran adaptif dengan anggaran tetap (B3) pada beberapa nilai anggaran.
3. Menguji apakah sinyal murah (fitur leksikal, entropi 32 token pertama, dan aturan domain) cukup untuk mengambil keputusan tersebut.
4. Menjaga keputusan tetap dapat dijelaskan: setiap jawaban menyertakan nilai C, U, R, aturan fuzzy yang aktif, dan anggaran yang dipilih.

Semua penyetelan (aturan, fungsi keanggotaan, ambang) hanya memakai data kalibrasi. Hasil negatif, seperti penurunan akurasi E002, tetap dilaporkan.

---

## Benchmark dan Tugas

| Butir | Nilai |
|---|---|
| Model | `Qwen/Qwen3-4B` (BF16), di-*serve* dengan vLLM dan *prefix caching* |
| Benchmark | ARC-Easy (pilihan ganda sains), GSM8K (soal cerita aritmetika), MATH-500 (matematika simbolik), AIME 2024 (matematika kompetisi) |
| *Split* | Acak dengan `seed=42`: 20% kalibrasi / 80% uji per benchmark. AIME 2024 seluruhnya data uji dan dilaporkan terpisah. |
| Jumlah soal | ARC-Easy 500 (sampel dari 2.376 soal uji): 100 kalibrasi / 400 uji. GSM8K 1.319: 264 / 1.055. MATH-500 500: 100 / 400. AIME 2024: 30 uji. Total 464 kalibrasi dan 1.885 uji. |
| Slice laporan | `overall_main` = ARC-Easy + GSM8K + MATH-500 (n = 1.855). `overall_all` = ditambah AIME 2024 (n = 1.885). |
| Format jawaban | Model diminta menulis jawaban akhir di dalam `\boxed{...}`. Penilaian membandingkan isi `\boxed{}` terakhir dengan kunci, dengan normalisasi angka dan LaTeX (lihat [`src/fuzzythink/benchmarks.py`](src/fuzzythink/benchmarks.py)). |
| Metrik | Akurasi, rerata total token per soal (*draft* + *thinking* + jawaban), penghematan token terhadap B2, latensi p50/p95, persentase soal yang masuk mode *thinking*, persentase eskalasi |

Dataset diunduh dari Hugging Face: `allenai/ai2_arc`, `openai/gsm8k`, `HuggingFaceH4/MATH-500`, dan `HuggingFaceH4/aime_2024` (cadangan: `Maxwell-Jia/AIME_2024`).

---

## Metodologi

### Satu protokol untuk semua eksperimen

- Model, *split*, *seed* (42), dan B_max = 8.192 token sama untuk semua eksperimen.
- Semua *baseline* dijalankan sekali pada E001. Eksperimen berikutnya memakai ulang prediksi *baseline* tersebut dan hanya menjalankan ulang FuzzyThink.
- Parameter normalisasi (persentil p05–p95), ambang, dan aturan hanya disetel pada 464 soal kalibrasi. Profil kalibrasi ada di `output/E002_cal_profile/` dan dibuat oleh [`scripts/profile_calibration.py`](scripts/profile_calibration.py).
- Setiap eksperimen hanya mengubah satu ide utama dari induknya.

### Metode yang dibandingkan

| Metode | Deskripsi |
|---|---|
| B1 | Selalu tanpa *thinking* (`/no_think`) |
| B2 | Selalu *thinking* dengan anggaran B_max = 8.192 token |
| B3_*B* | Selalu *thinking* dengan anggaran tetap *B* ∈ {512, 1.024, 2.048, 4.096} |
| B4 | Aturan tegas (*crisp*) pada fitur yang sama: *thinking* penuh (B_max) jika C > 0,5 atau U > 0,5 |
| B5 | Regresi logistik (mode) + regresi linear (anggaran) pada (C, U, R) dilatih ketat di 464 soal kalibrasi |
| B6 | Qwen3 memutuskan sendiri: mode *thinking* standar hingga B_max tanpa kalimat penutup *budget forcing* |
| FT | FuzzyThink: mode dan anggaran dipilih per pertanyaan oleh FIS |

Jika anggaran habis, *thinking* dihentikan paksa (*budget forcing*): kalimat penutup ditambahkan, lalu `</think>`, dan model diminta langsung menulis jawaban.

### Pipeline FuzzyThink (E004)

1. **Fitur leksikal** ([`src/fuzzythink/features.py`](src/fuzzythink/features.py), < 0,1 ms). Kompleksitas C = 0,40·f1 + 0,35·f2 + 0,25·f_latex, dengan f1 = log panjang pertanyaan, f2 = jumlah angka dan operator, f_latex = kepadatan simbol LaTeX. Setiap fitur dinormalisasi dengan persentil p05–p95 dari data kalibrasi.
2. **Risiko domain R** dari aturan berbasis kata kunci: matematika simbolik 1,0, kode 0,9, soal cerita matematika 0,70, logika/sains 0,55, fakta singkat 0,3, aritmetika sepele 0,2, percakapan 0,1.
3. **Tahap 1: *draft* System 1.** Model menulis 32 token pertama dalam mode `/no_think`, dengan 20 *logprob* teratas per token. Ketidakpastian U_draft = 0,5·entropi rata-rata + 0,5·entropi maksimum (keduanya dinormalisasi). FIS menghitung y* dari (C, U_draft, R).
   - Jika y* ≥ τ_direct (0,075 untuk R < 0,85, atau 0,65 untuk R ≥ 0,85), soal langsung dikerjakan dengan *thinking*.
4. **Tahap 2: lanjutan *draft*.** Jika tidak, *draft* dilanjutkan dari prefiksnya sendiri (tanpa mengulang 32 token tadi) sampai maksimal 480 token. Ketidakpastian jawaban U_ans dihitung dari entropi rata-rata, p95, maksimum, dan panjang jawaban. U_post = max(U_draft, U_ans) (*fuzzy-OR*), lalu FIS dievaluasi lagi.
   - Eskalasi ke *thinking* terjadi jika jawaban mencapai batas 480 token, tidak memuat `\boxed{}`, atau y* ≥ τ_esc (ambang sama dengan τ_direct).
   - Jika tidak ada eskalasi, jawaban System 1 langsung dipakai.
5. **Anggaran *thinking*.** Untuk R ≥ 0,85 (matematika simbolik dan kode), anggaran B = 8.192. Untuk R < 0,85, B = round(y*·8.192) dibatasi ke rentang 600–1.024, atau 1.024 jika eskalasi dipicu batas panjang atau `\boxed{}` yang hilang.

**FIS Mamdani** ([`src/fuzzythink/fis.py`](src/fuzzythink/fis.py), NumPy murni, < 1 ms, diverifikasi terhadap `scikit-fuzzy` di tes):

- Masukan C dan U masing-masing punya tiga himpunan (*Rendah, Sedang, Tinggi*). Masukan R punya tiga himpunan pada E004: *Rendah* = fakta/sains, *Sedang* = soal cerita matematika, *Tinggi* = matematika simbolik/kode.
- Keluaran y punya lima himpunan: *Nol, Pendek, Sedang, Panjang, Sangat Panjang*.
- Basis aturan E004 lengkap 3 × 3 × 3 = 27 aturan dan monoton: menaikkan C, U, atau R tidak pernah menurunkan keluaran.
- Defuzzifikasi memakai *centroid*, lalu keluaran diskalakan ulang ke [0, 1].

### Eksperimen

| ID | Induk | Notebook | Ide utama |
|---|---|---|---|
| E001 | – | `01_e001_b1_b2_b3_ft` | FIS 18 aturan dengan fungsi keanggotaan awal (tanpa penyetelan), *draft* 32 token, τ = 0,12, eskalasi jika entropi jawaban > θ = 0,1372. Juga menjalankan semua *baseline*. |
| E002 | E001 | `02_e002_tuned_fis` | Kompleksitas disetel ulang (f1, f2, f_latex), rubrik risiko diperhalus, aturan 18 hasil penyetelan, keluaran diskalakan ulang, batas System 1 480 token, eskalasi pasca-*draft* (τ_direct 0,55 / τ_esc 0,38) |
| E003 | E002 | `03_e003_fuzzy_or_budget` | Ketidakpastian *fuzzy-OR* max(U_draft, U_ans), ambang 0,40 / 0,18, anggaran tegas berdasarkan risiko (640–1.536 untuk R < 0,85, 4.096–8.192 untuk R ≥ 0,85) |
| **E004** | E003 | `04_e004_3tier_risk_fis` | **Risiko domain tiga tingkat dan basis aturan monoton 27 aturan.** Soal cerita matematika mendapat anggaran 600–1.024, matematika simbolik/kode 8.192. |
| **E005** | E004 | `05_e005_baselines_b4_b5_b6` | Perbandingan *baseline* lanjutan: aturan tegas `B4`, pengklasifikasi/regresor terlatih `B5` (kalibrasi saja), dan `B6` tanpa *budget forcing*. |
| **E006** | E004 | `06_e006_ablations` | Studi ablasi penuh `(i)–(v)`: hapus `C`/`U`/`R`, fungsi keanggotaan Gauss, Takagi-Sugeno orde nol, eskalasi mati, dan penalaan GA (kalibrasi saja). |

### Evaluasi dan statistik

- **Selang kepercayaan 95%** untuk akurasi dan token memakai *bootstrap* 1.000 kali atas soal.
- **Uji berpasangan:** McNemar *exact* (uji binomial pada soal yang hanya benar di salah satu metode), FT terhadap setiap *baseline* dan terhadap versi FT sebelumnya.
- **Hasil tidak signifikan dibaca hati-hati.** p > 0,05 berarti tidak ada bukti penurunan, bukan bukti bahwa kedua metode setara.
- ***Pareto AUC***: luas di bawah kurva akurasi–token, dengan dan tanpa titik FT, untuk melihat apakah FT memperluas *frontier*.
- **Latensi** diukur pada server vLLM dengan 64 permintaan paralel, sehingga hanya berguna untuk perbandingan antarmetode dalam run yang sama.

---

## Hasil Eksperimen

Slice `overall_main` (ARC-Easy + GSM8K + MATH-500, n = 1.855) dan AIME 2024 (n = 30). Acuan dari E001: B1 88,30% @ 250,9 token, B2 93,69% @ 1.565,9 token, B2 pada AIME 56,67%. Semua penyetelan memakai data kalibrasi saja, dan data uji dievaluasi satu kali per eksperimen.

| ID | Akurasi FT | Token FT | Hemat vs B2 | % *thinking* (% eskalasi) | AIME 2024 FT | McNemar p vs B2 | McNemar p vs B3_2048 |
|---|---|---|---|---|---|---|---|
| E001 | 93,05% | 1.300,9 | 16,92% | 82,64% (1,46%) | 33,33% | 0,119 | 0,003 |
| E002 | 91,91% | 1.010,7 | **35,45%** | 27,49% (11,32%) | 56,67% | **0,0005** (turun) | 0,897 |
| E003 | 92,72% | 1.144,0 | 26,94% | 48,63% (23,72%) | 53,33% | **0,045** (turun) | 0,073 |
| **E004** | **93,05%** | **1.145,0** | 26,88% | 56,28% (14,18%) | **60,00%** | 0,182 | 0,015 |

Pada slice `overall_all` (n = 1.885), E004 mencapai 92,52% @ 1.255,2 token, dibanding B2 93,10% @ 1.666,8 token (hemat 24,69%, p = 0,24).

### Perbandingan per benchmark (E004)

Akurasi / rerata token per soal.

| Benchmark | n | B1 | B3_2048 | B3_4096 | B2 | **FT (E004)** | Hemat vs B2 | % *thinking* (% eskalasi) | p vs B2 |
|---|---:|---|---|---|---|---|---:|---:|---:|
| ARC-Easy | 400 | 95,50% / 48,3 | 97,00% / 606,6 | 97,00% / 635,4 | 97,00% / 611,7 | **96,75% / 155,7** | 74,55% | 17,3% (4,5%) | 1,00 |
| GSM8K | 1.055 | 90,71% / 203,0 | 94,03% / 1.011,5 | 94,31% / 1.122,4 | 94,22% / 1.156,9 | **93,84% / 717,8** | 37,96% | 62,0% (11,2%) | 0,62 |
| MATH-500 | 400 | 74,75% / 579,8 | 80,75% / 2.174,1 | 85,75% / 2.920,3 | 89,00% / 3.598,8 | **87,25% / 3.261,0** | 9,39% | 80,3% (31,8%) | 0,21 |
| `overall_main` | 1.855 | 88,30% / 250,9 | 91,81% / 1.174,9 | 93,05% / 1.405,0 | 93,69% / 1.565,9 | **93,05% / 1.145,0** | 26,88% | 56,3% (14,2%) | 0,18 |
| AIME 2024 | 30 | 16,67% / 1.434,1 | 26,67% / 3.236,0 | 43,33% / 5.101,8 | 56,67% / 7.904,8 | **60,00% / 8.069,4** | −2,08% | 100% (10,0%) | 1,00 |

Hasil B3_512 dan B3_1024, latensi, dan CI *bootstrap* lengkap ada di `output/E004_3tier_risk_fis/summary.csv`.

### Perbandingan Baseline Lanjutan (E005: B4, B5, B6)

Evaluasi pada 1.855 soal uji utama (`overall_main`) dan 30 soal AIME 2024 (`Qwen/Qwen3-4B`, `seed=42`). Seluruh parameter B5 dilatih ketat pada 464 soal kalibrasi.

| Metode | ARC-Easy | GSM8K | MATH-500 | `overall_main` Acc / Tok | Hemat vs B2 | % *thinking* | p vs B2 | p vs E004 | AIME 2024 |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| **B4** (Aturan tegas `C>0,5 \| U>0,5`) | 96,50% / 292,7 | 92,61% / 765,6 | 87,00% / 3.194,1 | 92,24% / 1.187,3 | 24,18% | 50,8% | <0,0001 | 0,133 | 56,67% |
| **B5** (LogReg + LinReg pada C,U,R) | 96,25% / 68,2 | 93,08% / 615,8 | 82,00% / 2.171,4 | 91,37% / 833,1 | 46,79% | 47,6% | <0,0001 | **0,0010** | 26,67% |
| **B6** (Tanpa *budget forcing*) | 97,00% / 611,7 | 94,12% / 1.155,9 | 84,25% / 3.510,1 | 92,61% / 1.546,2 | 1,26% | 100,0% | <0,0001 | 0,428 | 43,33% |
| **FT (E004 Mamdani 27 aturan)** | **96,75% / 155,7** | **93,84% / 717,8** | **87,25% / 3.261,0** | **93,05% / 1.145,0** | **26,88%** | 56,3% | **0,182** | — | **60,00%** |

- **B4 vs E004 (manfaat kekaburan):** E004 mendominasi aturan tegas B4 di kedua sumbu (+0,81 pp lebih akurat sekaligus 42 token lebih hemat).
- **B5 vs E004 (aturan manusia vs model terlatih):** Regresi linear anggaran B5 gagal menggeneralisasi ke soal kompetisi (`math500` turun ke 82,00%, AIME anjlok ke 26,67%), sehingga E004 unggul signifikan (+1,68 pp, McNemar p = 0,0010) sekaligus tetap terbaca per aturan.
- **B6 vs B2 & E004 (manfaat *budget forcing*):** Pada 54 soal tempat Qwen3 mencapai 8.192 token tanpa menutup `</think>`, kalimat penutup *budget forcing* menyelamatkan 24/54 jawaban benar (19/35 di MATH-500, 4/16 di AIME). Tanpa itu, akurasi B6 turun di bawah E004 (92,61% vs 93,05%) sambil menghabiskan 401 token lebih banyak.

### Studi Ablasi dan Penalaan GA (E006)

Setiap ablasi mengubah tepat satu komponen dari konfigurasi `E004` pada 1.855 soal uji utama + 30 AIME 2024:

| Varian Ablasi | `overall_main` Acc | Rerata Token | Hemat vs B2 | % *thinking* (% esk.) | p vs B2 | p vs E004 | AIME 2024 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **E004 (Mamdani 27 aturan, penuh)** | **93,05%** | **1.145,0** | **26,88%** | 56,3% (14,2%) | 0,182 | — | **60,00%** |
| (i) `Abl_no_C` (hapus kompleksitas C) | 93,53% | 1.204,9 | 23,05% | 69,7% (9,4%) | 0,755 | 0,289 | 53,33% |
| (i) `Abl_no_U` (hapus U, tanpa *draft*) | 93,32% | 1.126,7 | 28,05% | 65,0% (0,0%) | 0,401 | 0,597 | 53,33% |
| (i) `Abl_no_R` (hapus risiko domain R) | **89,22%** | 512,3 | 67,29% | 28,1% (5,9%) | **<0,0001** | **<0,0001** | **6,67%** |
| (ii) `Abl_gauss` (keanggotaan Gauss) | 93,48% | 1.280,8 | 18,21% | 71,7% (7,4%) | 0,585 | 0,358 | 50,00% |
| (iii) `Abl_sugeno0` (Sugeno orde nol) | **93,64%** | **1.139,9** | **27,20%** | 52,9% (13,8%) | **1,000** | 0,185 | 53,33% |
| (iv) `Abl_no_esc` (eskalasi mati) | **89,81%** | 861,3 | 45,00% | 42,1% (0,0%) | **<0,0001** | **<0,0001** | 40,00% |
| (v) `Abl_ga` (penalaan GA di kalibrasi) | 92,13% | 930,0 | **40,61%** | 32,3% (8,2%) | **0,0006** | 0,078 | 56,67% |

- **Risiko domain R dan eskalasi adalah komponen tak tergantikan:** Menghapus `R` menjatuhkan akurasi `overall_main` sebesar −3,83 pp (`p < 10⁻⁶`) dan AIME ke 6,67%; mematikan eskalasi menjatuhkan `overall_main` sebesar −3,24 pp (`p < 10⁻⁶`, MATH-500 turun −13,0 pp).
- **Sugeno orde nol sangat kuat secara numerik:** `Abl_sugeno0` mencapai **93,64%** (hanya 0,05 pp di bawah B2, McNemar `p = 1,000`) dengan penghematan 27,20% token dan tanpa grid defuzzifikasi *centroid*, sementara Mamdani `E004` lebih mudah dijelaskan secara linguistik dan unggul pada AIME 2024 (60,00% vs 53,33%).
- **Fungsi Gauss memperboros token:** Ekor Gauss yang lebar mengaktifkan lebih banyak aturan *thinking* (71,7% vs 56,3%), sehingga menambah +136 token rata-rata dibanding trapesium/segitiga.
- **Penalaan GA mengonfirmasi risiko *overfitting*:** GA menaikkan akurasi kalibrasi ke 95,04% @ 766 token, dan pada data uji menghemat 40,61% token namun menurunkan akurasi secara signifikan dibanding B2 (92,13%, `p = 0,0006`).

### Temuan

- **Anggaran adaptif mengalahkan anggaran tetap.** Pada `overall_main`, E004 menyamai akurasi B3_4096 (93,05%) dengan 1.145 vs 1.405 token, dan mengungguli B3_2048 (+1,24 poin persentase, p = 0,015) dengan token yang hampir sama (1.145 vs 1.175).
- **Tidak ada penurunan signifikan terhadap B2 pada semua benchmark**, tetapi akurasinya tetap sedikit di bawah B2 (−0,64 poin persentase pada `overall_main`). Pada `overall_main`, ada 40 soal yang hanya benar di B2 dan 28 soal yang hanya benar di FT.
- **Penghematan mengikuti tingkat kesulitan.** Pada ARC-Easy hanya 17% soal masuk mode *thinking*, sehingga token turun 74,6% dan latensi p50 sekitar 11 kali lebih cepat (0,88 s vs 9,80 s). Pada MATH-500, 80% soal tetap butuh *thinking* dan penghematannya hanya 9,4%. Pada AIME semua soal masuk *thinking* dengan anggaran penuh.
- **Risiko domain adalah sinyal paling berguna.** Memisahkan soal cerita matematika (GSM8K) dari matematika simbolik pada E004 memberi GSM8K anggaran kecil (600–1.024) tanpa kehilangan akurasi yang signifikan, dan tetap memberi soal simbolik anggaran penuh.
- **Hemat agresif merusak akurasi.** E002 mengirim sebagian besar soal ke System 1 (hanya 27% *thinking*) dan akurasinya turun signifikan (91,91%, p = 0,0005). E003 juga turun signifikan (p = 0,045).
- **AIME 2024 tidak bisa disimpulkan.** E004 mencapai 60,00% vs 56,67% untuk B2, tetapi dengan n = 30 selisihnya satu soal dan CI 95%-nya 43–77%. Kenaikan dari E001 (33,33% → 60,00%, p = 0,022) kemungkinan besar karena E001 memberi soal kompetisi anggaran di bawah B_max (rerata 6.581 token, 70% dihentikan paksa), sedangkan E004 memberi 8.192 untuk risiko tinggi.
- **Perluasan *frontier* Pareto kecil.** *Pareto AUC* `overall_main` hanya naik dari 0,8399 menjadi 0,8401 setelah titik FT ditambahkan. FT berada di dekat *frontier* anggaran tetap, bukan jauh di atasnya.

---

## Webchat Lokal

[`webchat/app.py`](webchat/app.py) (FastAPI) dan [`webchat/static/index.html`](webchat/static/index.html) menyediakan antarmuka obrolan yang menampilkan cara FIS mengambil keputusan untuk setiap pertanyaan:

- nilai C, U, R, y*, mode yang dipilih, anggaran, dan aturan fuzzy yang aktif;
- perbandingan berdampingan B1 vs FT vs B2 untuk pertanyaan yang sama;
- *mode mock* berbasis CPU untuk mencoba antarmuka tanpa GPU dan tanpa server model.

Saat dijalankan, webchat otomatis memuat `calibration.json` terbaru di `output/` (saat ini E004). File lain bisa dipilih dengan `--calibration` atau variabel lingkungan `FUZZYTHINK_CALIBRATION`.

| Endpoint | Kegunaan |
|---|---|
| `GET /api/health` | Status server model dan mode *mock* |
| `GET`, `POST /api/config` | Membaca dan mengubah `base_url`, model, τ, θ, B_max, dan eskalasi |
| `POST /api/fis/preview` | Mengevaluasi FIS untuk nilai (C, U, R) tertentu tanpa memanggil model |
| `POST /api/chat` | Menjawab pertanyaan dengan metode `FT`, `B1`, `B2`, atau anggaran tetap, atau membandingkan beberapa metode |

---

## Struktur Repositori

```
.
├── notebook/                     notebook Jupyter yang sudah dieksekusi, lengkap dengan output dan gambar
│   ├── 01_e001_b1_b2_b3_ft.ipynb     E001: FIS awal dan semua baseline
│   ├── 02_e002_tuned_fis.ipynb       E002: FIS dua tahap hasil kalibrasi
│   ├── 03_e003_fuzzy_or_budget.ipynb E003: fuzzy-OR dan anggaran berbasis risiko
│   ├── 04_e004_3tier_risk_fis.ipynb  E004: risiko tiga tingkat, 27 aturan (terbaik)
│   ├── 05_e005_baselines_b4_b5_b6.ipynb E005: baseline lanjutan B4 (crisp), B5 (LogReg+LinReg), B6
│   └── 06_e006_ablations.ipynb       E006: studi ablasi (i–v) & penalaan GA
├── src/fuzzythink/
│   ├── fis.py                    FIS Mamdani & Sugeno-0 NumPy: trap/tri/gauss, basis aturan v1/v2/v4
│   ├── features.py               fitur leksikal, risiko domain, entropi token, parameter kalibrasi
│   ├── baselines_ablations.py    implementasi B4–B6 dan penalaan GA berbasis kalibrasi
│   ├── client.py                 FuzzyThinkEngine: prompt Qwen3, draft System 1, eskalasi, budget forcing, baseline
│   ├── benchmarks.py             pemuat benchmark, split kalibrasi/uji, penilai jawaban, McNemar, bootstrap, Pareto AUC
│   └── eval_runner.py            runner evaluasi async (EvalConfig, run_evaluation)
├── webchat/
│   ├── app.py                    server FastAPI dan mode mock
│   └── static/index.html         antarmuka webchat
├── scripts/
│   ├── serve_5060ti.sh           peluncur vLLM + webchat untuk RTX 5060 Ti 16 GB
│   └── profile_calibration.py    profil entropi B1 dan akurasi B2 pada 464 soal kalibrasi saja
├── tests/                        tes FIS (dibandingkan dengan scikit-fuzzy), fitur, benchmark, webchat, evaluasi
├── output/<exp_id>/              semua hasil run (konfigurasi, kalibrasi, prediksi, metrik, log)
├── docs/EXPERIMENTS.md           log eksperimen, satu baris per run
└── pyproject.toml                dependensi Python
```

Semua notebook disimpan **lengkap dengan output**, sehingga bisa dibaca langsung di GitHub tanpa menjalankan apa pun. Notebook hanya membaca hasil di `output/`, tidak menjalankan model.

---

## Artefak yang Dihasilkan

Setiap eksperimen menulis ke `output/<exp_id>/`:

| Path | Isi |
|---|---|
| `config.json` | konfigurasi run (model, B_max, ambang, *rule set*, *budget mode*) |
| `calibration.json` | parameter kalibrasi: persentil normalisasi, bobot fitur, τ, θ, dan *rule set* |
| `predictions.jsonl` (E001) | prediksi semua metode, satu baris per soal per metode |
| `calibration_predictions.jsonl` (E001) | prediksi pada soal kalibrasi |
| `ft_predictions.jsonl` (E002–E004) | prediksi FuzzyThink saja. *Baseline* dipakai ulang dari E001. |
| `metrics.json` | metrik per slice dan metode, *Pareto AUC*, dan semua uji McNemar |
| `summary.csv` | tabel ringkas per slice dan metode, termasuk CI *bootstrap* dan latensi |
| `run.log` | log run |

`output/E002_cal_profile/cal_profile.jsonl` berisi profil entropi dan akurasi pada soal kalibrasi yang dipakai untuk menyetel E002–E004.

---

## Reproduksibilitas

### Lingkungan

Python ≥ 3.12. Dengan [uv](https://docs.astral.sh/uv/), buat lingkungan di `.env/` (path yang dipakai `scripts/serve_5060ti.sh`):

```bash
uv venv .env -p 3.12
uv pip install --python .env/bin/python -e ".[dev]"
.env/bin/python -m pytest -q tests        # 11 tes, tidak butuh GPU
```

- Dependensi inti (`numpy`, `scipy`, `httpx`, `fastapi`, `uvicorn`) cukup untuk webchat dan *engine*.
- Ekstra `dev` dibutuhkan untuk tes (`scikit-fuzzy`, `pytest`), notebook (`pandas`, `matplotlib`), dan pengunduhan benchmark (`datasets`).
- vLLM tidak tercantum di `pyproject.toml` dan perlu dipasang sendiri jika ingin menjalankan model.
- `sympy` dipakai secara opsional untuk mengecek kesetaraan ekspresi MATH-500, tetapi belum tercantum di `pyproject.toml`.

Run eksperimen kami memakai GPU RTX PRO 6000 (96 GB).

### Menjalankan secara lokal

```bash
# 1. Antarmuka saja, CPU, tanpa model
./scripts/serve_5060ti.sh --mock

# 2. vLLM (Qwen/Qwen3-4B BF16, konteks 12k) + webchat di http://127.0.0.1:7860
./scripts/serve_5060ti.sh --vllm

# 3. Webchat saja, terhubung ke server OpenAI-compatible yang sudah berjalan di :8000
./scripts/serve_5060ti.sh --webchat-only
```

- Mode `--vllm` disetel untuk GPU 16 GB. Bobot Qwen3-4B BF16 sekitar 8 GB, jadi tidak muat di GPU 8 GB.
- Untuk GPU 8 GB, jalankan vLLM secara manual dengan model terkuantisasi (misalnya `Qwen/Qwen3-4B-AWQ`), lalu pakai `--webchat-only` dengan `FUZZYTHINK_MODEL` yang sama. Pengaturan ini belum kami uji, dan ambang kalibrasi disetel pada model BF16.
- `--max-model-len` minimal sekitar 9.000 token agar anggaran *thinking* 8.192 tidak terpotong.
- *Engine* memakai endpoint `/v1/completions` dengan `logprobs=20`, sehingga server harus mendukung keduanya (vLLM memakai `--max-logprobs 20`).

### Menjalankan evaluasi

E001 (semua *baseline* dan FT) dapat dijalankan dengan runner bawaan, setelah server vLLM aktif di `:8000`:

```python
from fuzzythink.eval_runner import EvalConfig, run_evaluation

run_evaluation(EvalConfig(exp_id="E001_rerun", output_dir="output/E001_rerun", resume=True))
```

- Untuk *smoke test*, set `max_per_bench=10` agar hanya 10 soal per benchmark yang dipakai.
- Profil kalibrasi untuk penyetelan dibuat dengan `.env/bin/python scripts/profile_calibration.py`, yang hanya memuat soal kalibrasi.
- Notebook membaca `output/<exp_id>/` dan dapat dieksekusi ulang tanpa GPU:

```bash
.env/bin/jupyter nbconvert --to notebook --execute --inplace notebook/04_e004_3tier_risk_fis.ipynb
```

**Peringatan:** jangan menulis ulang ke folder `output/<exp_id>/` yang sudah ada. Run ulang mendapat ID eksperimen dan folder baru.

### API Python

```python
from fuzzythink import FuzzyThinkEngine

engine = FuzzyThinkEngine(base_url="http://127.0.0.1:8000/v1", model="Qwen/Qwen3-4B")
res = engine.answer("Find the remainder when 7^100 is divided by 13.")
print(res.mode, res.budget, res.y_star, res.answer)
```

Secara bawaan *engine* memakai parameter FIS awal (E001). Untuk memakai konfigurasi E004, muat `CalibrationParams.load("output/E004_3tier_risk_fis/calibration.json")` dari `fuzzythink.features` dan berikan sebagai argumen `calibration=`.

---

## Keterbatasan dan Rencana Penelitian Lanjutan

### Keterbatasan

- **Satu model, satu *seed*.** Semua hasil berasal dari Qwen3-4B dengan `seed=42`. Variasi antar-*seed* dan perilaku pada model lain belum diukur.
- **AIME 2024 terlalu kecil.** Dengan 30 soal, selisih satu soal setara 3,3 poin persentase, sehingga hasil AIME tidak dapat dipakai untuk menarik kesimpulan.
- **Aturan risiko domain buatan tangan.** Rubrik kata kunci disusun untuk keempat benchmark ini. Pertanyaan di luar domain tersebut (misalnya kode atau percakapan panjang) belum diuji.
- **Penyetelan berulang pada data kalibrasi yang sama.** E002–E004 disetel berturut-turut pada 464 soal kalibrasi yang sama. Data uji tidak disentuh, tetapi pemilihan konfigurasi terbaik di antara empat eksperimen tetap dilakukan dengan melihat hasil uji.
- **Skrip *driver* E002–E004 belum ada di repositori.** `config.json` E002–E004 memuat kunci (`rule_set`, `budget_mode`, `tau_direct`, dan lain-lain) yang tidak ada di `EvalConfig`. Parameter akhirnya tersimpan di `calibration.json`, tetapi run E002–E004 belum bisa diulang dengan satu perintah.
- **Latensi bergantung pada server.** Latensi diukur dengan 64 permintaan paralel di GPU 96 GB. Angka absolut di GPU lokal akan berbeda.

### Rencana lanjutan

- **Menambahkan skrip *driver* E002–E004** agar semua eksperimen bisa diulang dari repositori.
- **Beberapa *seed* dan model lain** (misalnya Qwen3-8B), untuk mengukur variasi dan apakah aturan yang sama berlaku.
- **Uji kesetaraan (*non-inferiority*)** dengan margin yang ditentukan di awal, sebagai pengganti pembacaan p > 0,05.
- **Risiko domain yang dipelajari**, misalnya dengan pengklasifikasi kecil, sebagai pengganti aturan kata kunci.
- **Benchmark kompetisi yang lebih besar** dari AIME 2024 untuk mengevaluasi jalur anggaran penuh.

---

## Kesimpulan

Pada Qwen3-4B, FIS Mamdani yang memakai sinyal murah (fitur leksikal, entropi 32 token pertama, dan risiko domain tiga tingkat) menghemat **26,9% token** dibanding selalu berpikir penuh (B2) tanpa penurunan akurasi yang signifikan (93,05% vs 93,69%, p = 0,18), sekaligus mengungguli anggaran tetap (B3), aturan tegas (B4: 92,24%), pengklasifikasi/regresor terlatih pada fitur yang sama (B5: 91,37%, p = 0,0010), dan mode *thinking* tanpa *budget forcing* (B6: 92,61%). Studi ablasi (E006) membuktikan bahwa risiko domain R dan eskalasi System 1 → System 2 adalah dua pilar penentu akurasi, sementara varian Takagi-Sugeno orde nol bahkan menyamai akurasi B2 (93,64%, p = 1,00) dengan penghematan 27,2% token. Penghematan agresif (E002, penalaan GA) mencapai 35–41% tetapi menurunkan akurasi secara signifikan, sehingga titik keseimbangan terbaik berada pada konfigurasi E004 (Mamdani) dan varian Sugeno-0-nya.

---

## Tim Penyusun

| Nama | NRP |
|---|---|
| | |
| | |
| | |

---

## Sumber Dataset dan Model

Data benchmark dan bobot model tidak disimpan di repositori ini dan diunduh dari Hugging Face saat dijalankan. Lisensi mengikuti masing-masing sumber. Jika memakai karya ini, kutip sumber-sumber berikut:

- **Qwen3**: Qwen Team, *Qwen3 Technical Report*, 2025. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
- **ARC**: Clark dkk., *Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge*, 2018. [arXiv:1803.05457](https://arxiv.org/abs/1803.05457)
- **GSM8K**: Cobbe dkk., *Training Verifiers to Solve Math Word Problems*, 2021. [arXiv:2110.14168](https://arxiv.org/abs/2110.14168)
- **MATH**: Hendrycks dkk., *Measuring Mathematical Problem Solving With the MATH Dataset*, NeurIPS 2021. [arXiv:2103.03874](https://arxiv.org/abs/2103.03874)
- **MATH-500**: subset dari Lightman dkk., *Let's Verify Step by Step*, 2023. [arXiv:2305.20050](https://arxiv.org/abs/2305.20050)
- **AIME 2024**: soal American Invitational Mathematics Examination 2024, versi Hugging Face `HuggingFaceH4/aime_2024`.
