#import "els-cas.typ": *

#let paper-authors = (
  (
    name: "Muhammad Irzam Hafis F.",
    affiliations: ("a",),
    email: "5054251024@student.its.ac.id",
    credit: "Conceptualization, Software (MLOps & Experiment Pipeline), Experiments, Writing - Original draft",
  ),
  (
    name: "Benedictus Ryu Gunawan",
    affiliations: ("a",),
    email: "5054251001@student.its.ac.id",
    credit: "Methodology (Fuzzy Logic & Rule Base), Validation, Writing - Review & editing",
  ),
  (
    name: "Evina Fitriyani",
    affiliations: ("a",),
    email: "5054251013@student.its.ac.id",
    credit: "Software (Frontend/Webchat), Visualization, Writing - Review & editing",
  ),
  (
    name: "Malfino Muhammad W.",
    affiliations: ("a",),
    corresponding: true,
    email: "5054251028@student.its.ac.id",
    credit: "Conceptualization, Methodology, Software (AI Backend & Inference Engine), Experiments, Writing - Original draft",
  ),
  (
    name: "Rayyan Muhtar Ali",
    affiliations: ("a",),
    email: "5054251051@student.its.ac.id",
    credit: "Software (Backend API), Formal analysis, Validation, Writing - Review & editing",
  ),
)

#show: els-cas.with(
  title: [FuzzyThink: Sistem 1 Berbasis _Fuzzy Inference System_ Mamdani untuk Mengatur Mode _Thinking_ dan Anggaran Token Qwen3],
  short-title: [FuzzyThink: Adaptive Mamdani FIS Controller for Qwen3],
  authors: paper-authors,
  short-authors: "M.I. Hafis F. et al.",
  affiliations: (
    (
      id: "a",
      text: "Program Studi S1-Rekayasa Kecerdasan Artifisial, Departemen Teknik Informatika, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia",
    ),
  ),
  journal: "Final Project Logika Fuzzy / Kecerdasan Komputasional (ITS)",
  title-note: "Laporan Final Project mata kuliah Logika Fuzzy / Kecerdasan Komputasional, Institut Teknologi Sepuluh Nopember.",
  double-column: true,
  lang: "id",
  keywords: (
    "Logika fuzzy",
    "Mamdani FIS",
    "Dual-process",
    "Qwen3",
    "Adaptive reasoning",
    "Anggaran token",
  ),
  abstract: [
    Model bahasa hibrida seperti Qwen3 dapat menjawab langsung (mode _non-thinking_) atau menyusun rantai penalaran panjang sebelum menjawab (mode _thinking_), tetapi pemilihan mode dan batas panjang penalaran masih ditentukan secara manual oleh pengguna. Pengaturan statis ini sering menyebabkan _overthinking_ pada soal mudah atau _underthinking_ pada soal sulit. Penelitian ini merancang dan mengevaluasi *FuzzyThink*, pengendali Sistem 1 berbasis _fuzzy inference system_ (FIS) Mamdani yang memetakan tiga masukan ringan, yaitu kompleksitas leksikal kueri ($C$), ketidakpastian draf awal 32 token Qwen3 ($U$), dan risiko domain ($R$), untuk menentukan mode berpikir serta anggaran token kontinu $B in [0, 8192]$ tanpa melatih ulang bobot LLM. Melalui enam eksperimen berurutan (E001–E006) pada `Qwen/Qwen3-4B` dengan pemisahan 20% kalibrasi ($n=464$) dan 80% uji ($n=1"."855$ pada ARC-Easy, GSM8K, dan MATH-500, ditambah $n=30$ AIME 2024 terpisah), konfigurasi *E004* (FIS Mamdani 27 aturan dengan risiko domain tiga tingkat) mencapai akurasi *93,05%* dengan rerata *1.145,0 token*. Hasil ini menghemat *26,88%* token dibanding selalu berpikir penuh B2 (93,69%, 1.565,9 token) tanpa penurunan akurasi yang signifikan (McNemar $p=0","1818$), dengan penghematan 74,55% pada ARC-Easy dan 37,96% pada GSM8K. *E004* memperoleh akurasi lebih tinggi dibanding anggaran tetap B3\_2048 ($+1","24$ pp, $p=0","0152$), aturan tegas B4 (92,24%, 1.187,3 token), model terlatih B5 (91,37%, $p=0","0010$), serta mode _thinking_ tanpa _budget forcing_ B6 (92,61%, 1.546,2 token). Pada studi ablasi (E006), penghapusan risiko domain $R$ ($-3","83$ pp, $p<10^(-6)$) dan penonaktifan eskalasi ($-3","24$ pp, $p<10^(-6)$) memberi penurunan akurasi terbesar, sedangkan varian Takagi-Sugeno orde nol mencapai akurasi 93,64% ($p=1","000$ terhadap B2) dengan penghematan 27,20% token. Sistem diimplementasikan sebagai pustaka Python dan aplikasi _webchat_ lokal dengan inspeksi aturan secara langsung.
  ],
)

= Pendahuluan

Kahneman membagi kognisi manusia menjadi Sistem 1 yang cepat, otomatis, dan intuitif, serta Sistem 2 yang lambat, sadar, dan analitis @kahneman2011thinking. Manusia tidak mengaktifkan Sistem 2 untuk menghitung $2+3$; Sistem 1 menilai sekilas apakah suatu persoalan cukup mudah dijawab langsung atau memerlukan penalaran mendalam.

Model penalaran besar modern meniru Sistem 2 dengan menghasilkan rantai pikir panjang sebelum jawaban akhir, tetapi belum memiliki Sistem 1 yang adaptif. Chen dkk. menunjukkan bahwa model bergaya o1 memakai token jauh berlebihan pada soal sepele (_overthinking_) @chen2024overthinking, sedangkan Wang dkk. menemukan bahwa model yang sama kerap berhenti terlalu dini pada jalur penalaran yang menjanjikan (_underthinking_) @wang2025underthinking. Keduanya memboroskan biaya komputasi atau menurunkan akurasi.

Qwen3 menggabungkan mode _thinking_ dan _non-thinking_ dalam satu model melalui sakelar `enable_thinking` dan penanda lunak `/think` serta `/no_think`, sekaligus tetap dapat menghasilkan jawaban ketika penalaran dipotong dengan _thinking budget_ @yang2025qwen3. Namun, keputusan kapan harus berpikir dan seberapa panjang anggarannya masih diserahkan kepada pengguna. Penentuan kebutuhan penalaran bersifat tidak tegas karena tidak ada batas pasti antara soal mudah dan soal cukup sulit. Logika fuzzy @zadeh1965fuzzy dan FIS Mamdani @mamdani1975experiment sesuai untuk memodelkan aturan keputusan linguistik semacam ini agar tetap dapat diperiksa manusia tanpa melatih ulang bobot LLM.

Tujuan penelitian ini adalah merancang, mengkalibrasi, dan mengevaluasi pengendali Sistem 1 berbasis FIS Mamdani bagi Qwen3. Kontribusi utama penelitian ini meliputi:
+ Perancangan FIS Mamdani tiga masukan $(C, U, R)$, mulai dari 18 aturan awal (E001) hingga basis aturan monoton 27 aturan dengan risiko domain tiga tingkat (E004), untuk menghasilkan anggaran berpikir kontinu.
+ Mekanisme pemakaian ulang draf Sistem 1 ($k=32$ token `/no_think`) sehingga pengukuran entropi tidak menambah biaya saat kueri dijawab tanpa berpikir, disertai eskalasi Sistem 1 $arrow$ Sistem 2 berbasis _fuzzy-OR_.
+ Evaluasi terhadap enam _baseline_ (B1–B6) dan lima studi ablasi (i–v), termasuk penalaan Algoritma Genetika (GA) pada himpunan kalibrasi.
+ Implementasi pustaka Python `fuzzythink` dengan antarmuka `answer(query)` dan aplikasi _webchat_ lokal (FastAPI) yang menampilkan derajat keanggotaan, aturan aktif, serta kurva defuzzifikasi untuk setiap kueri.

= Tinjauan Pustaka

Pendekatan proses ganda pada LLM telah dieksplorasi oleh System-1.x @saha2025system1x yang melatih _controller_ untuk membagi masalah perencanaan menjadi sub-tujuan mudah dan sulit. Pada penalaran adaptif, AdaptThink @zhang2025adaptthink dan Thinkless @fang2025thinkless melatih model dengan _reinforcement learning_ untuk memilih mode berpikir secara biner, tetapi memerlukan pelatihan RL yang mahal dan keputusannya tidak dapat dibaca per aturan. Di sisi lain, s1 @muennighoff2025s1 memperkenalkan _budget forcing_ dengan menyisipkan kalimat penutup dan token akhir-pikir saat anggaran habis; FuzzyThink memakai mekanisme serupa untuk membatasi anggaran kontinu.

Penelitian lain yang menggunakan logika fuzzy pada LLM dilakukan oleh Kashaniyan dan Jannesari @kashaniyan2026fuzzybon untuk memilih jumlah sampel paralel _best-of-$N$_. Berbeda dari pendekatan tersebut, FuzzyThink mengatur mode dan panjang satu rantai pikir pada model hibrida. FIS Mamdani @mamdani1975experiment dipilih karena konsekuen linguistiknya mudah dibaca, lalu dibandingkan langsung dengan FIS Takagi-Sugeno orde nol @takagi1985fuzzy dan penalaan GA sebagai ablasi (seperti pendekatan optimasi parameter pada ANFIS @jang1993anfis).

= Metode yang Diusulkan

== Arsitektur Dua Tahap dan Pemakaian Ulang Draf

@fig-arch mengilustrasikan alur kerja dua tahap FuzzyThink (konfigurasi E004). Setiap kueri pengguna $q$ masuk ke Sistem 1 yang melakukan komputasi ringan: mengekstraksi fitur teks $(C, R)$ dalam $<0","1$ ms dan meminta Qwen3 menulis draf awal $k=32$ token dalam mode `/no_think` beserta 20 _log-probability_ teratas untuk menghitung ketidakpastian draf $U_"draft"$. Selanjutnya FIS Mamdani menghitung keluaran tegas $y^* in [0, 1]$:

#cas-figure(
  image("figs/fig0_architecture.png", width: 100%),
  wide: true,
  caption: [Arsitektur dua tahap FuzzyThink (E004): ekstraksi sinyal Sistem 1 $(C, U_"draft", R)$, pengendali FIS Mamdani 27 aturan, serta percabangan jalur cepat (pemakaian ulang draf 32 token + gerbang eskalasi _fuzzy-OR_) dan jalur lambat (mode _thinking_ Qwen3 dengan anggaran adaptif $B$ dan _budget forcing_).],
) <fig-arch>

- *Jalur cepat ($y^* < tau_"direct"$):* draf 32 token dilanjutkan langsung dari prefiksnya sendiri (berbagi KV-_cache_ dengan vLLM @kwon2023vllm) hingga batas aman 480 token. Setelah selesai, ketidakpastian penuh jawaban $U_"ans"$ dihitung dan digabungkan via _fuzzy-OR_ $U_"post" = max(U_"draft", U_"ans")$. Jika jawaban mencapai batas 480 token, kehilangan `\boxed{}` pada soal matematika, atau evaluasi ulang FIS menghasilkan $y^*_"post" >= tau_"esc"$, kueri dieskalasi ke Sistem 2.
- *Jalur lambat ($y^* >= tau_"direct"$ atau tereskalasi):* Qwen3 masuk mode _thinking_ (`enable_thinking=True`) dengan batas anggaran $B$ token. Jika model menyelesaikan `</think>` sebelum $B$, tidak ada intervensi; jika menyentuh $B$, kalimat penutup singkat dan `</think>` disisipkan (_budget forcing_) lalu model melanjutkan ke jawaban akhir.

== Variabel Masukan $(C, U, R)$

Seluruh fitur numerik dinormalisasi ke $[0, 1]$ memakai persentil ke-5 ($p_05$) dan ke-95 ($p_95$) yang dihitung *hanya* pada himpunan kalibrasi ($n=464$):

$ tilde(x) = "clip"((x - p_05) / (p_95 - p_05), 0, 1). $

*Kompleksitas kueri $C$.* Pada E001, $C$ memakai rata-rata seragam empat fitur leksikal ($f_1$: log panjang kueri, $f_2$: jumlah angka/operator matematika, $f_3$: kata isyarat penalaran, $f_4$: klausa syarat). Profil kalibrasi E002 menunjukkan bahwa $f_3$ (AUROC 0,528) dan $f_4$ (AUROC 0,555) hampir acak, sedangkan $f_1$ (0,700), $f_2$ (0,726), dan kepadatan simbol LaTeX $f_"latex"$ (0,633) jauh lebih prediktif. Oleh karena itu, sejak E002–E004:

$ C = "clip"(0","40 tilde(f)_1 + 0","35 tilde(f)_2 + 0","25 tilde(f)_"latex", 0, 1). $

*Ketidakpastian $U$.* Untuk setiap token $t$ dari 20 _logprob_ teratas, entropi Shannon dihitung sebagai:

$ H_t = - sum_(v in "top-20") p_t (v) ln p_t (v). $

Karena model bahasa cenderung tahu kapan ia ragu @kadavath2022mostly, ketidakpastian draf menggabungkan entropi rata-rata dan puncak draf $U_"draft" = 0","5 tilde(H)_"mean" + 0","5 tilde(H)_"max"$, sedangkan pasca-Sistem 1 memakai gabungan entropi rata-rata (0,30), p95 (0,35), maksimum (0,15), dan log panjang jawaban (0,20) yang diagregasi dengan _fuzzy-OR_ $U_"post" = max(U_"draft", U_"ans")$.

*Risiko domain $R$.* Pengklasifikasi kata kunci/regex memberi skor prior per kategori: matematika simbolik $1","0$; kode $0","9$; soal cerita aritmetika $0","70$; logika/sains $0","55$; fakta singkat $0","30$; aritmetika sepele $0","20$; dan percakapan $0","10$. Pemisahan soal cerita matematika ($0","70$) dari matematika simbolik ($1","0$) memungkinkan E004 memakai tiga tingkat risiko linguistik.

== Himpunan Fuzzy, Basis Aturan, dan Defuzzifikasi

@fig-mf menampilkan fungsi keanggotaan E004: $C$, $U$, dan $R$ masing-masing memiliki tiga istilah (_Rendah_, _Sedang_, _Tinggi_), sedangkan keluaran $y$ memiliki lima istilah (_Nol_, _Pendek_, _Sedang_, _Panjang_, _Sangat Panjang_). Basis aturan lengkap E004 terdiri atas $3 times 3 times 3 = 27$ aturan monoton (@tbl-rules).

#cas-figure(
  image("figs/fig1_mf_e004.png", width: 100%),
  wide: true,
  caption: [Fungsi keanggotaan konfigurasi terbaik E004: (a) kompleksitas $C$ dan ketidakpastian $U$, (b) risiko domain tiga tingkat $R$ yang memisahkan sains/fakta (_Rendah_), soal cerita aritmetika (_Sedang_), dan matematika simbolik/kode (_Tinggi_), serta (c) fraksi anggaran keluaran $y$ dengan ambang $tau = 0","075$.],
) <fig-mf>

Untuk aturan ke-$j$ dengan anteseden $(A_j, B_j, D_j)$ dan konsekuen $O_j$, inferensi Mamdani memakai operator `min` (AND) dan agregasi `max`:

$ alpha_j = min(mu_(A_j)(C), mu_(B_j)(U), mu_(D_j)(R)), $

$ mu_"agg" (y) = max_j min(alpha_j, mu_(O_j)(y)). $

Nilai tegas diperoleh dengan _centroid_ pada 2001 titik grid lalu diskalakan ulang dari $[y_min, y_max]$ ke $[0, 1]$ agar anggaran penuh $B_max = 8192$ dapat tercapai pada kasus tersulit (memperbaiki batas atas centroid E001 sebesar 7.456 token). Implementasi NumPy murni diverifikasi silang terhadap `scikit-fuzzy` dengan galat maksimum $< 10^(-3)$ dan waktu inferensi $< 1$ ms.

#cas-table(
  caption: [Basis aturan monoton E004 ($3 times 3 times 3 = 27$ aturan): konsekuen anggaran $y$ untuk setiap kombinasi $(C, U, R)$. Singkatan: N = Nol, P = Pendek, S = Sedang, L = Panjang, SL = Sangat Panjang.],
  wide: false,
  columns: (auto, auto, auto, auto, auto),
  align: (left, left, center, center, center),
  header: ([Risiko $R$], [$C$], [$U$=Rendah], [$U$=Sedang], [$U$=Tinggi]),
  [Rendah], [Rendah], [N], [N], [P],
  [(fakta/sains)], [Sedang], [N], [N], [P],
  [], [Tinggi], [N], [P], [S],
  table.hline(stroke: 0.3pt + luma(140)),
  [Sedang], [Rendah], [N], [P], [P],
  [(soal cerita)], [Sedang], [P], [P], [P],
  [], [Tinggi], [P], [S], [S],
  table.hline(stroke: 0.3pt + luma(140)),
  [Tinggi], [Rendah], [N], [P], [L],
  [(simbolik/kode)], [Sedang], [P], [L], [SL],
  [], [Tinggi], [S], [SL], [SL],
) <tbl-rules>

== Bahan, Protokol Data, dan Analisis Statistik

Seluruh eksperimen dijalankan pada `Qwen/Qwen3-4B` (BF16, `seed=42`, $B_max = 8192$) menggunakan parameter sampling rekomendasi Qwen3: suhu $0","6$, top-$p$ $0","95$, top-$k$ $20$ untuk mode _thinking_, serta suhu $0","7$, top-$p$ $0","80$, top-$k$ $20$ untuk _non-thinking_. Empat _benchmark_ publik digunakan: ARC-Easy @clark2018arc (500 sampel acak dari 2.376 soal uji), GSM8K @cobbe2021gsm8k (1.319 soal uji), MATH-500 @lightman2023math500 (500 soal), dan AIME 2024 (30 soal kompetisi).

Setiap _benchmark_ utama dibagi acak (`seed=42`) menjadi *20% kalibrasi* ($n=464$: 100 ARC-Easy, 264 GSM8K, 100 MATH-500) dan *80% uji* ($n=1"."855$: 400 ARC-Easy, 1.055 GSM8K, 400 MATH-500). AIME 2024 seluruhnya dipakai sebagai himpunan uji dan dilaporkan terpisah. Seluruh persentil normalisasi, ambang $tau, theta$, model B5, dan penalaan GA dipasang *hanya* pada 464 soal kalibrasi tanpa menyentuh label uji.

== Enam _Baseline_, Studi Ablasi, dan Metrik

FuzzyThink dibandingkan terhadap enam _baseline_: *(B1)* selalu `/no_think`; *(B2)* selalu _thinking_ dengan $B_max=8192$ dan _budget forcing_; *(B3)* anggaran tetap $B in {512, 1024, 2048, 4096}$; *(B4)* aturan tegas $C > 0","5$ atau $U > 0","5 arrow B_max$; *(B5)* regresi logistik (mode) + regresi linear (anggaran kontinu) pada $(C, U, R)$ yang dilatih pada 464 soal kalibrasi; dan *(B6)* mode _thinking_ standar hingga $B_max$ tanpa kalimat penutup _budget forcing_.

Lima studi ablasi (E006) dilakukan terhadap E004: *(i)* menghapus satu masukan ($C=0","5$, tanpa $U$/tanpa draf sama sekali, atau $R=0","5$); *(ii)* fungsi keanggotaan Gauss menggantikan trapesium/segitiga; *(iii)* FIS Takagi-Sugeno orde nol menggantikan Mamdani; *(iv)* mematikan eskalasi; dan *(v)* penalaan parameter keanggotaan dan ambang $tau$ dengan Algoritma Genetika (populasi 36, 25 generasi, fungsi tujuan $"acc" - 0","04 dot "norm_tok"$) dengan kendala urutan ketat (_Rendah_ $<$ _Sedang_ $<$ _Tinggi_). Evaluasi memakai akurasi pencocokan eksak, rerata token keluaran, persentase penghematan token terhadap B2, latensi median (s), uji McNemar berpasangan eksak, serta selang kepercayaan 95% via _bootstrap_ 1.000 kali.

= Hasil

== Perbandingan B1–B6 dan Evolusi FuzzyThink (E001–E005)

@tbl-main merangkum seluruh _baseline_ (B1–B6) dan evolusi FuzzyThink (E001–E004) pada `overall_main` ($n=1"."855$) serta AIME 2024 ($n=30$), yang divisualisasikan pada @fig-pareto.

#cas-table(
  caption: [Perbandingan menyeluruh enam _baseline_ (B1–B6) dan evolusi FuzzyThink (E001–E004) pada `overall_main` ($n=1"."855$) serta AIME 2024 ($n=30$). Nilai $p$ adalah uji McNemar eksak berpasangan terhadap B2.],
  wide: true,
  columns: (1.5fr, 0.8fr, 0.85fr, 0.85fr, 0.8fr, 0.8fr, 0.75fr),
  align: (left, right, right, right, right, right, right),
  header: ([Metode / Eksperimen], [Main Acc], [Rerata Tok], [Hemat B2], [% Think], [$p$ vs B2], [AIME 24]),
  [B1 (Selalu `/no_think`)], [88,30%], [250,9], [83,98%], [0,0%], [$<10^(-6)$], [16,67%],
  [B3\_512 (Anggaran tetap)], [91,54%], [699,6], [55,32%], [100,0%], [0,0002], [16,67%],
  [B3\_1024 (Anggaran tetap)], [91,64%], [942,8], [39,79%], [100,0%], [0,0003], [16,67%],
  [B3\_2048 (Anggaran tetap)], [91,81%], [1.174,9], [24,97%], [100,0%], [0,0007], [26,67%],
  [B3\_4096 (Anggaran tetap)], [93,05%], [1.405,0], [10,27%], [100,0%], [0,1524], [43,33%],
  [B2 (Selalu _think_ 8192)], [*93,69%*], [1.565,9], [0,00%], [100,0%], [-], [56,67%],
  table.hline(stroke: 0.3pt + luma(140)),
  [B4 (Aturan tegas `C>0,5|U>0,5`)], [92,24%], [1.187,3], [24,18%], [50,8%], [$<10^(-4)$], [56,67%],
  [B5 (LogReg + LinReg pada C,U,R)], [91,37%], [833,1], [46,79%], [47,6%], [$<10^(-4)$], [26,67%],
  [B6 (Tanpa _budget forcing_)], [92,61%], [1.546,2], [1,26%], [100,0%], [$<10^(-4)$], [43,33%],
  table.hline(stroke: 0.3pt + luma(140)),
  [FT E001 (18 aturan awal)], [93,05%], [1.300,9], [16,92%], [82,6%], [0,1189], [33,33%],
  [FT E002 (Kalibrasi agresif)], [91,91%], [1.010,7], [35,45%], [27,5%], [0,0005], [56,67%],
  [FT E003 (Fuzzy-OR + budget)], [92,72%], [1.144,0], [26,94%], [48,6%], [0,0445], [53,33%],
  [*FT E004 (27 aturan, 3-tier R)*], [*93,05%*], [*1.145,0*], [*26,88%*], [56,3%], [*0,1818*], [*60,00%*],
) <tbl-main>

#cas-figure(
  image("figs/fig2_pareto_all.png", width: 92%),
  wide: false,
  caption: [Kurva akurasi terhadap rerata token keluaran pada `overall_main` ($n=1"."855$). FuzzyThink E004 (Mamdani) dan varian Sugeno-0 berada di atas kurva anggaran tetap B3 serta mendominasi B4, B5, dan B6.],
) <fig-pareto>

Dari @tbl-main, beberapa hasil utama dapat dicatat:
+ *Perbandingan terhadap B3 dan B4:* E004 menyamai akurasi B3\_4096 (93,05%) dengan 260 token lebih sedikit, mengungguli B3\_2048 sebesar $+1","24$ pp ($p=0","0152$) dengan token lebih rendah (1.145 vs 1.175), serta lebih akurat dan lebih hemat dibanding aturan tegas B4 ($+0","81$ pp dan 42 token lebih sedikit).
+ *Perbandingan terhadap B5:* Meskipun B5 dilatih pada fitur $(C, U, R)$ yang sama di himpunan kalibrasi, regresi linear anggaran kurang mampu menggeneralisasi ke soal kompetisi (`math500` turun ke 82,00%, AIME turun ke 26,67%). E004 lebih unggul secara signifikan dibanding B5 ($+1","68$ pp, McNemar $p=0","0010$) dengan aturan yang tetap dapat dibaca.
+ *Pengaruh _budget forcing_ (B6):* Pada 54 soal tempat Qwen3 mencapai 8.192 token tanpa menutup `</think>`, penyisipan kalimat penutup _budget forcing_ menghasilkan 24 jawaban benar tambahan (19/35 MATH-500, 4/16 AIME). Tanpa mekanisme ini, akurasi B6 turun ke 92,61% (di bawah E004) dengan penggunaan rata-rata 1.546,2 token.

== Performa Per _Benchmark_

@tbl-perbm dan @fig-perbm menunjukkan bahwa penghematan token E004 bergantung pada tingkat kesulitan tiap _benchmark_. Pada ARC-Easy, hanya 17,3% soal yang masuk mode _thinking_, sehingga penggunaan token berkurang *74,55%* (155,7 vs 611,7 token) dan latensi median turun $11","1 times$ (0,88 s vs 9,80 s) tanpa penurunan akurasi ($p=1","00$). Pada GSM8K, anggaran adaptif 600–1.024 mengurangi token sebesar *37,96%* ($p=0","62$). Pada MATH-500, 80,3% soal tetap berpikir (hemat 9,39%, $p=0","21$), sedangkan pada AIME 2024 seluruh soal mendapat anggaran penuh (60,00% vs B2 56,67%, $p=1","00$, meningkat $+26","7$ pp dari E001 yang memotong paksa 70% soal AIME).

#cas-table(
  caption: [Performa per _benchmark_ (Akurasi / Rerata Token) untuk seluruh _baseline_ (B1–B6), FuzzyThink E004 (Mamdani), dan varian Takagi-Sugeno orde nol (E006).],
  wide: true,
  columns: (1.35fr, 1fr, 1fr, 1.05fr, 1.05fr),
  align: (left, right, right, right, right),
  header: ([Metode], [ARC-Easy ($n=400$)], [GSM8K ($n=1"."055$)], [MATH-500 ($n=400$)], [AIME 2024 ($n=30$)]),
  [B1 (`/no_think`)], [95,50% / 48,3], [90,71% / 203,0], [74,75% / 579,8], [16,67% / 1.434,1],
  [B3\_512], [97,50% / 539,2], [93,84% / 620,0], [79,50% / 1.069,9], [16,67% / 1.776,1],
  [B3\_1024], [97,50% / 585,8], [93,93% / 847,6], [79,75% / 1.550,8], [16,67% / 2.323,5],
  [B3\_2048], [97,00% / 606,6], [94,03% / 1.011,5], [80,75% / 2.174,1], [26,67% / 3.236,0],
  [B3\_4096], [97,00% / 635,4], [94,31% / 1.122,3], [85,75% / 2.920,3], [43,33% / 5.101,8],
  [B2 (Think 8192)], [97,00% / 611,7], [94,22% / 1.156,9], [89,00% / 3.598,8], [56,67% / 7.904,8],
  table.hline(stroke: 0.3pt + luma(140)),
  [B4 (Crisp rule)], [96,50% / 292,7], [92,61% / 765,6], [87,00% / 3.194,1], [56,67% / 7.936,8],
  [B5 (LogReg + LinReg)], [96,25% / 68,2], [93,08% / 615,8], [82,00% / 2.171,4], [26,67% / 3.737,8],
  [B6 (No budget forcing)], [97,00% / 611,7], [94,12% / 1.155,9], [84,25% / 3.510,1], [43,33% / 7.292,0],
  table.hline(stroke: 0.3pt + luma(140)),
  [*FT E004 (Mamdani)*], [*96,75% / 155,7*], [*93,84% / 717,8*], [*87,25% / 3.261,0*], [*60,00% / 8.069,4*],
  [*Sugeno-0 (E006)*], [*97,25% / 143,7*], [*93,74% / 704,1*], [*89,75% / 3.285,5*], [*53,33% / 7.857,5*],
) <tbl-perbm>

#cas-figure(
  image("figs/fig3_per_benchmark.png", width: 100%),
  wide: true,
  caption: [Akurasi (a) dan rerata token (b) per _benchmark_ untuk seluruh _baseline_ (B1, B3\_2048, B2, B4, B5, B6) serta FuzzyThink E004 (Mamdani) dan Sugeno-0. Penghematan terbesar terjadi pada ARC-Easy ($-74","6\%$) dan GSM8K ($-38","0\%$), sedangkan soal kompetisi mempertahankan kapasitas penuh.],
) <fig-perbm>

== Hasil Studi Ablasi dan Penalaan GA (E006)

@tbl-abl dan @fig-abl menyajikan hasil lengkap lima ablasi (i–v) terhadap konfigurasi E004:

#cas-table(
  caption: [Hasil studi ablasi E006 (i–v) terhadap konfigurasi E004 pada `overall_main` ($n=1"."855$) dan AIME 2024 ($n=30$).],
  wide: true,
  columns: (1.7fr, 0.75fr, 0.8fr, 0.8fr, 0.75fr, 0.75fr, 0.75fr, 0.7fr),
  align: (left, right, right, right, right, right, right, right),
  header: ([Varian Ablasi], [Main Acc], [Token], [Hemat B2], [% Think], [$p$ vs B2], [$p$ vs E004], [AIME 24]),
  [*E004 (Mamdani 27 aturan)*], [*93,05%*], [1.145,0], [26,88%], [56,3%], [0,1818], [-], [*60,00%*],
  [(i) `Abl_no_C` ($C=0","5$)], [93,53%], [1.204,9], [23,05%], [69,7%], [0,7552], [0,2892], [53,33%],
  [(i) `Abl_no_U` (tanpa draf)], [93,32%], [1.126,7], [28,05%], [65,0%], [0,4011], [0,5966], [53,33%],
  [(i) `Abl_no_R` ($R=0","5$)], [*89,22%*], [512,3], [67,29%], [28,1%], [$<10^(-6)$], [$<10^(-6)$], [*6,67%*],
  [(ii) `Abl_gauss` (Gauss MF)], [93,48%], [1.280,8], [18,21%], [71,7%], [0,5847], [0,3581], [50,00%],
  [(iii) `Abl_sugeno0` (Sugeno-0)], [*93,64%*], [*1.139,9*], [*27,20%*], [52,9%], [*1,0000*], [0,1848], [53,33%],
  [(iv) `Abl_no_esc` (eskalasi OFF)], [*89,81%*], [861,3], [45,00%], [42,1%], [$<10^(-6)$], [$<10^(-6)$], [40,00%],
  [(v) `Abl_ga` (GA kalibrasi)], [92,13%], [930,0], [*40,61%*], [32,3%], [0,0006], [0,0784], [56,67%],
) <tbl-abl>

#cas-figure(
  image("figs/fig4_ablations.png", width: 100%),
  wide: true,
  caption: [Dampak setiap ablasi (E006) terhadap akurasi (a) dan rerata token (b) pada `overall_main`. Menghapus risiko domain $R$ atau mematikan eskalasi menurunkan akurasi secara drastis, sedangkan Takagi-Sugeno orde nol menyamai B2.],
) <fig-abl>

= Pembahasan

== Makna Temuan dan Analisis Komponen

Hasil ablasi pada @tbl-abl menunjukkan dua temuan mekanistik utama:
- *Pengaruh risiko domain $R$ dan eskalasi:* Menghapus $R$ (`Abl_no_R`) menurunkan akurasi `overall_main` sebesar $-3","83$ pp ($p<10^(-6)$) dan menurunkan akurasi AIME menjadi 6,67%. Mematikan eskalasi (`Abl_no_esc`) menurunkan `overall_main` sebesar $-3","24$ pp ($p<10^(-6)$, MATH-500 turun $-13","0$ pp), sehingga mekanisme eskalasi dari Sistem 1 ke Sistem 2 berperan penting dalam menjaga akurasi.
- *Kontribusi $C$ dan $U$:* Menghapus $C$ (`Abl_no_C`) menaikkan porsi _thinking_ dari 56,3% ke 69,7% ($+60$ token lebih banyak). Penghapusan sinyal $U$ (`Abl_no_U`, tanpa draf 32 token) tetap menghasilkan akurasi 93,32% pada `overall_main` (1.126,7 token), tetapi porsi _thinking_ naik ke 65,0% dan akurasi AIME turun menjadi 53,33%.
- *Bentuk fungsi keanggotaan, Mamdani vs Sugeno-0, dan GA:* Fungsi Gauss (`Abl_gauss`) memiliki ekor halus yang mengaktifkan lebih banyak aturan _thinking_ (71,7%, $+136$ token lebih banyak). Varian Takagi-Sugeno orde nol (`Abl_sugeno0`) mencapai *93,64%* pada `overall_main` (selisih 0,05 pp dari B2, $p=1","0000$, dan 89,75% pada MATH-500) dengan penghematan 27,20% token tanpa perhitungan grid centroid, sedangkan Mamdani E004 tetap lebih mudah ditafsirkan secara linguistik dan meraih akurasi AIME 2024 lebih tinggi (60,00%). Penalaan GA menaikkan akurasi kalibrasi ke 95,04% (766 token) dan menghemat 40,61% token pada data uji, tetapi menyebabkan penurunan akurasi yang signifikan dibanding B2 (92,13%, $p=0","0006$). Hasil ini menunjukkan adanya _overfitting_ pada himpunan kalibrasi berukuran sedang ($n=464$).

== Perbandingan dengan Penelitian Terdahulu

Dibanding metode berbasis _reinforcement learning_ seperti AdaptThink @zhang2025adaptthink dan Thinkless @fang2025thinkless yang mengubah bobot model dan hanya membuat keputusan biner, FuzzyThink bekerja sepenuhnya pada waktu inferensi tanpa pelatihan ulang serta menghasilkan anggaran kontinu. Dibanding pengendali fuzzy _best-of-$N$_ milik Kashaniyan dan Jannesari @kashaniyan2026fuzzybon yang mengalokasikan sampel paralel, FuzzyThink mengendalikan panjang satu lintasan penalaran dan dapat dipadukan dengan _budget forcing_ ala s1 @muennighoff2025s1. Keunggulan E004 terhadap model terlatih B5 juga mengindikasikan bahwa aturan monoton berbasis pengetahuan domain lebih tahan terhadap pergeseran distribusi soal (seperti dari GSM8K ke AIME 2024) dibandingkan regresi linear yang dipasang pada data kalibrasi terbatas.

== Keterbatasan dan Arah Penelitian Lanjutan

Keterbatasan utama penelitian ini adalah: (i) evaluasi dilakukan pada satu ukuran model (`Qwen/Qwen3-4B`) dan satu _seed_ (`42`), (ii) AIME 2024 hanya berisi 30 soal sehingga selisih 1 soal bernilai 3,33 pp, dan (iii) rubrik risiko domain berbasis regex belum diuji luas pada percakapan terbuka non-eksak. Penelitian lanjutan dapat mengevaluasi keluarga model Qwen3 berukuran lebih besar (8B–32B), menambahkan regularisasi silang pada penalaan GA atau ANFIS agar tidak _overfit_, serta mengganti pengklasifikasi risiko domain berbasis regex dengan pengklasifikasi semantik ringan untuk percakapan umum.

= Kesimpulan

Hasil pengujian menunjukkan bahwa pengendali Sistem 1 berbasis FIS Mamdani 27 aturan dapat mengurangi penggunaan token `Qwen/Qwen3-4B` sebesar *26,88%* dibanding mode selalu berpikir (B2) tanpa penurunan akurasi yang signifikan ($p=0","1818$), sekaligus memperoleh performa lebih baik dibanding anggaran tetap (B3), aturan tegas (B4), model terlatih (B5, $p=0","0010$), dan mode tanpa _budget forcing_ (B6). Risiko domain tiga tingkat dan eskalasi pasca-draf menjadi dua komponen yang paling berpengaruh pada performa sistem, sedangkan varian Takagi-Sugeno orde nol memberikan alternatif dengan akurasi mendekati B2 (93,64%, $p=1","000$) dan penghematan 27,20% token.

#heading(level: 1, numbering: none)[Ucapan Terima Kasih dan Materi Pendukung]

Penulis mengucapkan terima kasih kepada dosen pengampu mata kuliah Logika Fuzzy / Kecerdasan Komputasional, Departemen Teknik Informatika, Institut Teknologi Sepuluh Nopember, atas bimbingan dan masukan selama penyusunan proyek ini.

*Materi Pendukung.* Seluruh kode sumber pustaka Python `fuzzythink` (`src/fuzzythink/`), aplikasi _webchat_ lokal berbasis FastAPI (`webchat/app.py`, `webchat/static/index.html`) yang mendukung vLLM maupun `llama-server` pada GPU 16 GB (seperti RTX 5060 Ti, `Qwen3-4B-Q8_0.gguf`, 6,1 GB VRAM, $~78$ tok/s), seluruh _notebook_ eksperimen E001–E006, serta artefak hasil uji tersedia secara terbuka pada repositori GitHub proyek (`https://github.com/alfiwillianz/FuzzyThink`).

#print-credits(paper-authors)

#bibliography("refs.bib", style: "elsevier-vancouver", title: "References")
