# Analisis Komparatif Machine Learning untuk Prediksi Ketinggian Air dalam Sistem 3 Wadah Air Terhubung

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-PINN%20%7C%20DNN%20%7C%20LSTM-ee4c2c.svg)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Classic%20ML-f7931e.svg)](https://scikit-learn.org/)
[![Kasus: Three-Tank System](https://img.shields.io/badge/kasus-Three--Tank%20System-0891b2.svg)](#data-dan-sistem)

Capstone Project Mata Kuliah Machine Learning, **Kelompok 2**, Fisika FMIPA Universitas Padjadjaran.

| Nama | NPM | Akun GitHub | Bagian |
|:--|:--|:--|:--|
| Renita | 140310240004 | `renita24001` | Data cleaning, EDA, dan test scenario |
| Naila Tiara Sapariani | 140310240038 | `nailasapariani` | Classic Machine Learning |
| Alif Aulia Rahman | 140310240053 | `alif24003` | DNN dan LSTM |
| Sandy Fauzi Amrulloh | 140310240054 | `SandyFauzi` | Physics-Informed Neural Network (PINN) |

## Demonstrasi Visual

### Sistem yang dimodelkan

Pompa 1 mengisi Tangki 1 dan Pompa 2 mengisi Tangki 3, sedangkan Tangki 2 hanya terisi lewat pipa penghubung. Animasi di bawah memakai data Trial 21 ($u_1 = 1$, $u_2 = 0$).

![Sistem tiga tangki](figures/sistem_tiga_tangki.gif)

### Animasi Classic ML (5 model)

Panel 2×2 di bawah merangkum cara kerja kelima model Classic ML memakai dataset bersih yang sama: *recursive rollout* tiap detik pada ARX-Poly, pengaruh *degree* dan *L2 regularization* pada Polynomial Ridge, *epsilon-insensitive tube* beserta perbandingan kernel RBF dan polynomial pada SVR, serta *Manhattan distance* KNN dan *residual correction* pada tree GBDT yang mendatar lewat $t = 45$ s.

![Animasi lima model Classic ML](figures/animasi_classic_ml.gif)

### Animasi Neural Network (DNN, LSTM) dan PINN

Panel berikutnya menampilkan cara kerja DNN dan perbandingan ukuran *architecture*-nya, rantai sekuensial LSTM, perhitungan *physics loss* PINN lewat *automatic differentiation* pada *collocation points* tanpa label, serta ilustrasi lintasan optimizer SGD, Adam, dan L-BFGS pada *3D loss landscape* (ilustrasi, bukan loss asli). Video utuh 1080p yang memuat seluruh model secara berurutan tersedia di [`animasi/Animasi_Semua_Model_ML_Kelompok2_1080p.mp4`](animasi/Animasi_Semua_Model_ML_Kelompok2_1080p.mp4).

![Animasi DNN, LSTM, dan PINN](figures/animasi_nn_pinn.gif)

### Hasil utama

**Perbandingan test RMSE semua model** (skala log, S1 kiri dan S2 kanan):

![Perbandingan semua model](figures/perbandingan_semua_model.png)

**Prediksi PINN terhadap test set:**

![Prediksi PINN pada test set](figures/pinn_prediksi_uji.png)

## Ringkasan Proyek

Proyek ini membandingkan beberapa pendekatan Machine Learning untuk memprediksi ketinggian air $h_1$, $h_2$, dan $h_3$ pada tiga tangki yang saling terhubung. Inputnya adalah waktu $t$ serta daya Pompa 1 dan Pompa 2 ($u_1$, $u_2$), dan ketiga ketinggian diprediksi sekaligus (*multi-output*).

Kasus tiga tangki ini sering ditemui pada pengolahan *Waste Water Treatment*. Aliran antartangki perlu dijaga agar tidak ada tangki yang melebihi kapasitasnya, sehingga kemampuan memprediksi ketinggian air di waktu berikutnya menjadi penting.

Tiga kategori model dibandingkan dengan data dan pembagian skenario yang sama persis:

| Kategori | Model | Notebook |
|:--|:--|:--|
| Classic Machine Learning | ARX-Poly (Time Series), Polynomial Ridge, SVR, KNN, Gradient Boosting | `ML_Classic.ipynb` |
| Neural Network | DNN, dengan LSTM sebagai pembanding | `DNN.ipynb` |
| Physics-Informed Neural Network | PINN Baseline, PINN Soft IC + L-BFGS, PINN Hard IC + L-BFGS | `PINN.ipynb` |

Selain akurasi (RMSE, MAE, MaxAE, $R^2$), setiap model juga diperiksa *physics consistency*-nya lewat ODE residual dan *mass balance error*. Alasannya, model yang akurat pada titik data belum tentu menghasilkan kurva yang masuk akal secara fisis.

## Data dan Sistem

Dataset berasal dari simulasi sistem tiga tangki pada Workneh & Raptis (2025). Isinya 25 percobaan dengan kombinasi daya pompa $u_1, u_2 \in \{0; 0{,}25; 0{,}5; 0{,}75; 1\}$, masing-masing selama 61 detik.

Pemeriksaan dan pembersihan data dilakukan di `EDA.ipynb`:

1. `data/Three Tank System.csv` dibaca, lalu 165 baris `NaN` pada waktu pecahan `x,5 s` dibuang. Hasilnya 1.525 baris (25 percobaan × 61 detik), disimpan sebagai `data/Three_Tank_System_Clean.csv`.
2. *Mass balance* total diverifikasi. Hasilnya $R^2 = 1{,}0000$, sehingga sistem tangki pada dataset dipastikan bebas *water leakage* (tanpa kebocoran air, $C = 0$).
3. Simetri dan linearitas diuji pada $t = 30\text{–}60$ s, dengan deviasi maksimum 0,78 mm.
4. Fase *transient* ($0\text{–}25$ s) menuju *quasi-steady state* dianalisis. Total daya $(u_1 + u_2)$ berkorelasi $r = 0{,}99997$, dan ketimpangan $|u_1 - u_2|$ berkorelasi $r = 0{,}9248$.

![Rate kenaikan ketinggian](figures/eda_laju_kenaikan.png)

## Skenario Pengujian

Data tidak dibagi secara acak. Titik waktu yang berdekatan dalam satu percobaan nilainya hampir sama, sehingga *random split* akan membocorkan test set ke training set (*data leakage*). Karena itu dipakai dua skenario yang masing-masing menguji kemampuan berbeda:

| Skenario | Train | Validation | Test | Yang diuji |
|:--|:--|:--|:--|:--|
| **S1 (Masa Depan)** | $t \le 35$ s, semua percobaan | $36\text{–}45$ s | $46\text{–}60$ s | *Time extrapolation* |
| **S2 (Pompa Baru)** | 18 percobaan lainnya | Trial 7, 11, 19 | Trial 9, 12, 15, 18 | *Unseen* kombinasi pompa |

Pembagian ini disimpan di `output/eda_config.json` dan dibaca oleh semua notebook, sehingga perbandingannya adil.

![Skenario S1 dan S2](figures/eda_skenario_s1_s2.png)

## Ringkasan Hasil Evaluasi Test Set

Angka di bawah adalah rata-rata test metric lintas seed dari folder `output/`.

| Skenario | Kategori | Model Teratas | Input | RMSE (mm) | MaxAE (mm) | ODE Res (mm/s) | Training Time (s) |
|---|---|---|---|---:|---:|---:|---:|
| **S1 (Masa Depan)** | Classic ML | ARX-Poly (Time Series) | $h(t-1), u$ | 0,529 | 2,538 | 0,250 | 0,052 |
| **S1 (Masa Depan)** | PINN | PINN Soft IC + L-BFGS | $t, u$ | 1,406 | 7,590 | 0,226 | 17,441 |
| **S1 (Masa Depan)** | PINN | PINN Hard IC + L-BFGS | $t, u$ | 1,445 | 7,029 | 0,253 | 18,949 |
| **S1 (Masa Depan)** | Neural Network | DNN | $t, u$ | 4,407 | 27,257 | 0,859 | 3,070 |
| **S2 (Pompa Baru)** | PINN | PINN Soft IC + L-BFGS | $t, u$ | 0,413 | 1,358 | 0,179 | 33,416 |
| **S2 (Pompa Baru)** | Neural Network | DNN | $t, u$ | 0,435 | 1,881 | 0,257 | 7,070 |
| **S2 (Pompa Baru)** | Classic ML | ARX-Poly (Time Series) | $h(t-1), u$ | 0,438 | 0,944 | 0,320 | 0,040 |

Cara membaca tabel ini:

- **S1:** ARX-Poly paling akurat karena menggunakan *recursive rollout* mulai dari $h(45)$ pada akhir *fit set* ($t \le 45$ s, tanpa menyentuh *test set* $46\text{–}60$ s), sedangkan model lain memetakan langsung dari $(t, u_1, u_2)$. Di antara model *direct mapping* yang tidak memakai riwayat $h(t-1)$, PINN paling akurat (1,406 mm) dengan ODE residual terkecil (0,226 mm/s).
- **S2:** hampir semua model sudah di bawah 1 mm, dan PINN Soft IC + L-BFGS paling rendah (0,413 mm). Pada skenario ini, ARX-Poly memulai *rollout* dari kondisi awal seragam $h(0) = 0{,}1$ m yang juga diketahui PINN.
- **LSTM** (S1 6,07 mm, S2 0,53 mm) tidak lebih baik dari DNN meskipun parameternya sekitar 40 kali lebih banyak (51.139 berbanding 1.283). Hal ini karena pompa bernilai konstan dalam satu percobaan, sehingga *memory* LSTM tidak banyak menolong.

Tabel komparasi lengkap ada di Bagian 7.1 `PINN.ipynb`.

## Cara Kerja Classic ML

Kelima model dilatih dengan `scikit-learn`. Hyperparameter dipilih hanya memakai validation set, lalu model dilatih ulang pada gabungan train + validation dan diuji satu kali pada test set.

| Model | Input → Output | Konfigurasi terpilih |
|:--|:--|:--|
| **ARX-Poly (Time Series)** | $[h_1, h_2, h_3]$ detik sebelumnya $+ [u_1, u_2] \to [\Delta h_1, \Delta h_2, \Delta h_3]$, diprediksi lewat *recursive rollout* langkah demi langkah | `degree=3`, `alpha=1e-4` (S1) dan `1e-6` (S2) |
| **Polynomial Ridge** | Polynomial expansion dari $[t/60, u_1, u_2] \to [h_1, h_2, h_3]$ | `degree=3` (S1) dan `degree=4` (S2), `alpha=0,01` |
| **SVR** | `StandardScaler` $[t/60, u_1, u_2]$, kernel `poly`/`rbf` | `poly`, `C=0,1`, `epsilon=0,001` |
| **KNN** | `StandardScaler` $[t/60, u_1, u_2]$ | Non-parametric distance-based baseline |
| **Gradient Boosting** | $[t/60, u_1, u_2]$ | Tree ensemble sampai 300 *estimators*, 3 seed |

ARX-Poly menjadi yang terbaik di Classic ML karena strukturnya mengikuti bentuk ODE: perubahan ketinggian dihitung dari ketinggian sebelumnya dan daya pompa. Untuk *direct mapping* $[t/60, u_1, u_2] \to [h_1, h_2, h_3]$ yang setara dengan input DNN dan PINN, model terbaiknya adalah Polynomial Ridge (S1 3,05 mm dan S2 0,58 mm).

## Cara Kerja DNN dan LSTM

**DNN** menerima input $[t/60, u_1, u_2]$ dan menghasilkan output $[h_1, h_2, h_3]$. Strukturnya sengaja dibuat sama dengan base network PINN, sehingga selisih akurasi DNN dan PINN mencerminkan pengaruh penambahan *physics loss*, bukan perbedaan arsitektur.

- Activation `Tanh` dengan Xavier Normal initialization, karena kurvanya halus dan *differentiable*, tidak patah-patah seperti `ReLU`.
- Learning rate diturunkan dengan *Cosine Annealing* dari $\eta$ menuju $0{,}01\eta$.
- Hyperparameter tuning dilakukan dalam dua tahap dengan 3 seed (`42, 7, 123`) dan 2.000 epoch:
  1. Arsitektur `2×32`, `2×64`, `3×64`, dan `4×64` dibandingkan. Hasilnya `2×32` terbaik untuk S1 (validation RMSE 3,38 mm), sedangkan network yang lebih besar melengkung menjauh di luar rentang data. Untuk S2 yang terbaik `3×64` (0,69 mm).
  2. Optimizer `Adam`, `SGD` (momentum 0,9), dan `RMSprop` diuji pada learning rate `1e-2`, `1e-3`, dan `1e-4`. Adam dengan `lr = 0,01` terbaik di kedua skenario, dan konfigurasi ini juga dipakai sebagai titik awal tuning PINN.
- Model final dilatih 4.000 epoch pada train + validation, lalu diuji pada test set.

**LSTM** (2 layer × 64 hidden unit + linear head) dipakai sebagai *sequential baseline*. LSTM membaca urutan $[t/60, u_1, u_2]$ per trial. Jumlah parameternya 51.139, sekitar 40 kali lipat DNN S1 (1.283 parameter), tetapi test RMSE S1-nya justru lebih besar (6,07 mm dibanding 4,41 mm) dan lebih tidak stabil antar seed. Hal ini karena daya pompa konstan dalam satu trial, sehingga $h$ sudah cukup ditentukan oleh $(t, u_1, u_2)$ dan *memory* LSTM tidak banyak menolong.

## Cara Kerja PINN

PINN adalah neural network biasa yang menerima $(t/60, u_1, u_2)$ dan menghasilkan output $(h_1, h_2, h_3)$. Bedanya ada pada loss, karena loss PINN juga memberi penalti ketika kurvanya melanggar *governing equations* tangki. Urutan kerjanya sebagai berikut:

1. Network menerima waktu ternormalisasi $\tau = t/60$ dan daya kedua pompa, lalu mengeluarkan tiga ketinggian.
2. Prediksi pada titik data dibandingkan dengan data asli, dan hasilnya menjadi $\mathcal{L}_\text{data}$.
3. Pada setiap epoch diambil 512 *collocation points* acak di seluruh rentang $0\text{–}60$ s. Titik-titik ini tidak punya label (*unlabeled*).
4. Turunan $dh/dt$ pada *collocation points* dihitung dengan *automatic differentiation* PyTorch. Karena waktunya dinormalisasi, turunan terhadap $\tau$ dibagi 60.
5. Turunan itu dibandingkan dengan ruas kanan persamaan tangki, dan selisihnya menjadi *physics loss* $\mathcal{L}_\text{fisika}$.
6. *Initial condition* $h(0) = 0{,}1$ m dijaga lewat $\mathcal{L}_{IC}$ (*Soft IC*), atau dikunci langsung pada bentuk output (*Hard IC*).
7. Ketiga loss dijumlahkan dengan *weight* $\lambda$, lalu network dilatih dengan Adam dan di-*fine-tune* dengan L-BFGS.

$$\mathcal{L} = \mathcal{L}_\text{data} + \lambda\,\mathcal{L}_\text{fisika} + \lambda_{IC}\,\mathcal{L}_{IC}$$

### Governing equations

Persamaannya diturunkan dari *mass conservation* tiap tangki, dengan *flow rate* antartangki mengikuti hukum Torricelli:

$$\frac{dh_1}{dt} = A_1 u_1 + B_1 f(h_2, h_1)$$

$$\frac{dh_2}{dt} = -B_1 f(h_2, h_1) - B_2 f(h_2, h_3)$$

$$\frac{dh_3}{dt} = A_3 u_2 + B_2 f(h_2, h_3)$$

$$f(a, b) = \operatorname{sign}(a - b)\sqrt{|a - b|}$$

Koefisien $A$ dan $B$ diambil dari paper. Di dalam loss, akar pada $f$ diganti dengan *smooth approximation* $\Delta h / (\Delta h^2 + \varepsilon^2)^{1/4}$ dengan $\varepsilon = 10^{-4}$, supaya gradiennya tidak meledak ketika $\Delta h \to 0$.

**Leak term $C\sqrt{h}$ dibuat nol.** Pada data $t \le 45$ s, ODE error dengan $C = 0$ hanya 0,000013 m/s, sedangkan dengan nilai $C$ dari paper error-nya 0,004709 m/s, sekitar 371 kali lebih besar. Dengan *leak term*, $dh_1/dt$ malah menjadi negatif setelah sekitar $t = 7$ s, padahal data menunjukkan air terus naik.

![Leak term check](figures/pinn_cek_kebocoran.png)

### Pemilihan hyperparameter PINN

- **Optimizer:** Adam dengan $\eta = 0{,}01$ menghasilkan validation RMSE terkecil pada S1 (2,27 mm) maupun S2 (0,61 mm). SGD dengan $\eta = 0{,}001$ paling lambat turun (37,01 mm).
- **Physics weight $\lambda$:** di-*sweep* dari 0,001 sampai 50, dan kurvanya berbentuk U. Jika $\lambda$ terlalu kecil, fisika hampir diabaikan; jika terlalu besar, data yang diabaikan. Titik terbaiknya $\lambda = 1$ untuk S1 dan $\lambda = 0{,}1$ untuk S2.
- **Initial condition dan L-BFGS:** tahap L-BFGS menurunkan error pada kedua jenis *initial condition*. *Hard IC* membuat $h(0)$ tepat 0,1 m, tetapi akurasinya sedikit lebih rendah dari *Soft IC*.

![Sweep lambda](figures/pinn_sweep_lambda.png)

![Ablation study Soft/Hard IC dan L-BFGS](figures/pinn_ablasi_ic_lbfgs.png)

## Struktur Proyek

```text
ML-Final-Kelompok-2/
├── README.md                          # dokumentasi proyek
├── EDA.ipynb                          # 1. data cleaning, EDA, test scenario S1-S2
├── ML_Classic.ipynb                   # 2. lima model Classic ML + ODE consistency check
├── DNN.ipynb                          # 3. DNN multi-seed dan LSTM sebagai baseline
├── PINN.ipynb                         # 4. PINN, tuning, ablation study, cross-category comparison
├── data/
│   ├── Three Tank System.csv          # raw data simulasi
│   └── Three_Tank_System_Clean.csv    # clean data, 1.525 baris
├── output/
│   ├── eda_config.json                # shared config: path, kolom, skenario, koefisien
│   ├── metrik_ml_classic.csv          # test metrics 5 model Classic ML
│   ├── metrik_dnn.csv                 # test metrics DNN dan LSTM
│   └── metrik_pinn.csv                # test metrics 3 varian PINN
├── ppt/                               # slide presentasi final kelompok
│   ├── PPT ML Kelompok 2 Final.pptx   # slide presentasi 42 halaman beserta 11 klip animasi
│   └── PPT ML Kelompok 2 Final.pdf    # versi PDF presentasi final
├── animasi/                           # video animasi Manim 3Blue1Brown bergaya PPT
│   └── Animasi_Semua_Model_ML_Kelompok2_1080p.mp4
└── figures/                           # gambar dan animasi untuk README
    ├── sistem_tiga_tangki.gif         # animasi sistem (Trial 21, gaya PPT)
    ├── animasi_classic_ml.gif         # panel 2x2 animasi 5 model Classic ML
    ├── animasi_nn_pinn.gif            # panel 2x2 animasi DNN, LSTM, dan PINN
    ├── eda_*.png                      # plot dari EDA.ipynb
    ├── pinn_*.png                     # plot dari PINN.ipynb
    └── perbandingan_semua_model.png   # cross-category comparison
```

Semua file metrik memakai kolom yang sama (`Skenario, Model, Seed, Param, Waktu_s, RMSE_mm, MAE_mm, MaxAE_mm, R2, RMSE_h1_mm, RMSE_h2_mm, RMSE_h3_mm, ODE_Res_mm_s`), sehingga bisa langsung digabung untuk perbandingan.

## Kebutuhan Sistem

- Python 3.10 atau lebih baru
- Jupyter Notebook atau JupyterLab
- GPU tidak wajib. Semua notebook bisa dijalankan di CPU, dan `PINN.ipynb` selesai sekitar 16 menit pada laptop Ryzen 5 4600H.

Install library utama:

```bash
pip install numpy pandas matplotlib scikit-learn torch jupyter
```

## Cara Menjalankan

Jalankan notebook secara berurutan dari folder utama repository, karena notebook berikutnya membaca output notebook sebelumnya:

1. `EDA.ipynb` menghasilkan `data/Three_Tank_System_Clean.csv` dan `output/eda_config.json`.
2. `ML_Classic.ipynb` dan `DNN.ipynb` menghasilkan `output/metrik_ml_classic.csv` dan `output/metrik_dnn.csv`.
3. `PINN.ipynb` menghasilkan `output/metrik_pinn.csv` dan tabel *cross-category comparison*. Notebook ini perlu dijalankan paling akhir.

Untuk menjalankan semuanya tanpa membuka Jupyter:

```bash
jupyter nbconvert --to notebook --execute --inplace EDA.ipynb
jupyter nbconvert --to notebook --execute --inplace ML_Classic.ipynb
jupyter nbconvert --to notebook --execute --inplace DNN.ipynb
jupyter nbconvert --to notebook --execute --inplace PINN.ipynb
```

## Evaluation Metrics

| Metrik | Arti |
|:--|:--|
| RMSE, MAE (mm) | Rata-rata prediction error ketiga tangki pada test set |
| MaxAE (mm) | Error terbesar pada satu titik (*worst case*) |
| $R^2$ | Proporsi variance data yang bisa dijelaskan model |
| ODE Res (mm/s) | Selisih *rate of change* prediksi terhadap *governing equations*. Evaluasi *post-hoc* memakai satu set koefisien *least squares* (`physics_ls_no_leak`) dari *fit set* S1 ($t \le 45$ s) untuk semua notebook agar konsisten. Koefisien ini tidak dipakai saat training model (PINN memakai koefisien tetap Tabel 1 paper) dan tidak memengaruhi metrik RMSE, MAE, MaxAE, maupun $R^2$. |
| Mass balance error (mm/s) | Selisih perubahan total volume air prediksi dengan *inflow* dari pompa |

## Limitations

- **Perbedaan input antar-model:** PINN pada S1 masih kalah dari ARX-Poly karena ARX-Poly memakai *state* sebelumnya $h(t-1)$ secara rekursif (dimulai dari $h(45)$), sedangkan DNN, LSTM, dan PINN hanya menerima $(t, u_1, u_2)$. Keunggulan ARX-Poly di S1 mencerminkan struktur *autoregressive*-nya, bukan semata perbedaan algoritma.
- **Kalibrasi *post-hoc* ODE residual S2:** Koefisien `physics_ls_no_leak` yang dipakai bersama untuk menghitung `ODE Res` diestimasi dari *fit set* S1 ($t \le 45$ s pada seluruh 25 percobaan, termasuk potongan awal 4 trial uji S2). Koefisien ini tidak dipakai saat training maupun perhitungan RMSE/MAE/$R^2$. Pengecekan ulang memakai *fit set* S2 murni (21 percobaan tanpa trial uji S2) hanya menggeser koefisien maksimum 0,18%, sehingga peringkat dan kesimpulan evaluasi tetap sama.
- **Trial 25 dan horizon waktu:** Semua varian PINN masih memperkirakan Trial 25 terlalu rendah menjelang $t = 60$ s. Pada S1, error *Soft IC* tumbuh lebih cepat dan disalip *Hard IC* setelah sekitar $t = 56$ s.
- **Data simulasi:** Dataset berasal dari simulasi tanpa *noise* sensor dan tanpa *water leakage* ($C = 0$), sehingga hasilnya belum tentu sama ketika diterapkan pada sistem tangki fisik.

## Rujukan

Workneh, H., & Raptis, I. (2025). *A Comprehensive Experimental Liquid-Level Control System for Advancing Fault Diagnosis Research Innovation: Data, Models, and Procedures.* Advanced Control for Applications, 7, e70011. https://doi.org/10.1002/adc2.70011
