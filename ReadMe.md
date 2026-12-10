# Analisis Komparatif Pembelajaran Mesin untuk Prediksi Ketinggian Air dalam Sistem 3 Wadah Air Terhubung

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-PINN%20%7C%20DNN%20%7C%20LSTM-ee4c2c.svg)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Tradisional-f7931e.svg)](https://scikit-learn.org/)
[![Kasus: Three-Tank System](https://img.shields.io/badge/kasus-Three--Tank%20System-0891b2.svg)](#data-dan-sistem)

Capstone Project Mata Kuliah Pembelajaran Mesin, **Kelompok 2**, Fisika FMIPA Universitas Padjadjaran.

| Nama | NPM | Akun GitHub | Bagian |
|:--|:--|:--|:--|
| Renita | 140310240004 | `renita24001` | Data, EDA, dan skenario pengujian |
| Naila Tiara Sapariani | 140310240038 | `nailasapariani` | Machine Learning tradisional |
| Alif Aulia Rahman | 140310240053 | `alif24003` | DNN dan LSTM |
| Sandy Fauzi Amrulloh | 140310240054 | `SandyFauzi` | Physics-Informed Neural Network (PINN) |

## Demonstrasi Visual

### Sistem yang dimodelkan

Pompa 1 mengisi Tangki 1 dan Pompa 2 mengisi Tangki 3, sedangkan Tangki 2 hanya terisi lewat pipa penghubung. Animasi di bawah memakai data Trial 21 ($u_1 = 1$, $u_2 = 0$).

![Sistem tiga tangki](figures/sistem_tiga_tangki.gif)

### Cara PINN belajar dari data dan fisika

Kemiringan kurva prediksi dihitung dengan *automatic differentiation*, lalu dibandingkan dengan laju yang diminta persamaan tangki. Selisih keduanya menjadi loss fisika, termasuk pada rentang waktu yang tidak punya data.

![Loss PINN](figures/loss_pinn.gif)

**Ilustrasi optimizer pada lembah loss** (lanskapnya ilustrasi, bukan loss asli):

![Optimizer pada permukaan loss](figures/optimizer_permukaan_loss.gif)

### Hasil utama

**Perbandingan RMSE uji semua model** (skala log, S1 kiri dan S2 kanan):

![Perbandingan semua model](figures/perbandingan_semua_model.png)

**Prediksi PINN terhadap data uji:**

![Prediksi PINN pada data uji](figures/pinn_prediksi_uji.png)

## Ringkasan Proyek

Proyek ini membandingkan beberapa pendekatan pembelajaran mesin untuk memprediksi ketinggian air $h_1$, $h_2$, dan $h_3$ pada tiga tangki yang saling terhubung. Masukannya adalah waktu $t$ serta daya Pompa 1 dan Pompa 2 ($u_1$, $u_2$), dan ketiga ketinggian diprediksi sekaligus (*multi-output*).

Kasus tiga tangki ini sering ditemui pada pengolahan *Waste Water Treatment*. Aliran antartangki perlu dijaga agar tidak ada tangki yang melebihi kapasitasnya, sehingga kemampuan memprediksi ketinggian air di waktu berikutnya menjadi penting.

Tiga kategori model dibandingkan dengan data dan pembagian skenario yang sama persis:

| Kategori | Model | Notebook |
|:--|:--|:--|
| Machine Learning Tradisional | ARX-Poly (Time Series), Polynomial Ridge, SVR, KNN, Gradient Boosting | `ML_tradisional.ipynb` |
| Neural Network | DNN, dengan LSTM sebagai pembanding | `DNN.ipynb` |
| Physics-Informed Neural Network | PINN Baseline, PINN Soft IC + L-BFGS, PINN Hard IC + L-BFGS | `PINN.ipynb` |

Selain akurasi (RMSE, MAE, MaxAE, $R^2$), setiap model juga diperiksa kepatuhannya pada hukum fisika lewat residual ODE dan galat neraca massa. Alasannya, model yang akurat pada titik data belum tentu menghasilkan kurva yang masuk akal secara fisis.

## Data dan Sistem

Dataset berasal dari simulasi sistem tiga tangki pada Workneh & Raptis (2025). Isinya 25 percobaan dengan kombinasi daya pompa $u_1, u_2 \in \{0; 0{,}25; 0{,}5; 0{,}75; 1\}$, masing-masing selama 61 detik.

Pemeriksaan dan pembersihan data dilakukan di `Bagian_Renita_Data_EDA_Skenario_Uji.ipynb`:

1. `data/Three Tank System.csv` dibaca, lalu 165 baris `NaN` pada waktu pecahan `x,5 s` dibuang. Hasilnya 1.525 baris (25 percobaan × 61 detik), disimpan sebagai `data/Three_Tank_System_Clean.csv`.
2. Neraca massa total diverifikasi. Hasilnya $R^2 = 1{,}0000$, sehingga data dianggap bebas kebocoran.
3. Simetri dan kelinearan diuji pada $t = 30\text{–}60$ s, dengan deviasi maksimum 0,78 mm.
4. Fase transien ($0\text{–}25$ s) menuju *quasi-steady state* dianalisis. Total daya $(u_1 + u_2)$ berkorelasi $r = 0{,}99997$, dan ketimpangan $|u_1 - u_2|$ berkorelasi $r = 0{,}9248$.

![Laju kenaikan ketinggian](figures/eda_laju_kenaikan.png)

## Skenario Pengujian

Data tidak dibagi secara acak. Titik waktu yang berdekatan dalam satu percobaan nilainya hampir sama, sehingga *random split* akan membocorkan data uji ke data latih (*data leakage*). Karena itu dipakai dua skenario yang masing-masing menguji kemampuan berbeda:

| Skenario | Latih | Validasi | Uji | Yang diuji |
|:--|:--|:--|:--|:--|
| **S1 (Masa Depan)** | $t \le 35$ s, semua percobaan | $36\text{–}45$ s | $46\text{–}60$ s | Ekstrapolasi waktu ke depan |
| **S2 (Pompa Baru)** | 18 percobaan lainnya | Trial 7, 11, 19 | Trial 9, 12, 15, 18 | Kombinasi pompa yang belum pernah dilihat |

Pembagian ini disimpan di `output/eda_config.json` dan dibaca oleh semua notebook, sehingga perbandingannya adil.

![Skenario S1 dan S2](figures/eda_skenario_s1_s2.png)

## Ringkasan Hasil Evaluasi Data Uji

Angka di bawah adalah rata-rata metrik uji lintas seed dari folder `output/`.

| Skenario | Kategori | Model Teratas | RMSE (mm) | MaxAE (mm) | ODE Res (mm/s) | Waktu Latih (s) |
|---|---|---|---:|---:|---:|---:|
| **S1 (Masa Depan)** | ML Tradisional | ARX-Poly (Time Series) | 0,529 | 2,538 | 0,250 | 0,052 |
| **S1 (Masa Depan)** | PINN | PINN Soft IC + L-BFGS | 1,406 | 7,590 | 0,226 | 17,441 |
| **S1 (Masa Depan)** | PINN | PINN Hard IC + L-BFGS | 1,445 | 7,029 | 0,253 | 18,949 |
| **S1 (Masa Depan)** | Neural Network | DNN | 4,407 | 27,257 | 0,859 | 3,070 |
| **S2 (Pompa Baru)** | PINN | PINN Soft IC + L-BFGS | 0,413 | 1,358 | 0,179 | 33,416 |
| **S2 (Pompa Baru)** | Neural Network | DNN | 0,435 | 1,881 | 0,257 | 7,070 |
| **S2 (Pompa Baru)** | ML Tradisional | ARX-Poly (Time Series) | 0,438 | 0,944 | 0,320 | 0,040 |

Cara membaca tabel ini:

- **S1:** ARX-Poly paling akurat, karena memakai nilai ketinggian pada detik sebelumnya sebagai masukan. Model lain hanya menerima $(t, u_1, u_2)$. Di antara model yang tidak melihat riwayat, PINN paling akurat dan residual ODE-nya paling kecil (0,226 mm/s).
- **S2:** hampir semua model sudah di bawah 1 mm, dan PINN Soft IC + L-BFGS sedikit lebih unggul.
- **LSTM** (S1 6,07 mm, S2 0,53 mm) tidak lebih baik dari DNN meskipun parameternya sekitar 40 kali lebih banyak (51.139 berbanding 1.283). Hal ini karena pompa bernilai konstan dalam satu percobaan, sehingga ingatan LSTM tidak banyak menolong.

Tabel komparasi lengkap ada di Bagian 7.1 `PINN.ipynb`.

## Cara Kerja PINN

PINN adalah jaringan saraf biasa yang menerima $(t/60, u_1, u_2)$ dan mengeluarkan $(h_1, h_2, h_3)$. Bedanya ada pada loss, karena loss PINN juga menghukum jaringan ketika kurvanya melanggar persamaan tangki. Urutan kerjanya sebagai berikut:

1. Jaringan menerima waktu ternormalisasi $\tau = t/60$ dan daya kedua pompa, lalu mengeluarkan tiga ketinggian.
2. Prediksi pada titik data dibandingkan dengan data asli, dan hasilnya menjadi $\mathcal{L}_\text{data}$.
3. Pada setiap epoch diambil 512 titik *collocation* acak di seluruh rentang $0\text{–}60$ s. Titik-titik ini tidak punya label.
4. Turunan $dh/dt$ pada titik *collocation* dihitung dengan *automatic differentiation* PyTorch. Karena waktunya dinormalisasi, turunan terhadap $\tau$ dibagi 60.
5. Turunan itu dibandingkan dengan ruas kanan persamaan tangki, dan selisihnya menjadi $\mathcal{L}_\text{fisika}$.
6. Kondisi awal $h(0) = 0{,}1$ m dijaga lewat $\mathcal{L}_{IC}$ (*Soft IC*), atau dikunci langsung pada bentuk output (*Hard IC*).
7. Ketiga loss dijumlahkan dengan bobot $\lambda$, lalu jaringan dilatih dengan Adam dan dihaluskan dengan L-BFGS.

$$\mathcal{L} = \mathcal{L}_\text{data} + \lambda\,\mathcal{L}_\text{fisika} + \lambda_{IC}\,\mathcal{L}_{IC}$$

### Persamaan pengatur

Persamaannya diturunkan dari konservasi massa tiap tangki, dengan debit antartangki mengikuti hukum Torricelli:

$$\frac{dh_1}{dt} = A_1 u_1 + B_1 f(h_2, h_1)$$

$$\frac{dh_2}{dt} = -B_1 f(h_2, h_1) - B_2 f(h_2, h_3)$$

$$\frac{dh_3}{dt} = A_3 u_2 + B_2 f(h_2, h_3)$$

$$f(a, b) = \operatorname{sign}(a - b)\sqrt{|a - b|}$$

Koefisien $A$ dan $B$ diambil dari paper. Di dalam loss, akar pada $f$ diganti dengan versi halus $\Delta h / (\Delta h^2 + \varepsilon^2)^{1/4}$ dengan $\varepsilon = 10^{-4}$, supaya gradiennya tidak meledak ketika $\Delta h \to 0$.

**Suku bocor $C\sqrt{h}$ dibuat nol.** Pada data $t \le 45$ s, galat ODE dengan $C = 0$ hanya 0,000013 m/s, sedangkan dengan nilai $C$ dari paper galatnya 0,004709 m/s, sekitar 371 kali lebih besar. Dengan suku bocor, $dh_1/dt$ malah menjadi negatif setelah sekitar $t = 7$ s, padahal data menunjukkan air terus naik.

![Cek suku bocor](figures/pinn_cek_kebocoran.png)

### Pemilihan hyperparameter PINN

- **Optimizer:** Adam dengan $\eta = 0{,}01$ menghasilkan RMSE validasi terkecil pada S1 (2,27 mm) maupun S2 (0,61 mm). SGD dengan $\eta = 0{,}001$ paling lambat turun (37,01 mm).
- **Bobot fisika $\lambda$:** disapu dari 0,001 sampai 50, dan kurvanya berbentuk U. Jika $\lambda$ terlalu kecil, fisika hampir diabaikan; jika terlalu besar, data yang diabaikan. Titik terbaiknya $\lambda = 1$ untuk S1 dan $\lambda = 0{,}1$ untuk S2.
- **Kondisi awal dan L-BFGS:** tahap L-BFGS menurunkan galat pada kedua jenis kondisi awal. *Hard IC* membuat $h(0)$ tepat 0,1 m, tetapi akurasinya sedikit lebih rendah dari *Soft IC*.

![Sweep lambda](figures/pinn_sweep_lambda.png)

![Ablasi Soft/Hard IC dan L-BFGS](figures/pinn_ablasi_ic_lbfgs.png)

## Struktur Proyek

```text
ML-Final-Kelompok-2/
├── ReadMe.md                                   # dokumentasi proyek
├── Bagian_Renita_Data_EDA_Skenario_Uji.ipynb   # 1. pembersihan data, EDA, skenario S1-S2
├── ML_tradisional.ipynb                        # 2. lima model ML tradisional + uji konsistensi ODE
├── DNN.ipynb                                   # 3. DNN multi-seed dan pembanding LSTM
├── PINN.ipynb                                  # 4. PINN, tuning, ablasi, komparasi lintas kategori
├── data/
│   ├── Three Tank System.csv                   # data mentah simulasi
│   └── Three_Tank_System_Clean.csv             # data bersih, 1.525 baris
├── output/
│   ├── eda_config.json                         # konfigurasi bersama: path, kolom, skenario, koefisien
│   ├── metrik_ml_tradisional.csv               # metrik uji 5 model ML tradisional
│   ├── metrik_dnn.csv                          # metrik uji DNN dan LSTM
│   └── metrik_pinn.csv                         # metrik uji 3 varian PINN
└── figures/                                    # gambar dan animasi untuk README
```

Semua file metrik memakai kolom yang sama (`Skenario, Model, Seed, Param, Waktu_s, RMSE_mm, MAE_mm, MaxAE_mm, R2, RMSE_h1_mm, RMSE_h2_mm, RMSE_h3_mm, ODE_Res_mm_s`), sehingga bisa langsung digabung untuk perbandingan.

## Kebutuhan Sistem

- Python 3.10 atau lebih baru
- Jupyter Notebook atau JupyterLab
- GPU tidak wajib. Semua notebook bisa dijalankan di CPU, dan `PINN.ipynb` selesai sekitar 16 menit pada laptop Ryzen 5 4600H.

Pasang pustaka utama:

```bash
pip install numpy pandas matplotlib scikit-learn torch jupyter
```

## Cara Menjalankan

Jalankan notebook secara berurutan dari folder utama repository, karena notebook berikutnya membaca keluaran notebook sebelumnya:

1. `Bagian_Renita_Data_EDA_Skenario_Uji.ipynb` menghasilkan `data/Three_Tank_System_Clean.csv` dan `output/eda_config.json`.
2. `ML_tradisional.ipynb` dan `DNN.ipynb` menghasilkan `output/metrik_ml_tradisional.csv` dan `output/metrik_dnn.csv`.
3. `PINN.ipynb` menghasilkan `output/metrik_pinn.csv` dan tabel perbandingan lintas kategori. Notebook ini perlu dijalankan paling akhir.

Untuk menjalankan semuanya tanpa membuka Jupyter:

```bash
jupyter nbconvert --to notebook --execute --inplace Bagian_Renita_Data_EDA_Skenario_Uji.ipynb
jupyter nbconvert --to notebook --execute --inplace ML_tradisional.ipynb
jupyter nbconvert --to notebook --execute --inplace DNN.ipynb
jupyter nbconvert --to notebook --execute --inplace PINN.ipynb
```

## Metrik Evaluasi

| Metrik | Arti |
|:--|:--|
| RMSE, MAE (mm) | Rata-rata galat prediksi ketiga tangki pada data uji |
| MaxAE (mm) | Galat terbesar pada satu titik, untuk melihat kasus terburuk |
| $R^2$ | Proporsi variasi data yang bisa dijelaskan model |
| ODE Res (mm/s) | Selisih laju perubahan prediksi dengan laju dari persamaan tangki. Koefisien yang dipakai adalah hasil *least squares* yang sama untuk semua notebook, sehingga angkanya bisa dibandingkan antar-model. |
| Galat neraca massa (mm/s) | Selisih perubahan total volume air prediksi dengan air yang masuk dari pompa |

## Keterbatasan

- PINN pada S1 masih kalah dari ARX-Poly. Hal ini wajar karena ARX-Poly melihat riwayat ketinggian, sedangkan PINN hanya melihat $(t, u_1, u_2)$.
- Semua varian PINN masih memperkirakan Trial 25 terlalu rendah menjelang $t = 60$ s. Pada S1, galat *Soft IC* tumbuh lebih cepat dan disalip *Hard IC* setelah sekitar $t = 56$ s.
- Data berasal dari simulasi tanpa derau dan tanpa kebocoran, sehingga hasilnya belum tentu sama jika diterapkan pada sistem tangki fisik.

## Rujukan

Workneh, H., & Raptis, I. (2025). *A Comprehensive Experimental Liquid-Level Control System for Advancing Fault Diagnosis Research Innovation: Data, Models, and Procedures.* Advanced Control for Applications, 7, e70011. https://doi.org/10.1002/adc2.70011
