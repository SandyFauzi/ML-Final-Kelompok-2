# Analisis Komparatif Pembelajaran Mesin untuk Prediksi Ketinggian Air dalam Sistem 3 Wadah Air Terhubung

Repository ini memuat data dan notebook pengerjaan Capstone Project Mata Kuliah Pembelajaran Mesin oleh **Kelompok 2**. Proyek ini membandingkan kinerja tiga kategori model pembelajaran mesin, yaitu Machine Learning tradisional, Neural Network, dan Physics-Informed Neural Network (PINN), untuk memprediksi ketinggian permukaan air pada tiga tangki yang saling terhubung (`h1_m`, `h2_m`, dan `h3_m`) secara bersamaan. Kasus tiga tangki terhubung ini umum ditemui pada sistem manajemen *Waste Water Treatment*, karena aliran air antar tangki dapat terganggu jika salah satu tangki melampaui kapasitasnya sehingga prediksi ketinggian air di masa depan diperlukan.

## Anggota Kelompok

| Akun | Nama Orang |
|---|---|
| `SandyFauzi` | Sandy Fauzi Amrulloh |
| _(belum diisi)_ | Alif Aulia Rahman |
| _(belum diisi)_ | Renita |
| _(belum diisi)_ | Naila Tiara Sapariani |

## Isi Repository

| File | Keterangan |
|---|---|
| `Prediksi_Ketinggian_Air_3_Tangki.ipynb` | Notebook utama kelompok yang memuat pembersihan data, EDA, perbandingan model (Polynomial Regression, Random Forest, DNN, dan PINN), serta evaluasi akhir |
| `PINN.ipynb` | Notebook eksperimen pengembangan mandiri PINN (sapuan bobot fisika λ lebih lebar, *hard constraint* kondisi awal, optimasi L-BFGS, dan evaluasi konsistensi fisika) |
| `Three Tank System.csv` | Dataset mentah hasil simulasi sistem tiga tangki (1.690 baris) |
| `Three_Tank_System_Clean.csv` | Dataset bersih (1.525 baris) hasil penghapusan 165 baris `NaN` pada waktu pecahan |

## Gambaran Data dan Alur Kerja

Sistem pada dataset ini menerima masukan waktu (`Time_s`) serta daya dua pompa (`Pump1_PWM` untuk Tangki 1 dan `Pump2_PWM` untuk Tangki 3), lalu menghasilkan keluaran ketinggian air pada ketiga tangki (`h1_m`, `h2_m`, `h3_m`) dalam satuan meter. Tangki 2 tidak memiliki pompa sendiri, sehingga ketinggian airnya bergantung pada aliran pipa penghubung dari Tangki 1 dan Tangki 3.

Untuk tahapan pengolahan dan pemodelannya dapat diikuti pada urutan berikut:

1. Data mentah `Three Tank System.csv` berjumlah 1.690 baris diperiksa terlebih dahulu, lalu ditemukan 165 baris pada waktu pecahan (seperti 6,5 s dan 13,5 s) yang kelima kolom pompa dan sensornya bernilai `NaN`. Karena data pada detik bulat 0 sampai 60 s sudah lengkap, ke-165 baris kosong tersebut dihapus (bukan diinterpolasi agar tidak menambahkan angka buatan), sehingga diperoleh 1.525 baris bersih yang terdiri dari 25 percobaan kali 61 detik dengan kondisi awal seragam `h1(0) = h2(0) = h3(0) = 0,1 m`.
2. Setelah data bersih, data tidak dibagi secara acak per baris karena titik waktu yang bersebelahan nilainya sangat dekat sehingga dapat membocorkan informasi data uji ke data latih. Pembagian dilakukan dengan dua skenario: **S1 (prediksi masa depan)** memakai `t = 0..35 s` untuk latih, `t = 36..45 s` untuk validasi, dan `t = 46..60 s` untuk uji; lalu **S2 (kombinasi pompa baru)** menyisihkan 3 percobaan untuk validasi (`Trial_ID` 7, 19, 11) dan 4 percobaan untuk uji (`Trial_ID` 9, 12, 18, 15).
3. Sebelum melatih PINN, persamaan konservasi massa dan hukum Torricelli dari rujukan diuji terhadap data bersih. Jika suku kebocoran (`C1, C2, C3`) diikutsertakan, maka galat persamaan naik jauh dibandingkan saat `C = 0` (dan estimasi Least Squares pada data latih menghasilkan nilai `C` mendekati nol). Oleh karena itu, model PINN memakai bentuk sistem sehat tanpa kebocoran:

```text
dh1/dt = A1 * u1 + B1 * f(h2, h1)
dh2/dt = -B1 * f(h2, h1) - B2 * f(h2, h3)
dh3/dt = A2 * u2 + B2 * f(h2, h3)

dengan f(a, b) = sign(a - b) * sqrt(|a - b|)
```

4. Keempat model utama dilatih menggunakan masukan `[t, u1, u2]` dan keluaran `[h1, h2, h3]` yang sama, lalu seluruh pemilihan hyperparameter dilakukan hanya pada data validasi. Setelah parameter terbaik ditemukan, model dilatih ulang pada gabungan data latih dan validasi menggunakan 3 *seed* (`42, 7, 123`) lalu dievaluasi sekali pada data uji.
5. Pada `PINN.ipynb`, dilakukan pengembangan lanjutan pada bagian PINN dengan memperlebar rentang bobot fisika λ dari `[0,01; 1,0]` menjadi `[0,001; 50,0]`, juga membandingkan kondisi awal lunak (*Soft IC*) dengan kondisi awal terkunci di arsitektur (*Hard IC*: `h = 0,1 + 0,3 * (t/60) * f(x)`), serta menambahkan tahap pemolesan optimizer **L-BFGS** setelah **Adam**.

## Ringkasan Hasil Pengujian

### 1. Perbandingan Model Utama (`Prediksi_Ketinggian_Air_3_Tangki.ipynb`)

Nilai di bawah adalah rata-rata RMSE data uji ketiga tangki dalam milimeter (mm):

| Kategori | Model | S1: Masa Depan (mm) | S2: Pompa Baru (mm) |
|---|---|---:|---:|
| Physics-Informed NN | **PINN** | **2,01 ± 0,03** | **0,30 ± 0,04** |
| ML Tradisional | Polynomial Regression (Ridge) | 3,21 | 0,58 |
| Neural Network | Dense Neural Network (DNN) | 4,74 ± 0,46 | 0,37 ± 0,03 |
| ML Tradisional | Random Forest | 24,03 ± 0,05 | 15,79 ± 0,24 |
| Acuan non-ML | Simulasi fisika murni | 0,93 | 0,53 |
| Acuan non-ML | Ekstrapolasi linear | 0,10 | - |

### 2. Hasil Pengembangan PINN (`PINN.ipynb`)

Pengujian 3 *seed* pada skenario dan split yang sama menunjukkan bahwa pemolesan dengan L-BFGS menurunkan galat ekstrapolasi S1 hampir separuhnya, sementara *Hard IC* menjamin galat kondisi awal `h(0) = 0,1 m` tepat `0,0000 mm` dan menurunkan galat neraca massa total:

| Varian PINN (2000 epoch Adam) | S1 RMSE (mm) | S2 RMSE (mm) | Galat Maks IC (mm) | Galat Neraca Massa S1 (mm/s) |
|---|---:|---:|---:|---:|
| PINN Baseline (Soft IC + Adam) | 2,772 ± 0,091 | 0,552 ± 0,044 | 7,9038 (S1) | 0,8645 |
| PINN Soft IC + L-BFGS | 1,406 ± 0,040 | 0,413 ± 0,085 | 3,6983 (S1) | 0,3799 |
| PINN Hard IC + L-BFGS | 1,445 ± 0,216 | 0,523 ± 0,102 | 0,0000 | 0,1512 |

## Cara Menjalankan

Pastikan Python beserta library yang dipakai sudah terpasang:

```bash
pip install numpy pandas matplotlib scikit-learn torch
```

Lalu buka salah satu notebook (`Prediksi_Ketinggian_Air_3_Tangki.ipynb` atau `PINN.ipynb`) menggunakan VS Code, Jupyter Notebook, atau Google Colab pada folder utama repository ini, kemudian jalankan seluruh sel secara berurutan (*Run All*).

## Kesimpulan Singkat

Dari hasil pengujian pada kedua skenario, dapat disimpulkan bahwa PINN menjadi model pembelajaran mesin dengan akurasi dan konsistensi fisika paling baik dibandingkan Polynomial Regression, Random Forest, dan DNN, terutama ketika memprediksi ketinggian air ke masa depan (S1) yang belum memiliki label data. Penambahan pemolesan L-BFGS dan *Hard IC* juga terbukti mampu menekan galat prediksi serta menjaga kepatuhan terhadap hukum konservasi massa dan syarat awal sistem. Pada data nyata nantinya, hasil prediksi tetap perlu mempertimbangkan derau sensor dan kemungkinan perubahan daya pompa terhadap waktu.

## Rujukan

Workneh, H., & Raptis, I. (2025). *A Comprehensive Experimental Liquid-Level Control System for Advancing Fault Diagnosis Research Innovation: Data, Models, and Procedures.* Advanced Control for Applications, 7, e70011. https://doi.org/10.1002/adc2.70011
