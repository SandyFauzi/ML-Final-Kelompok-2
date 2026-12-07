# Analisis Komparatif Pembelajaran Mesin untuk Prediksi Ketinggian Air dalam Sistem 3 Wadah Air Terhubung

Repository ini digunakan untuk pengerjaan Capstone Project Mata Kuliah Pembelajaran Mesin oleh **Kelompok 2**. Proyek ini bertujuan membandingkan kinerja beberapa pendekatan pembelajaran mesin untuk memprediksi ketinggian air pada tiga tangki yang saling terhubung (`h1_m`, `h2_m`, dan `h3_m`) secara bersamaan berdasarkan waktu dan masukan daya dua pompa. Kasus sistem tiga tangki ini sering ditemui pada pengelolaan *Waste Water Treatment*, karena aliran air antar tangki perlu dijaga agar tidak ada tangki yang melebihi kapasitasnya sehingga prediksi ketinggian air di masa depan menjadi penting.

## Anggota Kelompok

| Akun | Nama Orang |
|---|---|
| `SandyFauzi` | Sandy Fauzi Amrulloh |
| `alif24003` | Alif Aulia Rahman |
| _(belum diisi)_ | Renita |
| `nailasapariani` | Naila Tiara Sapariani |

## Isi Repository

| File | Keterangan |
|---|---|
| `Prediksi_Ketinggian_Air_3_Tangki.ipynb` | Notebook utama kelompok untuk analisis data, perbandingan model, dan evaluasi |
| `ML_tradisional.ipynb` | Notebook pengembangan dan komparasi 5 model Machine Learning Tradisional (ARX-Poly, Polynomial Ridge, SVR, KNN, dan Gradient Boosting), lengkap dengan EDA inti, uji konsistensi persamaan fisika per tangki, dan perbandingan dengan DNN |
| `DNN.ipynb` | Notebook pengembangan model Dense Neural Network (DNN), pemilihan hyperparameter multi-seed, dan perbandingan dengan LSTM |
| `PINN.ipynb` | Notebook pengembangan model Physics-Informed Neural Network (PINN) |
| `Three Tank System.csv` | Dataset mentah simulasi sistem tiga tangki |
| `Three_Tank_System_Clean.csv` | Dataset bersih yang sudah dibuang baris kosongnya |
| `results/metrik_ml_tradisional.csv` | Metrik evaluasi data uji untuk 5 model Machine Learning Tradisional |
| `results/metrik_dnn.csv` | Metrik evaluasi multi-seed data uji untuk model DNN dan pembanding LSTM |

## Gambaran Umum Pengerjaan

Secara garis besar, masukan yang dipakai pada proyek ini adalah waktu serta daya Pompa 1 dan Pompa 2, lalu model diminta memprediksi ketinggian permukaan air pada ketiga tangki secara bersamaan. Tahapan yang dikerjakan di dalam repository ini meliputi:

1. **Pemeriksaan dan Pembersihan Data**: mengecek isi dataset mentah, menangani nilai kosong (`NaN`), lalu memahami pola dinamika tiap tangki terhadap perubahan daya pompa.
2. **Pemodelan dan Perbandingan**: membandingkan minimal tiga kategori model sesuai instruksi proyek, yaitu:
   - **Machine Learning Tradisional** (`ML_tradisional.ipynb`): memuat pembersihan data & EDA inti (verifikasi 25 percobaan, respons transien $t = 21\text{ s}$, serta pemeriksaan terpisah persamaan laju $dh_1/dt$, $dh_2/dt$, $dh_3/dt$), penyetelan hyperparameter, dan komparasi 5 model teratas, yaitu **ARX-Poly** (model autoregresif khusus *time series* yang memprediksi laju perubahan masing-masing tangki secara rekursif), **Polynomial Ridge**, **SVR** (kernel polinomial), **KNN**, dan **Gradient Boosting**. Pemilihan kelima model ini didasarkan pada karakter data sistem tiga tangki yang berupa deret waktu kontinu dan halus: pendekatan autoregresif, polinomial, dan kernel polinomial mampu menangkap interaksi waktu–pompa serta meneruskan tren secara halus, sementara KNN dan Gradient Boosting digunakan sebagai pembanding berbasis jarak dan *ensemble* pohon (menggantikan *Random Forest* yang kurang cocok untuk ekstrapolasi tren kontinu, serta tidak memakai *K-Means* karena merupakan metode *clustering* dan bukan regresi *multi-output*).
   - **Neural Network** (Dense Neural Network).
   - **Physics-Informed Neural Network (PINN)** yang menggabungkan data dengan persamaan konservasi massa, hukum Torricelli, dan kondisi awal sistem melalui *automatic differentiation*.
3. **Evaluasi**: membandingkan akurasi prediksi serta konsistensi fisika dari masing-masing kategori model pada skenario pengujian yang ditetapkan.

## Cara Menjalankan

Pastikan Python dan library utama berikut sudah terpasang:

```bash
pip install numpy pandas matplotlib scikit-learn torch
```

Setelah itu, buka notebook `.ipynb` yang ingin dijalankan menggunakan VS Code, Jupyter Notebook, atau Google Colab pada folder utama repository ini, lalu jalankan sel secara berurutan.

## Status Pengerjaan

Repository ini masih dalam tahap pengerjaan dan penyempurnaan oleh masing-masing anggota kelompok. Ringkasan hasil akhir dan kesimpulan akan dilengkapi pada `ReadMe.md` setelah seluruh eksperimen dan penggabungan notebook selesai dilakukan.

## Rujukan

Workneh, H., & Raptis, I. (2025). *A Comprehensive Experimental Liquid-Level Control System for Advancing Fault Diagnosis Research Innovation: Data, Models, and Procedures.* Advanced Control for Applications, 7, e70011. https://doi.org/10.1002/adc2.70011
