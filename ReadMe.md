# Analisis Komparatif Pembelajaran Mesin untuk Prediksi Ketinggian Air dalam Sistem 3 Wadah Air Terhubung

Capstone Project Mata Kuliah Pembelajaran Mesin, **Kelompok 2**.

## Anggota Kelompok

| Akun | Nama Orang |
|---|---|
| SandyFauzi | Sandy Fauzi Amrulloh |
| _(isi akun GitHub)_ | Alif Aulia Rahman |
| _(isi akun GitHub)_ | Renita |
| _(isi akun GitHub)_ | Naila Tiara Sapariani |

## Objektif

Memprediksi ketinggian air di masa depan pada ketiga tangki (`h1_m`, `h2_m`, `h3_m`) secara bersamaan dari waktu dan daya kedua pompa.

## Isi Repository

| File | Keterangan |
|---|---|
| `Prediksi_Ketinggian_Air_3_Tangki.ipynb` | Notebook utama: EDA, desain model, training, evaluasi, dan penjelasan tiap langkah |
| `program/PINN.ipynb` | Notebook pengembangan mandiri PINN (sapuan λ, Hard IC, L-BFGS, dan konsistensi fisika) |
| `data/Three_Tank_System_Clean.csv` | Dataset bersih hasil penghapusan 165 baris `NaN` untuk `program/PINN.ipynb` |
| `Three Tank System.csv` | Dataset |
| `results/metrik_uji.csv` | Metrik data uji per model, seed, dan tangki |
| `requirements.txt` | Library yang dipakai |
| `Pembagian_Tugas_Kelompok_2.pdf` | Pembagian tugas anggota |

## Cara Menjalankan

Dibuat dengan Python 3.13 (CPU).

```bash
pip install -r requirements.txt
python -m nbconvert --to notebook --execute --inplace Prediksi_Ketinggian_Air_3_Tangki.ipynb
```

Notebook juga bisa dibuka di VS Code lalu dijalankan dengan **Run All**. Waktu eksekusi sekitar 8 menit pada laptop pembuatnya.

## Data

- Data mentah 1.690 baris. Sebanyak 165 baris pada waktu pecahan seluruhnya `NaN` dan dihapus.
- Data bersih 1.525 baris: 25 percobaan (semua kombinasi PWM 0; 0,25; 0,5; 0,75; 1 untuk dua pompa), masing-masing 0–60 detik.
- Temuan utama EDA:
  - Baris `NaN` tersebar acak (1–11 per percobaan), sehingga aman dihapus.
  - Neraca massa total cocok sempurna dengan koefisien pompa paper (R² ≈ 1), bukti tidak ada kebocoran.
  - Sistem hampir simetris cermin antara pompa 1/tangki 1 dan pompa 2/tangki 3.
  - Kurva hampir lurus pada t = 30–60 s (menyimpang < 1 mm dari garis lurus).

## Model

| Kategori | Model |
|---|---|
| Machine Learning tradisional | Polynomial Regression (Ridge), Random Forest sebagai pembanding |
| Neural Network | Dense Neural Network |
| Physics-Informed Neural Network | PINN dengan konservasi massa, hukum Torricelli, dan kondisi awal h(0) = 0,1 m |

Persamaan PINN, dengan f(a, b) = sign(a − b)·√|a − b|:

```
dh1/dt = A1·u1 + B1·f(h2, h1)
dh2/dt = −B1·f(h2, h1) − B2·f(h2, h3)
dh3/dt = A3·u2 + B2·f(h2, h3)
```

Suku kebocoran pada paper dihilangkan karena hasil identifikasi pada data ini mendekati nol.

## Hasil (RMSE data uji, milimeter)

- **S1, masa depan:** latih dan validasi t = 0–45 s, uji t = 46–60 s.
- **S2, kombinasi pompa baru:** 4 percobaan utuh disisihkan sebagai data uji.

| Model | S1 | S2 |
|---|---|---|
| **PINN** | **2,01** | **0,30** |
| Polynomial Regression | 3,21 | 0,58 |
| DNN | 4,74 | 0,37 |
| Random Forest | 24,03 | 15,79 |
| Acuan: simulasi fisika murni | 0,93 | 0,53 |
| Acuan: ekstrapolasi linear | 0,10 | – |

PINN paling akurat di antara model pembelajaran mesin yang dibandingkan. Pada S1, dua acuan non-ML masih lebih akurat karena data uji hampir linear dan sangat sesuai dengan persamaan fisika. Pembahasan lengkap ada di bagian 8 notebook.

## Rujukan

Workneh, H., & Raptis, I. (2025). A Comprehensive Experimental Liquid-Level Control System for Advancing Fault Diagnosis Research Innovation: Data, Models, and Procedures. *Advanced Control for Applications: Engineering and Industrial Systems, 7*, e70011. https://doi.org/10.1002/adc2.70011
