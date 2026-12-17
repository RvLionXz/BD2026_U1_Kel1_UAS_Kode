# UAS Big Data — Analisis Bias Jenis Perangkat terhadap Sentimen Ulasan Produk Elektronik Lazada Indonesia Menggunakan PySpark MLlib

Repositori kode untuk Ujian Akhir Semester mata kuliah **Big Data (2032TI036)**, Program Studi Teknologi Informasi, Universitas Islam Negeri Ar-Raniry.

## Anggota Kelompok 1 (Kelas U1)

| Nama | NIM |
|------|-----|
| Reval Maulidan | 240705131 |
| Maulana Akbar | 240705105 |
| Muhammad Abrar | 240705063 |
| T. Sultansyah Rumi | 240705168 |

## Ringkasan

Penelitian menganalisis 203.787 ulasan produk elektronik Lazada Indonesia (2014–2019) dan menguji apakah jenis perangkat (`clientType`) berasosiasi dengan sentimen. Setelah pembersihan, 89.530 ulasan (rating 1, 2, 4, dan 5) dipakai untuk melatih empat model PySpark MLlib: Naive Bayes, Logistic Regression, Random Forest, dan LinearSVC.

- **Teks:** Tokenizer → StopWordsRemover → HashingTF 2^16 (65.536 fitur) → IDF
- **Perangkat:** OneHotEncoder (5 dimensi)
- **Total fitur:** 65.541
- **Split:** 80/20, seed 42 → 71.816 latih / 17.714 uji
- **Tuning:** ParamGridBuilder + TrainValidationSplit, metrik F1 weighted

## Hasil pada Data Uji

| Model | Akurasi | F1 weighted | ROC-AUC | PR-AUC | F1 negatif | Waktu latih (dtk) |
|-------|--------:|------------:|--------:|-------:|-----------:|------------------:|
| Naive Bayes | 0,9403 | 0,9442 | 0,6792 | 0,9450 | 0,7443 | 26,7 |
| **Logistic Regression** | **0,9780** | **0,9780** | **0,9822** | 0,9964 | **0,8890** | 155,9 |
| Random Forest | 0,9008 | 0,8538 | 0,8051 | 0,9733 | 0,0000 | 842,4 |
| LinearSVC | 0,9643 | 0,9629 | 0,9765 | **0,9965** | 0,8040 | 222,7 |

Logistic Regression memberi kinerja terbaik. Uji chi-square menunjukkan asosiasi signifikan namun lemah antara jenis perangkat dengan rating (χ² = 6.527,05; df = 16; Cramér's V = 0,0895) dan sentimen (χ² = 1.268,56; df = 4; Cramér's V = 0,1190). Hasil ini menunjukkan **asosiasi, bukan hubungan kausal**.

## Lingkungan Eksperimen

| Komponen | Versi / Nilai |
|----------|---------------|
| Python | 3.13.18 |
| PySpark | 4.0.5 |
| Java | OpenJDK 21.0.13.1 |
| Platform | Google Colab, 2 core, `local[*]` |
| Shuffle partitions | 8 |
| Seed | 42 |

## Dataset

**Lazada Indonesian Reviews** (Grikomsn, 2019) — <https://www.kaggle.com/datasets/grikomsn/lazada-indonesian-reviews>

Dataset tidak disertakan di repositori ini. Unduh `20191002-reviews.csv` lalu letakkan di Google Drive pada path:

```
MyDrive/BigData-Lazada/20191002-reviews.csv
```

## Struktur Repositori

```
.
├── UAS_Lazada_Colab.ipynb   # Notebook utama (30 sel, output tersimpan)
├── uji_asosiasi.py          # Chi-square, Cramér's V, Wilson 95% CI
├── make_figures.py          # Grafik ROC, PR, perangkat, dan benchmark
├── requirements.txt
├── versions.txt             # versi Python, PySpark, Java
├── uas_outputs/             # 23 berkas hasil eksperimen final
└── figures/                 # 4 gambar untuk laporan
```

## Cara Menjalankan

### Notebook (Google Colab)

1. Buka `UAS_Lazada_Colab.ipynb` di Google Colab.
2. Jalankan **Runtime → Run all**, lalu setujui permintaan mount Google Drive.
3. Hasil tersimpan di `MyDrive/BigData-Lazada/uas_outputs/` dan `uas_outputs.zip`.

### Skrip

```bash
pip install -r requirements.txt

LAZADA_CSV=~/Downloads/20191002-reviews.csv \
UAS_OUTPUT_DIR=./uas_outputs \
python uji_asosiasi.py

UAS_OUTPUT_DIR=./uas_outputs \
UAS_FIG_DIR=./figures \
python make_figures.py
```

Jika variabel lingkungan tidak diisi, skrip mencari folder `uas_outputs` di samping atau di atas folder skrip.

## Berkas Keluaran (`uas_outputs/`)

| Berkas | Isi |
|--------|-----|
| `comparison.csv` | Metrik, waktu, dan hyperparameter terbaik empat model |
| `cm_*.csv` | Confusion matrix per model |
| `by_device_*.csv` | Akurasi dan proporsi positif per jenis perangkat |
| `roc_*.csv`, `pr_*.csv` | Data kurva ROC dan Precision-Recall |
| `feature_importance.csv` | Porsi fitur teks vs perangkat |
| `benchmark.csv` | CSV vs Parquet dan skala data |
| `cleaning_report.csv` | Jumlah baris tiap tahap pembersihan |
| `uji_asosiasi.csv`, `uji_asosiasi.json` | Chi-square, Cramér's V, Wilson CI |
| `metrics_uas.json` | Ringkasan eksperimen |

## Keterbatasan

- Dijalankan di Colab `local[*]` dengan 2 core, bukan cluster.
- Gradient-Boosted Trees dan Decision Tree tidak selesai dalam batas waktu wajar; model keempat memakai LinearSVC.
- Benchmark PySpark vs Pandas tidak diukur; perbandingan pemrosesan terbatas pada CSV vs Parquet dan skala data Spark.
- Uji chi-square menunjukkan asosiasi, bukan hubungan sebab-akibat.

## Tautan

- Notebook Colab: <https://colab.research.google.com/drive/1d35uyQiTPEWj9D4f5IftfP3df7vftajK>
- Dataset: <https://www.kaggle.com/datasets/grikomsn/lazada-indonesian-reviews>
