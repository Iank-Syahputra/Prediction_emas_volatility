# Volatilitas Emas

### Sistem Deteksi Dini Risiko Investasi Berbasis Multi-Output LSTM

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1.3-000000?logo=flask&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

Repositori ini berisi proyek prediksi **volatilitas harga emas global (XAU/USD)** menggunakan
**Multi-Output LSTM**. Model memperkirakan besaran fluktuasi untuk lima horizon sekaligus —
H+1, H+5, H+7, H+14, dan H+30 hari perdagangan — lalu menerjemahkannya menjadi kategori
risiko **Rendah / Sedang / Tinggi**.

Proyek mencakup seluruh alur kerja: problem definition, audit data, cleaning, EDA, feature
engineering, pelatihan model, evaluasi test, interpretasi risiko, sampai **dashboard web Flask**
yang dapat dijalankan di komputer sendiri.

> **Disclaimer**
> Sistem ini **bukan** prediksi arah harga dan **bukan** saran investasi. Kategori risiko adalah
> interpretasi ordinal terhadap ambang data training, bukan probabilitas kerugian. Gunakan hasil
> sebagai bahan analisis, bukan sebagai dasar tunggal keputusan investasi.

---

## Daftar Isi

- [Ringkasan Proyek](#ringkasan-proyek)
- [Tampilan Sistem](#tampilan-sistem)
- [Hasil Utama](#hasil-utama)
- [Struktur Repositori](#struktur-repositori)
- [Mulai Cepat untuk Pemula](#mulai-cepat-untuk-pemula)
- [Cara Kerja Integrasi](#cara-kerja-integrasi)
- [API](#api)
- [Data dan Artefak](#data-dan-artefak)
- [Tahapan Proyek](#tahapan-proyek)
- [Pengujian](#pengujian)
- [Batasan](#batasan)
- [Troubleshooting](#troubleshooting)
- [Kontribusi](#kontribusi)
- [Lisensi](#lisensi)

---

## Ringkasan Proyek

| Komponen | Keterangan |
|---|---|
| Objek penelitian | Harga emas global (XAU/USD) |
| Timeframe | Daily (1D) |
| Sumber data | [Kaggle — XAUUSD Gold Price Historical Data](https://www.kaggle.com/datasets/novandraanugrah/xauusd-gold-price-historical-data-2004-2024) |
| Pendekatan | Supervised learning — regresi multi-output |
| Model | Multi-Output LSTM (PyTorch, CPU) |
| Target | *Dailyized forward realized volatility* |
| Horizon | H+1, H+5, H+7, H+14, H+30 |
| Fitur input | 20 fitur return, volatilitas, range, volume, dan tren |
| Lookback | 30 hari perdagangan |
| Output web | Lima nilai volatilitas + kategori risiko |
| Framework web | Flask 3.1 + template Jinja2 + SVG server-side |

Target untuk horizon `h` didefinisikan sebagai:

```text
Y(t,h) = sqrt( (1/h) * Σ(i=1..h) r(t+i)^2 )
```

dengan `r` adalah log return harian. Nilai disimpan sebagai desimal dan ditampilkan sebagai
persentase. H+1 setara dengan magnitudo return satu hari ke depan sehingga paling sulit
diprediksi; H+30 lebih halus karena merata-ratakan 30 hari.

---

## Tampilan Sistem

Dashboard menampilkan tanggal data yang benar-benar dipakai, konteks pasar, lima kartu horizon,
posisi nilai terhadap ambang q50/q80, ringkasan tren, dan grafik realized volatility.

[![Dashboard Volatilitas Emas](webapp/screenshots/dashboard.png)](webapp/screenshots/dashboard.png)

Halaman evaluasi menampilkan metrik test, perbandingan LSTM dengan Ridge dan naive `vol_20`,
kinerja kategori risiko, serta grafik aktual vs prediksi H+30.

[![Halaman evaluasi](webapp/screenshots/evaluation.png)](webapp/screenshots/evaluation.png)

Halaman metodologi menjelaskan target, arsitektur, ambang, kontrak inferensi, batasan, dan API.

[![Halaman metodologi](webapp/screenshots/about.png)](webapp/screenshots/about.png)

---

## Hasil Utama

Evaluasi dilakukan satu kali pada test period yang tidak dipakai untuk pelatihan, pemilihan model,
atau pemilihan ambang.

| Metrik test | LSTM | Ridge | Naive `vol_20` |
|---|---:|---:|---:|
| MAE rata-rata (%) | **0.287** | 0.287 | 0.322 |
| RMSE rata-rata (%) | **0.378** | 0.377 | 0.419 |
| Cakupan prediksi | 759 / 790 endpoint test (**96.1%**) | — | — |

LSTM dibandingkan naive:

- MAE membaik sekitar **11.0%**.
- RMSE membaik sekitar **9.7%**.
- LSTM dan Ridge secara statistik **sulit dibedakan**; keunggulan LSTM yang utama adalah
  kemampuan memodelkan urutan temporal, bukan selisih MAE yang besar.

Kinerja per horizon:

| Horizon | MAE (%) | RMSE (%) | Korelasi | Macro F1 | High-risk recall |
|---|---:|---:|---:|---:|---:|
| H+1 | 0.468 | 0.620 | 0.239 | 0.320 | 0.078 |
| H+5 | 0.273 | 0.366 | 0.398 | 0.505 | 0.250 |
| H+7 | 0.250 | 0.339 | 0.413 | 0.533 | 0.258 |
| H+14 | 0.224 | 0.293 | 0.436 | 0.507 | 0.287 |
| H+30 | 0.219 | 0.272 | 0.355 | 0.481 | 0.341 |

**Catatan penting:** high-risk recall masih rendah, terutama H+1. Artinya banyak periode
berisiko tinggi yang tidak ditangkap model. Angka lengkap, confusion matrix, dan audit ambang
tersedia di folder `models/` dan halaman `/evaluasi`.

Prediksi terbaru yang dapat dibentuk dari data adalah **13 Januari 2026**:

| Horizon | Estimasi (%) | Kategori |
|---|---:|---|
| H+1 | 0.9721 | Sedang |
| H+5 | 1.1874 | Sedang |
| H+7 | 1.1680 | Sedang |
| H+14 | 1.2464 | Sedang |
| H+30 | 1.2415 | Sedang |

Tanggal tersebut berada **di luar cakupan evaluasi test** (test berakhir 1 Agustus 2025), sehingga
prediksinya bersifat eksploratif dan belum memiliki ground truth.

---

## Struktur Repositori

```text
.
├── VolatilitasEmas.ipynb          # Notebook Tahap 01–09, lengkap dengan output
├── Problem_definition.md          # Dokumen problem definition
├── requirements.txt               # Dependency Python yang dipin
├── README.md
├── LICENSE
├── .gitignore
│
├── data/
│   └── processed/
│       ├── xauusd_daily_modeling.csv   # Tabel modeling: 20 fitur, 5 target, split
│       ├── xauusd_daily_clean.csv
│       ├── feature_dictionary.csv
│       ├── feature_qa.json
│       └── cleaning_summary.json
│
├── models/
│   ├── lstm_multioutput.pt         # Checkpoint model terkunci
│   ├── feature_scaler.joblib
│   ├── target_scaler.joblib
│   ├── model_config.json
│   ├── risk_thresholds.csv         # q50/q80 training per horizon
│   ├── model_card.json
│   ├── evaluation_summary.json
│   ├── risk_summary.json
│   ├── test_predictions.csv
│   ├── risk_metrics.csv
│   └── ...                         # Artefak evaluasi lain
│
└── webapp/
    ├── app.py                      # Route HTML + API JSON
    ├── model_service.py            # Loader artefak + inferensi
    ├── charts.py                   # Grafik SVG server-side
    ├── templates/                  # base, dashboard, evaluasi, tentang, error
    ├── static/                     # CSS, JS, favicon
    ├── tests/test_webapp.py        # 10 regression test
    ├── screenshots/                # Screenshot untuk dokumentasi
    ├── requirements.txt
    └── README.md
```

Dataset mentah **tidak disertakan** karena ukurannya sekitar 448 MB. Repositori sudah menyertakan
`data/processed/` dan `models/` sehingga dashboard dapat langsung dijalankan tanpa melatih ulang.

---

## Mulai Cepat untuk Pemula

### 0. Prasyarat

- **Python 3.10.x** (proyek diuji pada Python 3.10.11).
- **Git** untuk mengunduh repositori.
- Ruang disk sekitar **2–3 GB** untuk virtual environment dan PyTorch.
- Tidak perlu GPU. Model berjalan di CPU.

Cek versi Python:

```bash
python --version
```

Jika muncul Python 3.11/3.12 dan instalasi gagal, gunakan Python 3.10.

### 1. Clone repositori

```bash
git clone https://github.com/Iank-Syahputra/Prediction_emas_volatility.git
cd Prediction_emas_volatility
```

### 2. Buat virtual environment `myvenv`

**Windows PowerShell**

```powershell
python -m venv myvenv
.\myvenv\Scripts\Activate.ps1
```

Jika PowerShell menolak aktivasi:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\myvenv\Scripts\Activate.ps1
```

**Windows CMD**

```bat
python -m venv myvenv
myvenv\Scripts\activate.bat
```

**Linux / macOS**

```bash
python3 -m venv myvenv
source myvenv/bin/activate
```

Setelah aktif, prompt terminal biasanya diawali `(myvenv)`.

### 3. Install dependency

Upgrade pip terlebih dahulu:

```bash
python -m pip install --upgrade pip setuptools wheel
```

Untuk **Windows atau Linux CPU-only**, install PyTorch CPU lebih dulu agar tidak mengunduh
wheel CUDA yang besar:

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Untuk **macOS**, cukup:

```bash
pip install -r requirements.txt
```

Verifikasi instalasi:

```bash
python -c "import torch, flask, sklearn; print(torch.__version__, flask.__version__, sklearn.__version__)"
```

### 4. Jalankan dashboard

Dari **root proyek** (folder yang berisi `webapp/`):

```bash
python -m webapp.app
```

Buka <http://127.0.0.1:5000>.

Jika port 5000 sudah dipakai:

**Windows PowerShell**

```powershell
$env:PORT=5050
python -m webapp.app
```

**Linux / macOS**

```bash
PORT=5050 python -m webapp.app
```

Lalu buka <http://127.0.0.1:5050>.

### 5. Jalankan pengujian

```bash
python -m unittest discover -s webapp/tests -v
```

Hasil yang diharapkan: **10 test lulus**. Test utama memastikan prediksi web untuk
`2025-08-01` identik dengan prediksi LSTM di `models/test_predictions.csv`.

### 6. Buka notebook

Daftarkan environment `myvenv` sebagai kernel Jupyter:

```bash
python -m ipykernel install --user --name myvenv --display-name "Python (myvenv)"
jupyter lab
```

Buka `VolatilitasEmas.ipynb`, lalu pilih **Kernel → Change Kernel → Python (myvenv)**.
Notebook berisi seluruh Tahap 01–09 beserta output dan penjelasan.

> **Peringatan:** `Restart & Run All` akan **melatih ulang model** Stage 06 (seed 42) dan
> menimpa artefak di `models/`. Proses ini memakan beberapa menit di CPU. Jika hanya ingin
> membaca hasil, jangan jalankan ulang seluruh notebook.

---

## Cara Kerja Integrasi

Inti integrasi ada di satu file: **`webapp/model_service.py`**. File ini memuat artefak yang
sudah dikunci dan menyediakan fungsi prediksi. Flask tidak pernah melatih model.

```text
data/processed/xauusd_daily_modeling.csv
models/lstm_multioutput.pt
models/feature_scaler.joblib
models/target_scaler.joblib
models/model_config.json
models/risk_thresholds.csv
                │
                ▼
      VolatilityService
      ├── muat konfigurasi, scaler, checkpoint, ambang
      ├── filter baris feature_ready
      ├── ambil 30 baris terakhir dalam satu segment_id
      ├── scale fitur → LSTM → inverse target → clip
      └── bandingkan dengan q50/q80
                │
        ┌───────┴────────┐
        ▼                ▼
   HTML (Jinja2)     JSON API
```

### Kontrak inferensi

Satu prediksi dibentuk dengan aturan berikut:

1. Ambil baris dengan `feature_ready = True` dan 20 fitur lengkap.
2. Ambil tepat **30 baris terakhir** dalam **satu `segment_id`**. Sequence tidak boleh melintasi
   gap data yang tidak wajar.
3. Terapkan `feature_scaler` yang di-fit pada training.
4. Jalankan checkpoint LSTM dalam mode `eval()`.
5. Inverse-transform lima output dengan `target_scaler`, lalu clip pada nilai minimum nol.
6. Bandingkan setiap nilai dengan ambang q50/q80 training:

   - **Rendah**: nilai ≤ q50
   - **Sedang**: q50 < nilai ≤ q80
   - **Tinggi**: nilai > q80

### Mengapa evaluasi dan web memakai filter berbeda?

| Kebutuhan | Filter | Alasan |
|---|---|---|
| Evaluasi model | `model_ready` | Target aktual harus lengkap untuk menghitung error |
| Prediksi web | `feature_ready` | Target aktual tidak dibutuhkan, hanya fitur |

Karena itu web dapat memprediksi sampai **13 Januari 2026**, sedangkan evaluasi test berhenti pada
**1 Agustus 2025** ketika target H+30 mulai tidak tersedia.

### Tanggal yang tidak valid

Jika tanggal yang diminta belum memiliki 30 observasi siap fitur, sistem mundur ke endpoint valid
terdekat dan menampilkan tanggal as-of yang benar-benar dipakai. Contoh: meminta `2026-01-30`
akan disesuaikan ke `2026-01-13`. Respons API menyertakan `snapped: true` dan `requested_date`.

### Jika ingin mengganti model

1. Latih ulang melalui notebook Stage 06–08.
2. Pastikan urutan fitur dan target di `model_config.json` tidak berubah.
3. Ganti artefak di `models/`.
4. Restart `python -m webapp.app`.

Tidak ada perubahan kode web yang diperlukan selama kontrak artefak tetap sama.

### Jika ingin menambah halaman atau endpoint

- Tambahkan route baru di `webapp/app.py`.
- Panggil `VolatilityService` untuk semua perhitungan prediksi; jangan menghitung di template.
- Tambahkan template di `webapp/templates/` dan aset di `webapp/static/`.
- Untuk grafik, gunakan helper SVG di `webapp/charts.py`.

---

## API

| Method | Endpoint | Keterangan |
|---|---|---|
| GET | `/api/health` | Status model dan rentang data |
| GET | `/api/meta` | Konfigurasi model, horizon, ambang, tanggal |
| GET | `/api/predict?date=YYYY-MM-DD` | Prediksi lima horizon |
| POST | `/api/predict` | Body `{"date": "YYYY-MM-DD"}` |
| GET | `/api/history?days=240` | Serial realized volatility untuk grafik |
| GET | `/api/backtest?horizon=30` | Aktual vs prediksi LSTM pada test |
| GET | `/api/metrics` | Metrik evaluasi terstruktur |

Contoh:

```bash
curl "http://127.0.0.1:5000/api/predict?date=2025-08-01"
curl "http://127.0.0.1:5000/api/predict?date=2026-01-13"
curl -X POST "http://127.0.0.1:5000/api/predict" \
  -H "Content-Type: application/json" \
  -d '{"date": "2026-01-13"}'
```

**Windows PowerShell**

```powershell
Invoke-RestMethod "http://127.0.0.1:5000/api/predict?date=2025-08-01"
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:5000/api/predict" `
  -ContentType "application/json" -Body '{"date":"2026-01-13"}'
```

Contoh respons (dipotong):

```json
{
  "requested_date": "2026-01-13",
  "as_of_date": "2026-01-13",
  "snapped": false,
  "segment_id": 2,
  "split": "unused",
  "lookback": { "rows": 30, "start": "2025-12-01", "end": "2026-01-13" },
  "market": { "close": 4584.41, "vol_20_pct": 1.424, "volume": 425718 },
  "horizons": [
    {
      "horizon": 1,
      "value_pct": 0.9721,
      "risk_label": "Sedang",
      "q50_pct": 0.5577,
      "q80_pct": 1.2422
    }
  ],
  "summary": {
    "mean_estimate_pct": 1.1631,
    "highest_horizon": 14,
    "max_risk_label": "Sedang",
    "trend_label": "Meningkat"
  },
  "evaluation": {
    "label": "Di luar periode evaluasi",
    "outside_evaluation": true,
    "test_start": "2022-08-24",
    "test_end": "2025-08-01"
  }
}
```

Respons selalu memuat `evaluation` agar klien tahu apakah tanggal tersebut masih berada dalam
cakupan evaluasi atau tidak.

---

## Data dan Artefak

### Dataset mentah

Dataset mentah berukuran sekitar **448 MB** (11 file CSV, termasuk data intraday 1 menit yang
besar) dan **tidak disertakan** di repositori. Untuk menjalankan ulang notebook dari Tahap 02:

1. Unduh dataset dari [Kaggle](https://www.kaggle.com/datasets/novandraanugrah/xauusd-gold-price-historical-data-2004-2024).
2. Ekstrak sehingga terbentuk folder:
   `XAU_USD_Gold_Price_Historical_Data_(2004-2026)/`
   di root proyek.
3. Pastikan file utama `XAU_1d_data.csv` tersedia (5.531 baris, 11 Juni 2004 – 30 Januari 2026).

File utama yang dipakai untuk modeling hanya `XAU_1d_data.csv`. File timeframe lain dipakai
untuk audit konsistensi pada Tahap 02, bukan digabung secara vertikal.

### Apa yang masuk repositori?

| Disertakan | Tidak disertakan |
|---|---|
| Notebook, kode web, README, requirements, LICENSE | `myvenv/`, `.venv/`, `venv/` |
| `data/processed/` (sekitar 4 MB) | Dataset mentah (sekitar 448 MB) |
| `models/` (sekitar 0.4 MB) | `__pycache__/`, `.ipynb_checkpoints/`, cache pengujian |
| Screenshot dokumentasi | `.env`, log, file sementara |

Aturan tersebut sudah diterapkan di `.gitignore`. Tujuannya agar repositori tetap ringan dan
langsung dapat menjalankan dashboard, tanpa ikut membawa dataset intraday berukuran besar.

### Artefak yang disertakan

| Path | Fungsi |
|---|---|
| `data/processed/xauusd_daily_modeling.csv` | Tabel modeling siap pakai (fitur, target, split) |
| `models/lstm_multioutput.pt` | Checkpoint model Stage 06 |
| `models/feature_scaler.joblib` | Scaler fitur, di-fit pada training |
| `models/target_scaler.joblib` | Scaler target, di-fit pada training |
| `models/model_config.json` | Urutan fitur, target, lookback, arsitektur |
| `models/risk_thresholds.csv` | Ambang q50/q80 training |
| `models/test_predictions.csv` | Prediksi dan aktual test untuk verifikasi |
| `models/web_system.json` | Manifest integrasi dan hasil verifikasi web |

---

## Tahapan Proyek

| Tahap | Status | Ringkasan |
|---|---|---|
| 01 — Problem Definition | Selesai | Tujuan, target, horizon, metrik, batasan |
| 02 — Data Collection | Selesai | Audit 11 CSV, pemilihan `XAU_1d_data.csv` |
| 03 — Data Cleaning | Selesai | 5.531 observasi, split train/validation/test, purging |
| 04 — EDA | Selesai | Volatility clustering, fat tails, kandidat ambang |
| 05 — Feature Engineering | Selesai | 20 fitur, 5 target, tabel modeling |
| 06 — Model Development | Selesai | Multi-Output LSTM, seed 42, CPU |
| 07 — Model Evaluation | Selesai | Test sekali, MAE/RMSE, baseline, bootstrap |
| 08 — Risk Interpretation | Selesai | Kategori q50/q80, recall/precision/F1 |
| 09 — Web System Integration | Selesai | Flask, API, dashboard, 10 unit test |
| 10 — Documentation & Reporting | Berikutnya | Laporan akhir dan publikasi |

Split data:

| Split | Baris | Keterangan |
|---|---:|---|
| Train | 3.794 | 3.734 sequence |
| Validation | 789 | 760 sequence |
| Test | 821 | 759 sequence tereksekusi |
| Purged | 60 | Gap di antara split |

---

## Pengujian

```bash
python -m unittest discover -s webapp/tests -v
```

Test mencakup:

- health API dan pemuatan model,
- lima kartu horizon di dashboard,
- kecocokan prediksi web dengan Stage 07 (toleransi `1e-8`),
- perilaku tanggal setelah data terakhir (`2026-01-30` → `2026-01-13`),
- penolakan tanggal di luar rentang,
- halaman evaluasi dan metodologi,
- API metrik, backtest, riwayat, dan POST prediksi.

Verifikasi integrasi terakhir:

| Pemeriksaan | Hasil |
|---|---|
| Prediksi web vs Stage 07 | selisih maksimum `6.69e-10` |
| Smoke test notebook | 13 / 13 lulus |
| Unit test | 10 / 10 lulus |
| Backtest H+30 | 759 observasi |
| Prediksi terbaru | `2026-01-13`, di luar evaluasi |

---

## Batasan

1. **Bukan arah harga.** Nilai tinggi berarti fluktuasi diperkirakan besar, bukan harga akan
   naik atau turun.
2. **Bukan probabilitas kerugian.** Kategori Tinggi tidak menyatakan peluang rugi tertentu.
3. **Bukan sinyal trading.** Tidak ada rekomendasi beli, jual, atau ukuran posisi.
4. **High-risk recall rendah.** H+1 hanya menangkap sekitar 7.8% periode berisiko tinggi.
5. **Di luar cakupan evaluasi.** Prediksi setelah 1 Agustus 2025 belum diuji dengan ground truth.
6. **Regime shift.** Performa dapat berubah jika karakter pasar berbeda dari periode training/test.
7. **Dashboard penelitian.** Belum ada autentikasi, database, atau pemantauan model produksi.

---

## Troubleshooting

| Masalah | Solusi |
|---|---|
| `python` tidak dikenali | Install Python 3.10 dan pastikan opsi *Add Python to PATH* dicentang |
| Aktivasi PowerShell diblokir | Jalankan `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| `ModuleNotFoundError: webapp` | Jalankan perintah dari root proyek, bukan dari dalam `webapp/` |
| Port 5000 dipakai | Set `PORT=5050` sebelum menjalankan aplikasi |
| Instalasi torch lambat | Wheel CPU sekitar 200 MB; gunakan `--index-url https://download.pytorch.org/whl/cpu` |
| Notebook gagal di Tahap 02 | Dataset mentah belum ada; letakkan folder dataset di root proyek |
| `FileNotFoundError` artefak model | Pastikan folder `models/` dan `data/processed/` ikut terunduh |
| Grafik tidak muncul | Grafik adalah SVG server-side; pastikan halaman diakses lewat Flask, bukan file HTML langsung |

---

## Kontribusi

Kontribusi terbuka untuk perbaikan dokumentasi, pengujian, tampilan, atau analisis.

1. Fork repositori.
2. Buat branch: `git checkout -b fitur/nama-perbaikan`.
3. Lakukan perubahan dan jalankan test.
4. Commit dengan pesan yang jelas.
5. Buka Pull Request.

Untuk perubahan model, sertakan alasan metodologis dan pastikan test tidak dipakai untuk tuning.

---

## Lisensi

Kode pada repositori ini dilisensikan di bawah **MIT License** — lihat [LICENSE](LICENSE).

Dataset mentah berasal dari Kaggle dan **tidak** dicakup oleh lisensi MIT. Penggunaan ulang
dataset harus mengikuti ketentuan dari pemilik dataset asli.

---

## Ucapan Terima Kasih

- Dataset: [novandraanugrah — XAUUSD Gold Price Historical Data](https://www.kaggle.com/datasets/novandraanugrah/xauusd-gold-price-historical-data-2004-2024)
- PyTorch, scikit-learn, pandas, NumPy, Matplotlib
- Flask dan Jinja2

---

**Proyek MBKM — Prediksi Volatilitas Harga Emas Global**
