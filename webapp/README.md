# Web System — Volatilitas Emas

Sistem web untuk menampilkan estimasi lima horizon volatilitas XAU/USD dari model
Multi-Output LSTM yang sudah dievaluasi pada Stage 06–08.

> Setup environment, pembuatan `myvenv`, dan panduan untuk pemula tersedia di
> [README utama](../README.md).

## Prinsip

1. **Tidak ada retraining di web.** Aplikasi memuat checkpoint `models/lstm_multioutput.pt`.
2. **Tidak ada tuning dari test.** Scaler, model, dan ambang q50/q80 adalah artefak training.
3. **Inferensi mengikuti kontrak Stage 07.** Sequence 30 baris per segmen, scaling training,
   inverse-transform target, lalu clip pada nol.
4. **Nilai numerik adalah output utama.** Kategori risiko hanya interpretasi ordinal.
5. **Tanggal yang tidak valid disesuaikan secara eksplisit.** Sistem mundur ke endpoint
   sequence terdekat dan menampilkan tanggal yang benar-benar dipakai.

## Menjalankan

Dari root proyek:

```bash
python -m webapp.app
```

Buka `http://127.0.0.1:5000`. Port dapat diubah:

```bash
set PORT=5050
python -m webapp.app
```

## Halaman

| Route | Isi |
|---|---|
| `/` | Dashboard prediksi, kartu lima horizon, konteks pasar, grafik |
| `/evaluasi` | Metrik test, perbandingan baseline, kategori risiko, grafik aktual vs prediksi |
| `/tentang` | Metodologi, arsitektur, ambang, batasan, dokumentasi API |

## API

| Method | Endpoint | Keterangan |
|---|---|---|
| GET | `/api/health` | Status model dan rentang data |
| GET | `/api/meta` | Konfigurasi model, horizon, ambang, rentang tanggal |
| GET | `/api/predict?date=YYYY-MM-DD` | Prediksi lima horizon untuk tanggal |
| POST | `/api/predict` | Body `{"date": "YYYY-MM-DD"}` |
| GET | `/api/history?days=240` | Serial realized volatility untuk grafik |
| GET | `/api/backtest?horizon=30` | Aktual vs prediksi LSTM pada test |
| GET | `/api/metrics` | Metrik evaluasi dari artefak Stage 07–08 |

Contoh:

```bash
curl "http://127.0.0.1:5000/api/predict?date=2025-08-01"
```

Respons memuat `as_of_date`, `snapped`, `market`, lima item `horizons`, `summary`,
`evaluation`, dan `limitations`.

## Struktur

```text
webapp/
├── app.py                  # Flask routes, filter, error handling
├── model_service.py        # Loader artefak + inferensi + kategori risiko
├── charts.py               # SVG chart server-side
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── evaluation.html
│   ├── about.html
│   └── error.html
├── static/
│   ├── style.css
│   ├── app.js
│   └── favicon.svg
├── tests/
│   └── test_webapp.py
└── screenshots/
    ├── dashboard.png
    ├── evaluation.png
    └── about.png
```

## Pengujian

```bash
python -m unittest discover -s webapp/tests -v
```

Tes utama memverifikasi bahwa prediksi web untuk `2025-08-01` sama dengan prediksi
LSTM yang tersimpan di `models/test_predictions.csv` (toleransi `1e-8`), lima kartu
horizon tampil, tanggal setelah data terakhir mundur ke `2026-01-13`, dan API
mengembalikan error `400` untuk tanggal di luar rentang.

## Batasan

- Prediksi setelah `2025-08-01` berada di luar cakupan evaluasi test.
- Recall kategori Tinggi rendah, terutama H+1.
- Kategori bukan probabilitas kerugian dan bukan sinyal trading.
- Aplikasi ini adalah dashboard penelitian, bukan sistem produksi dengan autentikasi,
  database, atau pemantauan model.
