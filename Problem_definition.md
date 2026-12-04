# 01. PROBLEM DEFINITION
## Sistem Prediksi Volatilitas Harga Emas Global Berbasis Deep Learning (LSTM) sebagai Deteksi Dini Risiko Investasi

---

## 1. Project Overview

### 1.1. Identitas Project

| Komponen | Deskripsi |
|---|---|
| Nama Project | Sistem Prediksi Volatilitas Harga Emas Global Berbasis Deep Learning (LSTM) sebagai Deteksi Dini Risiko Investasi |
| Domain | Artificial Intelligence / Financial Technology |
| Bidang | Time Series Forecasting |
| Objek Penelitian | Harga Emas Global (XAU/USD) |
| Sumber Dataset | [Kaggle - XAUUSD Gold Price Historical Data 2004–2024](https://www.kaggle.com/datasets/novandraanugrah/xauusd-gold-price-historical-data-2004-2024) |
| Pendekatan Machine Learning | Supervised Learning |
| Jenis Permasalahan | Regression |
| Algoritma Utama | Long Short-Term Memory (LSTM) |
| Arsitektur Model | Multi-Output LSTM |
| Timeframe Utama | Daily (1D) |

### 1.2. Project Description

Project ini bertujuan mengembangkan sistem prediksi volatilitas harga emas global (XAU/USD) menggunakan pendekatan Deep Learning dengan arsitektur Multi-Output Long Short-Term Memory (LSTM).

Sistem dirancang untuk mempelajari pola temporal dari data historis pergerakan harga emas dan menghasilkan estimasi volatilitas pada beberapa horizon waktu mendatang secara bersamaan.

Hasil prediksi tidak hanya disajikan dalam bentuk nilai numerik, tetapi juga diinterpretasikan menjadi kategori tingkat risiko volatilitas, yaitu rendah, sedang, dan tinggi.

Dengan demikian, sistem diharapkan dapat memberikan informasi mengenai potensi peningkatan volatilitas harga emas sebagai bentuk deteksi dini risiko investasi.

---

## 2. Problem Background

Emas merupakan salah satu instrumen investasi yang memiliki dinamika pergerakan harga yang dipengaruhi oleh berbagai faktor ekonomi dan kondisi pasar global.

Pergerakan harga emas tidak selalu berlangsung dalam kondisi stabil. Pada periode tertentu, harga dapat mengalami fluktuasi relatif kecil, sedangkan pada periode lainnya dapat mengalami perubahan yang signifikan dalam waktu singkat.

Kondisi tersebut menyebabkan investor menghadapi ketidakpastian terhadap tingkat risiko pergerakan harga emas pada masa mendatang.

Salah satu indikator yang dapat digunakan untuk menggambarkan ketidakpastian tersebut adalah volatilitas.

Volatilitas menggambarkan besarnya fluktuasi harga dalam suatu periode. Semakin tinggi volatilitas, semakin besar perubahan harga yang terjadi sehingga kondisi pasar perlu mendapatkan perhatian lebih dari investor.

Namun, pengukuran volatilitas berdasarkan data historis hanya memberikan gambaran mengenai kondisi yang telah terjadi. Untuk mendukung deteksi dini risiko investasi, diperlukan pendekatan yang mampu memperkirakan tingkat volatilitas pada periode mendatang.

Perkembangan Deep Learning, khususnya arsitektur Long Short-Term Memory (LSTM), memberikan pendekatan untuk mempelajari pola temporal dari data time series.

Berdasarkan permasalahan tersebut, penelitian ini diarahkan untuk mengembangkan sistem prediksi volatilitas harga emas global menggunakan Multi-Output LSTM dengan memanfaatkan data historis XAU/USD.

Sistem dirancang untuk menghasilkan estimasi volatilitas dalam beberapa horizon waktu sekaligus, sehingga hasil prediksi dapat digunakan sebagai informasi pendukung dalam mengidentifikasi potensi peningkatan risiko investasi.

---

## 3. Problem Statement

### 3.1. Main Problem

Permasalahan utama yang ingin diselesaikan dalam penelitian ini adalah:

> Bagaimana mengembangkan sistem berbasis Deep Learning menggunakan arsitektur Multi-Output LSTM yang mampu mempelajari pola historis pergerakan harga emas global (XAU/USD) untuk memprediksi tingkat volatilitas pada beberapa horizon waktu mendatang serta menginterpretasikan hasil prediksi tersebut menjadi informasi tingkat risiko sebagai bentuk deteksi dini risiko investasi?

### 3.2. Identifikasi Permasalahan

Berdasarkan permasalahan utama tersebut, terdapat beberapa persoalan yang perlu diselesaikan:

1. Bagaimana merepresentasikan volatilitas harga emas berdasarkan data historis agar dapat digunakan sebagai target prediksi?
2. Bagaimana membangun model Multi-Output LSTM untuk menghasilkan prediksi volatilitas dalam beberapa horizon waktu?
3. Bagaimana mengevaluasi hasil prediksi volatilitas pada setiap horizon waktu?
4. Bagaimana menginterpretasikan hasil prediksi volatilitas menjadi kategori tingkat risiko yang informatif bagi pengguna?

---

## 4. Research Objectives

### 4.1. General Objective

Mengembangkan sistem prediksi volatilitas harga emas global berbasis Multi-Output LSTM yang mampu memperkirakan tingkat volatilitas dalam beberapa horizon waktu mendatang sebagai informasi pendukung deteksi dini risiko investasi.

### 4.2. Specific Objectives

1. Menganalisis karakteristik historis pergerakan harga emas global berdasarkan data XAU/USD.
2. Membentuk target prediksi volatilitas menggunakan pendekatan Dailyized Forward Realized Volatility.
3. Mengembangkan model Multi-Output LSTM untuk memprediksi volatilitas pada beberapa horizon waktu.
4. Mengevaluasi performa prediksi model pada setiap horizon menggunakan metrik evaluasi regresi.
5. Mengembangkan interpretasi hasil prediksi menjadi kategori tingkat risiko volatilitas.
6. Menyajikan hasil prediksi dalam sistem yang memungkinkan pengguna melihat berbagai horizon maupun memilih horizon tertentu untuk dianalisis.

---

## 5. Research Questions

Penelitian ini diarahkan untuk menjawab pertanyaan berikut:

1. Bagaimana karakteristik volatilitas historis harga emas global berdasarkan data XAU/USD?
2. Bagaimana penerapan Multi-Output LSTM dalam memprediksi volatilitas harga emas untuk horizon 1, 5, 7, 14, dan 30 hari perdagangan?
3. Seberapa baik kemampuan model dalam memperkirakan volatilitas pada setiap horizon berdasarkan hasil evaluasi?
4. Bagaimana hasil estimasi volatilitas dapat diterjemahkan menjadi kategori risiko yang informatif bagi pengguna?

---

## 6. Scope and Limitations

Bagian ini menentukan batasan penelitian agar proses pengembangan model tetap berfokus pada permasalahan yang telah ditetapkan.

### 6.1. Research Scope

| Aspek | Ruang Lingkup |
|---|---|
| Objek penelitian | Harga emas global XAU/USD |
| Sumber data | Dataset Kaggle yang telah ditentukan |
| Timeframe utama | Daily (1D) |
| Jenis data | Time Series |
| Struktur data awal | OHLCV |
| Pendekatan pembelajaran | Supervised Learning |
| Jenis permasalahan | Regression |
| Algoritma | LSTM |
| Arsitektur | Multi-Output LSTM |
| Target prediksi | Dailyized Forward Realized Volatility |
| Forecasting horizon | 1, 5, 7, 14, dan 30 hari perdagangan |
| Input model | Data historis harga dan fitur turunannya yang relevan |
| Output utama | Nilai prediksi volatilitas |
| Output interpretasi | Kategori risiko rendah, sedang, dan tinggi |
| Evaluasi regresi | MAE dan RMSE |
| Evaluasi interpretasi risiko | Accuracy, Precision, Recall, dan F1-score |

### 6.2. Research Limitations

Penelitian ini memiliki beberapa batasan:

1. Penelitian berfokus pada prediksi volatilitas harga emas, bukan prediksi arah kenaikan atau penurunan harga.
2. Penelitian menggunakan data historis XAU/USD sebagai sumber informasi utama.
3. Timeframe utama yang digunakan adalah Daily (1D).
4. Model utama yang dikembangkan adalah Multi-Output LSTM.
5. Penelitian tidak bertujuan menghasilkan rekomendasi transaksi buy, sell, atau hold.
6. Kategori risiko merupakan interpretasi berdasarkan tingkat volatilitas, bukan probabilitas kerugian investasi.
7. Faktor eksternal seperti suku bunga, inflasi, nilai tukar, dan geopolitik belum termasuk dalam ruang lingkup input awal penelitian.
8. Penggunaan seluruh horizon prediksi bergantung pada ketersediaan dan kualitas observasi dataset.
9. Model hanya menggunakan informasi yang tersedia sampai waktu prediksi. Informasi masa depan hanya digunakan untuk pembentukan target dan evaluasi.

---

## 7. Target Variable Definition

Bagian ini mendefinisikan target yang akan dipelajari oleh model dalam proses Supervised Learning.

### 7.1. Konsep Forward Volatility

Penelitian ini menggunakan pendekatan Forward Realized Volatility, yaitu pengukuran volatilitas berdasarkan return harga yang benar-benar terjadi pada periode mendatang.

Berbeda dengan Historical Volatility yang mengukur fluktuasi pada periode sebelumnya, Forward Realized Volatility digunakan sebagai target untuk mempelajari dan memprediksi tingkat fluktuasi yang akan terjadi setelah waktu observasi.

Dengan demikian:

- Input model berasal dari data historis.
- Target model berasal dari volatilitas pada periode mendatang.
- Evaluasi dilakukan dengan membandingkan nilai prediksi dengan nilai volatilitas aktual.

### 7.2. Log Return Calculation

Langkah pertama adalah menghitung log return berdasarkan harga penutupan emas.

Rumus:

\[
r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)
\]

Keterangan:

- \(r_t\): log return pada waktu \(t\).
- \(P_t\): harga penutupan pada waktu \(t\).
- \(P_{t-1}\): harga penutupan pada waktu sebelumnya.
- \(\ln\): logaritma natural.

Log return digunakan untuk merepresentasikan perubahan harga secara relatif.

### 7.3. Dailyized Forward Realized Volatility

Target utama penelitian adalah Dailyized Forward Realized Volatility.

Rumus:

\[
Y_{t,h} =
\sqrt{
\frac{1}{h}
\sum_{i=1}^{h}r_{t+i}^{2}
}
\]

Keterangan:

- \(Y_{t,h}\): target volatilitas untuk horizon \(h\).
- \(h\): jumlah hari perdagangan mendatang.
- \(r_{t+i}\): log return aktual pada periode mendatang.
- \(t\): waktu observasi atau titik awal prediksi.

Target dibentuk untuk beberapa horizon:

\[
h \in \{1,5,7,14,30\}
\]

Sehingga setiap observasi memiliki lima target volatilitas.

### 7.4. Alasan Penggunaan Dailyized Volatility

Penggunaan Dailyized Forward Realized Volatility bertujuan menghasilkan estimasi rata-rata besarnya fluktuasi harian selama horizon yang dipilih.

Hal ini penting karena volatilitas kumulatif secara alami cenderung meningkat ketika periode pengamatan semakin panjang.

Dengan melakukan pembagian terhadap panjang horizon, hasil pengukuran menjadi lebih mudah dibandingkan antarperiode.

Nilai target dapat dikalikan 100 untuk ditampilkan dalam bentuk persentase.

### 7.5. Multi-Horizon Target Representation

Target model direpresentasikan dalam bentuk vektor:

\[
Y_t =
[
Y_{t,1},
Y_{t,5},
Y_{t,7},
Y_{t,14},
Y_{t,30}
]
\]

Dengan demikian, satu observasi input akan memiliki lima target volatilitas yang berbeda.

Catatan metodologis:

Ukuran ini merupakan estimasi volatilitas berbasis RMS return harian selama horizon mendatang. Pengukuran tersebut bukan realized volatility intraday berbasis data berfrekuensi tinggi.

---

## 8. Proposed Model Architecture

### 8.1. Multi-Output LSTM

Arsitektur utama yang digunakan adalah Multi-Output Long Short-Term Memory (LSTM).

LSTM merupakan jenis Recurrent Neural Network (RNN) yang dirancang untuk mempelajari dependensi temporal pada data berurutan.

Dalam penelitian ini, LSTM digunakan untuk mempelajari pola historis pergerakan harga emas dan menghasilkan beberapa estimasi volatilitas dalam satu proses prediksi.

### 8.2. Proposed Architecture Flow

```text
Historical Input Sequence
          |
          v
     LSTM Layer
          |
          v
 Shared Dense Representation
          |
          v
    Output Layer
          |
    +-----+-----+-----+------+------+
    |     |     |     |      |      |
    v     v     v     v      v
   H+1   H+5   H+7   H+14   H+30
    |     |     |     |      |
    +-----+-----+-----+------+
          |
          v
  Volatility Predictions
          |
          v
    Risk Interpretation
          |
          v
   Low / Medium / High
```

### 8.3. Model Input

Input model direncanakan berasal dari:

- Open
- High
- Low
- Close
- Volume
- Log Return
- Fitur turunan lain yang relevan setelah proses analisis data.

Pemilihan fitur final akan dilakukan pada tahapan Data Preparation dan Feature Engineering.

### 8.4. Model Output

Model menghasilkan lima nilai prediksi volatilitas:

| Output | Forecasting Horizon |
|---|---|
| Output 1 | 1 hari perdagangan |
| Output 2 | 5 hari perdagangan |
| Output 3 | 7 hari perdagangan |
| Output 4 | 14 hari perdagangan |
| Output 5 | 30 hari perdagangan |

Seluruh output dihasilkan secara bersamaan melalui satu model Multi-Output LSTM.

### 8.5. Arsitektur dan Hyperparameter

Konfigurasi teknis berikut belum ditetapkan:

- Jumlah LSTM layer.
- Jumlah neuron atau hidden units.
- Lookback window.
- Dropout.
- Optimizer.
- Learning rate.
- Batch size.
- Epoch.
- Loss function.

Seluruh konfigurasi tersebut akan ditentukan melalui eksperimen pada tahapan Model Development.

---

## 9. Risk Interpretation

### 9.1. Konsep Interpretasi Risiko

Selain menghasilkan estimasi numerik, sistem akan menginterpretasikan hasil prediksi volatilitas menjadi tiga kategori:

1. Low Volatility.
2. Medium Volatility.
3. High Volatility.

Interpretasi ini bertujuan membantu pengguna memahami kondisi volatilitas yang diperkirakan oleh model.

### 9.2. Penentuan Threshold

Kategori risiko tidak ditentukan menggunakan angka secara sembarangan.

Ambang batas akan ditentukan berdasarkan distribusi nilai volatilitas pada data training.

Salah satu pendekatan yang dapat dipertimbangkan adalah metode kuantil.

Contoh rancangan:

| Kategori | Kriteria Ilustratif |
|---|---|
| Low | Di bawah kuantil 50 |
| Medium | Kuantil 50 sampai kuantil 80 |
| High | Di atas kuantil 80 |

Threshold final akan ditentukan berdasarkan analisis distribusi data.

Penentuan threshold dapat dilakukan secara terpisah untuk setiap horizon apabila karakteristik distribusi targetnya berbeda.

### 9.3. Tujuan Interpretasi

Interpretasi risiko diharapkan dapat membantu pengguna:

- Mengidentifikasi potensi peningkatan volatilitas.
- Mengetahui estimasi tingkat fluktuasi harga pada periode mendatang.
- Membandingkan kondisi volatilitas antarhorizon.
- Memperoleh informasi pendukung dalam analisis risiko investasi.

Kategori risiko tidak merepresentasikan probabilitas kerugian investasi dan tidak secara langsung menjadi rekomendasi transaksi.

---

## 10. Model Evaluation Criteria

Evaluasi dilakukan untuk mengukur kemampuan model dalam memprediksi volatilitas dan ketepatan interpretasi kategori risiko.

### 10.1. Regression Evaluation

Metrik utama yang digunakan:

**Mean Absolute Error (MAE)**

Mengukur rata-rata kesalahan absolut antara nilai prediksi dan nilai aktual.

\[
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

**Root Mean Squared Error (RMSE)**

Mengukur akar dari rata-rata kuadrat kesalahan prediksi.

\[
RMSE =
\sqrt{
\frac{1}{n}
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
}
\]

Evaluasi dilakukan secara terpisah untuk setiap horizon.

### 10.2. Risk Classification Evaluation

Untuk mengevaluasi interpretasi kategori risiko, digunakan:

- Accuracy.
- Precision.
- Recall.
- F1-score.

Perhatian khusus diberikan kepada Recall pada kategori High Risk karena sistem diharapkan mampu mengidentifikasi kondisi volatilitas tinggi.

### 10.3. Temporal Validation Considerations

Proses evaluasi wajib memperhatikan karakteristik data time series.

Beberapa ketentuan yang harus diterapkan:

1. Pembagian training, validation, dan testing mengikuti urutan waktu.
2. Informasi masa depan tidak boleh masuk ke input model.
3. Proses normalisasi harus menggunakan parameter yang dipelajari dari data training.
4. Overlapping target antarhorizon harus diperhatikan.
5. Pemisahan dataset perlu menggunakan gap atau purging yang sesuai dengan horizon maksimum agar periode target tidak bocor antarpartisi.

---

## 11. Expected System Output

Sistem yang dikembangkan diharapkan menghasilkan dua bentuk informasi utama.

### 11.1. Quantitative Volatility Forecasting

Sistem menghasilkan estimasi volatilitas untuk setiap horizon:

| Horizon | Output |
|---|---|
| H+1 | Prediksi volatilitas 1 hari |
| H+5 | Prediksi volatilitas 5 hari |
| H+7 | Prediksi volatilitas 7 hari |
| H+14 | Prediksi volatilitas 14 hari |
| H+30 | Prediksi volatilitas 30 hari |

### 11.2. Risk-Level Interpretation

Nilai prediksi kemudian diterjemahkan menjadi kategori risiko.

Contoh ilustrasi:

| Horizon | Prediksi Volatilitas | Kategori |
|---|---:|---|
| H+1 | 0,45% | Rendah |
| H+5 | 0,82% | Sedang |
| H+7 | 0,95% | Sedang |
| H+14 | 1,25% | Tinggi |
| H+30 | 1,65% | Tinggi |

Angka di atas hanya ilustrasi tampilan, bukan hasil prediksi aktual.

### 11.3. Flexible Horizon Analysis

Sistem dirancang memiliki dua kemampuan:

1. Simultaneous Multi-Horizon Forecasting: menghasilkan seluruh estimasi volatilitas dalam satu proses prediksi.
2. Flexible Horizon Analysis: memungkinkan pengguna memilih salah satu horizon untuk melihat hasil analisis secara lebih terfokus.

---

## 12. Expected Outcomes

Hasil akhir yang diharapkan dari penelitian ini meliputi:

1. Tersedianya model Multi-Output LSTM untuk prediksi volatilitas harga emas global.
2. Tersedianya estimasi volatilitas untuk beberapa horizon waktu mendatang.
3. Tersedianya mekanisme interpretasi volatilitas menjadi kategori tingkat risiko.
4. Tersedianya sistem yang menampilkan informasi prediksi dan analisis risiko secara informatif.
5. Diperolehnya hasil evaluasi empiris mengenai kemampuan model dalam memprediksi volatilitas.
6. Tersedianya informasi pendukung bagi pengguna dalam mengantisipasi potensi peningkatan risiko volatilitas harga emas.

---

## 13. Final Project Decisions

Berikut merupakan keputusan konseptual dan metodologis yang telah disepakati selama tahap Problem Definition.

| No. | Komponen | Keputusan Final |
|---|---|---|
| 1 | Objek penelitian | XAU/USD |
| 2 | Timeframe | Daily (1D) |
| 3 | Pendekatan ML | Supervised Learning |
| 4 | Jenis task | Regression |
| 5 | Algoritma | LSTM |
| 6 | Arsitektur | Multi-Output LSTM |
| 7 | Target volatilitas | Dailyized Forward Realized Volatility |
| 8 | Forecasting strategy | Multi-Horizon Forecasting |
| 9 | Horizon | 1, 5, 7, 14, 30 hari perdagangan |
| 10 | Fokus sistem | Prediksi dan interpretasi risiko |
| 11 | Evaluasi regresi | MAE dan RMSE |
| 12 | Evaluasi risiko | Accuracy, Precision, Recall, F1-score |
| 13 | Output | Estimasi volatilitas dan kategori risiko |

### 13.1. Decisions Deferred to Subsequent Stages

Beberapa keputusan teknis sengaja belum ditentukan karena membutuhkan pemeriksaan dataset terlebih dahulu.

| Komponen | Status |
|---|---|
| Jumlah observasi aktual | Menunggu Data Collection |
| Rentang tanggal aktual | Menunggu Data Collection |
| Kualitas data OHLCV | Menunggu Data Collection |
| Lookback window | Menunggu eksperimen |
| Feature selection | Menunggu EDA dan Feature Engineering |
| Missing value treatment | Menunggu Data Preparation |
| Outlier treatment | Menunggu EDA |
| Data splitting strategy | Menunggu Data Preparation |
| Model hyperparameters | Menunggu Model Development |
| Risk threshold | Menunggu analisis distribusi target |

---

## 14. Transition to Next ML Lifecycle Stage

Setelah Problem Definition ditetapkan, pengembangan project akan dilanjutkan menuju tahap berikutnya:

# 02. DATA COLLECTION

Tahap Data Collection akan difokuskan pada proses identifikasi dan pemeriksaan dataset XAU/USD yang bersumber dari Kaggle.

Aktivitas yang akan dilakukan:

1. Mengidentifikasi seluruh file yang tersedia pada dataset.
2. Memahami struktur dan atribut setiap file.
3. Mengidentifikasi rentang tanggal dan jumlah observasi.
4. Memeriksa ketersediaan timeframe Daily.
5. Melakukan pemeriksaan awal terhadap kelengkapan dan kontinuitas data.
6. Menentukan file yang akan digunakan sebagai sumber utama penelitian.
7. Mendokumentasikan hasil pengumpulan data.

**Prinsip pelaksanaan:**

Tidak melakukan preprocessing, feature engineering, maupun pelatihan model sebelum proses identifikasi dan audit awal dataset selesai dilakukan.

---

## 15. Closing Statement

Tahap Problem Definition menetapkan bahwa penelitian ini berfokus pada pengembangan sistem prediksi volatilitas harga emas global menggunakan arsitektur Multi-Output LSTM.

Dengan menggunakan pendekatan Dailyized Forward Realized Volatility, sistem diarahkan untuk memperkirakan tingkat volatilitas pada beberapa horizon waktu mendatang, yaitu 1, 5, 7, 14, dan 30 hari perdagangan.

Hasil prediksi akan diinterpretasikan menjadi kategori tingkat risiko untuk memberikan informasi pendukung dalam mengidentifikasi potensi peningkatan volatilitas harga emas.

Dokumen ini menjadi landasan konseptual dan metodologis bagi seluruh tahapan pengembangan berikutnya dalam Machine Learning Lifecycle.

**Status: PROBLEM DEFINITION COMPLETED**

**Next Stage: DATA COLLECTION**
