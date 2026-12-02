# Implementasi Convolutional Autoencoder untuk Estimasi Tekanan Darah Berbasis Sinyal Photoplethysmogram Menggunakan Sensor MAX30102

Kode program skripsi S1, Fakultas Ilmu Komputer, Universitas Brawijaya. Repositori ini berisi bagian **estimasi tekanan darah (SBP/DBP)**:

- seleksi data latih MIMIC II;
- pelatihan model *Convolutional Autoencoder* (CAE);
- konversi model ke TensorFlow Lite;
- modul firmware ESP32-S3;
- skrip analisis hasil pengujian.

Metode mengacu pada Ali, N.F., Hussein, M., Awwad, F. dan Atef, M., 2023. *Convolutional autoencoder for real-time PPG based blood pressure monitoring using TinyML*. 2023 International Conference on Microelectronics (ICM). doi:10.1109/ICM60448.2023.10378901.

## Struktur

| Folder | Isi |
| --- | --- |
| `MIMIC2_40subjek/` | Seleksi 40 subjek MIMIC II Waveform Database (16 normotensi, 16 hipertensi, 8 hipotensi; 2 menit PPG + ABP, 125 Hz) dan daftar record terpilih (`subjects_40.csv`) |
| `CAE_experiment/` | Pra-pemrosesan dan ekstraksi fitur, pelatihan CAE, evaluasi, konversi TFLite, ekspor ke header C |
| `firmware/bp_cae/` | Modul estimasi tekanan darah untuk ESP32-S3 + MAX30102 (Arduino, TensorFlow Lite Micro) |
| `analisis/` | Perhitungan tabel pengujian rumusan masalah 1-3 dan tampilan Serial Plotter dari log |

### CAE_experiment

| Skrip | Isi |
| --- | --- |
| `01_preprocess_features.py` | Filter Butterworth orde 2 (LPF 6 Hz, HPF 0,5 Hz, dua arah), normalisasi min-max, deteksi puncak adaptif, 4 fitur per denyut (HR, SV, PW, PVI), label SBP/DBP dari ABP |
| `02_train_cae.py` | Matriks 8×4, split acak 80/20, pelatihan CAE dan CNN pembanding (200 epoch, lr 0,007, batch 32) |
| `03_repeat_seeds.py` | Protokol yang sama dengan 5 seed |
| `04_subjectwise_cv.py` | Evaluasi tambahan: 5-fold per subjek (subjek uji tidak ikut data latih) |
| `05_convert_tflite.py` | Konversi Keras ke TFLite (float32 dan int8) |
| `06_sensitivity.py` | Uji sensitivitas asumsi yang tidak dijelaskan paper |
| `08_export_esp32.py` | Ekspor model, Z-score, koefisien filter, dan data uji mandiri ke header C |
| `09_train_device_model.py` | Pelatihan ulang model versi alat (fitur per jendela 30 detik) |
| `10_device_fs_compare.py` | Perbandingan frekuensi sampling 50/100/125 Hz |

### firmware/bp_cae

| File | Isi |
| --- | --- |
| `bp_cae.h` | Alur estimasi pada jendela IR 30 detik, 100 Hz. Tahapannya: <br>1. IR dibalik dan 2 detik awal dibuang. <br>2. Filter dua arah dan normalisasi min-max. <br>3. Deteksi puncak dan lembah. <br>4. Fitur HR, SV, PW, PVI. <br>5. Matriks 8×4 dan Z-score. <br>6. Inferensi CAE. <br>7. SBP/DBP akhir = rata-rata 5 prediksi terakhir. |
| `bp_cae_config.h` | Parameter, koefisien filter, dan Z-score fitur |
| `cae_bp_model.h` | Model CAE (TFLite float32) sebagai array C |
| `bp_selftest.h` | Uji mandiri pipeline dengan data MIMIC II |

Modul ini dipanggil dari program utama alat, yang juga menjalankan pengukuran HR/SpO2 dan laju pernapasan milik anggota tim lain (tidak disertakan). Dependensi Arduino: core esp32 2.0.17, TensorFlowLite_ESP32 1.0.0, SparkFun MAX3010x 1.1.2. Board ESP32-S3 dengan PSRAM OPI.

### analisis

| Skrip | Isi |
| --- | --- |
| `hitung_tabel_rm.py` | Tabel pengujian RM 1 (NN interval vs HR sistem), RM 2 (HR sistem vs pulse oximeter), RM 3 (SBP/DBP sistem vs tensimeter digital): error, MAPE, akurasi, MAE, ME ± SD, kriteria BHS |
| `serial_plotter_dari_log.py` | Menampilkan ulang sinyal PPG, NN interval, dan puncak dari log Serial seperti Serial Plotter Arduino |

## Menjalankan

```bash
pip install numpy scipy pandas scikit-learn matplotlib tensorflow requests

# 1. Unduh ulang data 40 subjek dari PhysioNet (folder data/ tidak disertakan)
cd MIMIC2_40subjek
python 01_scan_records.py
python 02_download_select.py

# 2. Ekstraksi fitur, pelatihan, konversi
cd ../CAE_experiment
python 01_preprocess_features.py
python 02_train_cae.py
python 05_convert_tflite.py
```

## Data yang tidak disertakan

- Sinyal MIMIC II tidak disertakan, karena dapat diunduh ulang dari PhysioNet dengan skrip di `MIMIC2_40subjek/`.
- Log pengujian alat pada subjek manusia tidak disertakan untuk menjaga privasi subjek. Skrip di `analisis/` membutuhkan log tersebut sebagai masukan.
