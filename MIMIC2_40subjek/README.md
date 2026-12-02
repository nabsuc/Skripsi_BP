# Dataset MIMIC II — 40 subjek (replikasi Ali et al., ICM 2023)

Sumber: **MIMIC II Waveform Database v3.2**, PhysioNet (arsip, akses terbuka)
https://archive.physionet.org/physiobank/database/mimic2wdb/

Paper acuan hanya menyebut "Physionet's MIMIC II, 40 individuals, Normotension 40%,
Hypertension 40%, Hypotension 20%, two-minute PPG and ABP" tanpa daftar record,
jadi subjek dipilih ulang dengan prosedur di bawah. Satu record MIMIC II = satu subjek.

## Isi folder

| File | Isi |
|---|---|
| `data/<record>.csv` | 2 menit sinyal per subjek, 125 Hz (15000 sampel). Kolom: `time_s`, `PPG` (PLETH, mentah), `ABP` (mmHg, mentah) |
| `subjects_40.csv` | 40 subjek terpilih: record, segmen, sampel awal, kategori, SBP/DBP/HR rata-rata |
| `all_evaluated.csv` | Semua 206 record yang lolos cek kualitas (sebelum dipilih) |
| `candidates_segments.csv` | Semua segmen dengan ABP + PLETH (≥ 2 menit) dari 1500 record pertama |
| `cek_sinyal_40subjek.png`, `distribusi_SBP_DBP.png` | Cek visual |
| `01_scan_records.py`, `02_download_select.py`, `03_plot_check.py` | Skrip (bisa diulang) |
| `_cache/` | Cache unduhan mentah (boleh dihapus, ~51 MB) |

## Prosedur pemilihan

1. **Pindai** 1500 record pertama MIMIC II → 277 record memiliki ABP **dan** PLETH.
2. **Unduh** potongan 6 menit dari maks. 3 segmen terpanjang tiap record, geser jendela
   2 menit tiap 15 detik, ambil jendela dengan kualitas terbaik:
   - tidak ada sampel hilang; PPG tidak datar/terpotong; ABP tidak tersaturasi
   - ≥ 95% denyut ABP fisiologis (60 < SBP < 220, 30 < DBP < 130, SBP − DBP > 15)
   - jumlah denyut & HR dari PPG sesuai dengan ABP (selisih ≤ 5%) → sinyal sinkron
   - variasi interval denyut PPG (CV) ≤ 0,15
   - 45 ≤ HR ≤ 120 bpm (mengecualikan neonatus/aritmia berat)
3. **Kategori** dari rata-rata SBP/DBP jendela 2 menit (paper tidak menyebut ambang;
   dipakai ambang klinis umum, sebutkan sebagai asumsi di skripsi):
   - Hipertensi: SBP ≥ 140 atau DBP ≥ 90
   - Hipotensi: SBP < 90 atau DBP < 60
   - Normotensi: 90 ≤ SBP < 140 dan 60 ≤ DBP < 90
   - Subjek yang memenuhi kriteria hipertensi dan hipotensi sekaligus dibuang.
4. **Pilih** 16 Normotensi + 16 Hipertensi + 8 Hipotensi. Prioritas: subjek yang
   kategori SBP & DBP-nya konsisten (`concordant`), lalu skor kualitas tertinggi.

## Ringkasan hasil

| Kategori | n | SBP (mmHg) | DBP (mmHg) |
|---|---|---|---|
| Normotensi | 16 | 94 – 139 | 61 – 72 |
| Hipertensi | 16 | 141 – 191 | 62 – 101 |
| Hipotensi | 8 | 84 – 88 | 40 – 57 |

Total denyut (siklus jantung) ≈ **7321** — paper: **7186 segmen**.

Catatan: 14 dari 16 subjek hipertensi adalah *isolated systolic hypertension*
(SBP ≥ 140, DBP < 90), wajar untuk pasien ICU MIMIC. Hanya 2 kandidat yang SBP ≥ 140
dan DBP ≥ 90 di 1500 record yang dipindai.

## Langkah berikutnya (sesuai paper CAE)

Filter Butterworth orde 2 (LPF 6 Hz + HPF 0,5 Hz) → normalisasi min-max → deteksi
puncak/lembah → segmen lembah-ke-lembah → fitur HR, SV (AUC Simpson), PW50, PVI →
label SBP/DBP per segmen dari ABP → matriks 8×4 → CAE (split 80/20).
