"""
Langkah 1: Pra-pemrosesan PPG & ekstraksi fitur (Ali et al., ICM 2023, Bagian II.2-3)

  1. Butterworth orde 2: LPF 6 Hz + HPF 0,5 Hz
  2. Normalisasi min-max (0-1)
  3. Deteksi puncak & lembah: adaptive thresholding + perbandingan sampel tetangga
  4. Segmentasi: 1 segmen = lembah -> puncak sistolik -> lembah (1 siklus jantung)
  5. Fitur per segmen: HR, SV (AUC Simpson lembah-ke-lembah), PW (lebar puncak di
     setengah amplitudo), PVI (waktu puncak -> lembah / diastolic time)
  6. Label per segmen: SBP = maks ABP, DBP = min ABP pada jendela segmen

Output: features_segments.csv, contoh_segmentasi.png
"""
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import simpson
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.signal import butter, filtfilt, lfilter, resample_poly

FS_ORIG = 125         # fs asli MIMIC II / UCI
FS = int(os.environ.get("CAE_FS", FS_ORIG))  # fs pengolahan PPG (mis. 50 Hz = laju sampling modul HR/SpO2 alat)
THR_FRAC = 0.6        # ambang adaptif deteksi puncak (fraksi rentang lokal)
REFRACTORY = 0.33    # jarak minimal antarpuncak (s)
CAUSAL = False       # False = filtfilt (zero-phase), True = filter searah (seperti real-time)
HERE = Path(__file__).parent
DATASET = os.environ.get("CAE_DATASET", "MIMIC2")   # "MIMIC2" atau "UCI"
SUFFIX = ("" if DATASET == "MIMIC2" else f"_{DATASET}") + ("" if FS == FS_ORIG else f"_{FS}Hz")
DATA = HERE.parent / f"{DATASET}_40subjek"

B_LP = butter(2, 6, btype="low", fs=FS)
B_HP = butter(2, 0.5, btype="high", fs=FS)


def preprocess(ppg):
    filt = lfilter if CAUSAL else filtfilt
    x = filt(*B_LP, ppg)
    x = filt(*B_HP, x)
    return (x - x.min()) / (x.max() - x.min())  # persamaan (1)


def detect_peaks_valleys(x):
    """Adaptive thresholding + perbandingan sampel tetangga."""
    # kandidat puncak: sampel lebih besar dari tetangganya
    cand = np.where((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]))[0] + 1
    # ambang adaptif dari rentang amplitudo lokal (jendela 2 detik)
    w = 2 * FS
    lo = minimum_filter1d(x, w, mode="nearest")
    hi = maximum_filter1d(x, w, mode="nearest")
    thr = lo + THR_FRAC * (hi - lo)
    cand = cand[x[cand] >= thr[cand]]
    # periode refrakter 0,33 s: pertahankan puncak tertinggi
    peaks = []
    for c in cand:
        if peaks and c - peaks[-1] < REFRACTORY * FS:
            if x[c] > x[peaks[-1]]:
                peaks[-1] = c
        else:
            peaks.append(c)
    peaks = np.array(peaks)
    # lembah = titik minimum di antara dua puncak berurutan
    valleys = np.array([p0 + np.argmin(x[p0:p1]) for p0, p1 in zip(peaks[:-1], peaks[1:])])
    return peaks, valleys


def half_amplitude_width(x, v0, p, v1):
    level = x[v0] + 0.5 * (x[p] - x[v0])
    left = np.where(x[v0:p + 1] < level)[0]
    right = np.where(x[p:v1 + 1] < level)[0]
    if len(left) == 0 or len(right) == 0:
        return np.nan
    i = v0 + left[-1]            # sampel terakhir di bawah level sebelum puncak
    j = p + right[0]             # sampel pertama di bawah level setelah puncak
    tl = i + (level - x[i]) / (x[i + 1] - x[i])          # interpolasi linear
    tr = j - 1 + (x[j - 1] - level) / (x[j - 1] - x[j])
    return (tr - tl) / FS


def extract(record):
    d = np.loadtxt(DATA / "data" / f"{record}.csv", delimiter=",", skiprows=1)
    ppg, abp = d[:, 1], d[:, 2]
    if FS != FS_ORIG:
        # hanya PPG yang di-resample (yang direkam alat); label tetap dari ABP 125 Hz asli
        # padtype='line': tepi diperpanjang linear (default = nol -> puncak palsu di awal rekaman)
        ppg = resample_poly(ppg, FS, FS_ORIG, padtype="line")
    to_abp = lambda i: int(round(i * FS_ORIG / FS))    # indeks PPG -> indeks ABP
    x = preprocess(ppg)
    peaks, valleys = detect_peaks_valleys(x)

    rows = []
    # segmen k: valleys[k] -> peaks[k+1] -> valleys[k+1]
    for k in range(len(valleys) - 1):
        v0, v1 = valleys[k], valleys[k + 1]
        p = peaks[k + 1]
        hr = 60 / ((peaks[k + 1] - peaks[k]) / FS)       # HR dari interval puncak-puncak
        sv = simpson(x[v0:v1 + 1], dx=1 / FS)           # persamaan (2)
        pw = half_amplitude_width(x, v0, p, v1)
        pvi = (v1 - p) / FS
        win = abp[to_abp(v0):to_abp(v1) + 1]
        sbp, dbp = win.max(), win.min()
        if np.isnan(pw):
            continue
        rows.append(dict(record=record, seg=k, t_start=v0 / FS,
                         HR=hr, SV=sv, PW=pw, PVI=pvi, SBP=sbp, DBP=dbp))
    return rows, (x, peaks, valleys, abp)


def main():
    with open(DATA / "subjects_40.csv") as f:
        subjects = list(csv.DictReader(f))

    all_rows, example = [], None
    print(f"{'record':>8} {'kategori':>11} {'segmen':>6} {'denyut_ABP':>10}")
    for s in subjects:
        rows, sig = extract(s["record"])
        all_rows += [dict(r, category=s["category"]) for r in rows]
        print(f"{s['record']:>8} {s['category']:>11} {len(rows):>6} {s['n_beats']:>10}")
        if example is None:
            example = (s, sig)

    keys = ["record", "category", "seg", "t_start", "HR", "SV", "PW", "PVI", "SBP", "DBP"]
    with open(HERE / f"features_segments{SUFFIX}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nTotal segmen: {len(all_rows)} (paper: 7186)")

    # gambar contoh segmentasi
    s, (x, peaks, valleys, abp) = example
    n = 8 * FS
    t = np.arange(n) / FS
    fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    ax[0].plot(t, x[:n], "k", lw=1)
    pk, vl = peaks[peaks < n], valleys[valleys < n]
    ax[0].plot(pk / FS, x[pk], "rv", label="puncak sistolik")
    ax[0].plot(vl / FS, x[vl], "b^", label="lembah")
    ax[0].set_ylabel("PPG ternormalisasi")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[0].plot(t, x[:n], "k.", ms=2) if FS < FS_ORIG else None   # tampilkan titik sampel
    ax[0].set_title(f"Record {s['record']} ({s['category']}): PPG {FS} Hz, filter 0,5-6 Hz, min-max, segmentasi")
    ax[1].plot(np.arange(8 * FS_ORIG) / FS_ORIG, abp[:8 * FS_ORIG], "tab:red", lw=1)
    ax[1].set_ylabel("ABP (mmHg)")
    ax[1].set_xlabel("Waktu (s)")
    fig.tight_layout()
    fig.savefig(HERE / f"contoh_segmentasi{SUFFIX}.png", dpi=100)


if __name__ == "__main__":
    main()
