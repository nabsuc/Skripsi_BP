"""
Serial Plotter dari serial_log.txt.

Membaca blok TRIAL_WAVEFORM_CSV (sinyal IR 50 Hz yang dikirim alat), memprosesnya dengan langkah
yang sama seperti modul BP di firmware (bp_cae.h): naik ke 100 Hz, IR dibalik, 2 detik awal
dibuang, Butterworth orde 2 dua arah (LPF 6 Hz lalu HPF 0,5 Hz), min-max, deteksi puncak adaptif
(60% rentang lokal 2 s, refrakter 0,33 s). Hasilnya ditampilkan seperti Serial Plotter Arduino
IDE dengan mode BP_PLOT_DUMP: 25 titik per detik (1 titik = 40 ms), garis PPG, NN_interval_ms,
dan Puncak.

Contoh:
  python serial_plotter_dari_log.py --log ../../testing-data/testing_11-10/serial_log.txt
  python serial_plotter_dari_log.py --log ... --subjek S01 --percobaan 1 --mulai 10
  python serial_plotter_dari_log.py --log ... --subjek S01 --percobaan 1 --animasi
Tanpa --subjek, gambar dibuat untuk semua percobaan di log.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
from scipy.signal import butter, filtfilt, resample_poly

FS_LOG, FS_BP, FS_PLOT = 50, 100, 25
SKIP_S, THR_FRAC, REFRACTORY = 2, 0.6, 0.33
WARNA = {"PPG": "#c96a9c", "NN_interval_ms": "#4aa3df", "Puncak": "#e8d43a"}


def baca_log(path):
    """{(subjek, kondisi, percobaan): array IR 50 Hz} dari blok TRIAL_WAVEFORM_CSV."""
    lines = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
    out, i = {}, 0
    while i < len(lines):
        if lines[i].startswith("TRIAL_WAVEFORM_CSV_BEGIN"):
            rows, j = [], i + 2
            while not lines[j].startswith("TRIAL_WAVEFORM_CSV_END"):
                p = lines[j].split(",")
                if len(p) == 7:
                    rows.append((p[0], p[1], int(p[2]), float(p[6])))
                j += 1
            if rows:
                out[rows[0][:3]] = np.array([r[3] for r in rows])
            i = j
        i += 1
    return out


def proses(ir50):
    """Langkah bp_cae.h. Mengembalikan sinyal 0..1 (100 Hz, setelah 2 s dibuang) dan indeks puncak."""
    x = resample_poly(ir50.astype(float), FS_BP // FS_LOG, 1, padtype="line")
    x = -x[SKIP_S * FS_BP:]
    x = x - x.mean()
    b, a = butter(2, 6, btype="low", fs=FS_BP)
    x = filtfilt(b, a, x)
    b, a = butter(2, 0.5, btype="high", fs=FS_BP)
    x = filtfilt(b, a, x)
    x = (x - x.min()) / (x.max() - x.min())
    n, w = len(x), 2 * FS_BP
    cand = np.where((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]))[0] + 1
    lo = np.array([x[max(0, i - w // 2):min(n, i + w - w // 2)].min() for i in range(n)])
    hi = np.array([x[max(0, i - w // 2):min(n, i + w - w // 2)].max() for i in range(n)])
    cand = cand[x[cand] >= lo[cand] + THR_FRAC * (hi[cand] - lo[cand])]
    peaks = []
    for c in cand:
        if peaks and c - peaks[-1] < REFRACTORY * FS_BP:
            if x[c] > x[peaks[-1]]:
                peaks[-1] = c
        else:
            peaks.append(c)
    return x, np.array(peaks, int)


def titik_plotter(x, peaks):
    """Sama dengan bpPlotDump(): satu titik per 4 sampel 100 Hz (25 titik/detik)."""
    dec = FS_BP // FS_PLOT
    nn = (peaks[1] - peaks[0]) * 1000 / FS_BP
    ppg, nns, pk, k = [], [], [], 0
    for i in range(0, len(x) - dec + 1, dec):
        idx, is_pk = i, False
        while k < len(peaks) and peaks[k] < i + dec:
            if peaks[k] >= i:
                is_pk, idx = True, peaks[k]
                if k > 0:
                    nn = (peaks[k] - peaks[k - 1]) * 1000 / FS_BP
            k += 1
        ppg.append(x[idx] * 1000)
        nns.append(nn)
        pk.append(1000 if is_pk else 0)
    return {"PPG": np.array(ppg), "NN_interval_ms": np.array(nns), "Puncak": np.array(pk)}


def gaya_plotter(fig, ax, judul):
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="#ececec", lw=0.8)
    ax.set_ylim(-200, 1200)
    ax.set_yticks(range(-200, 1201, 200))
    handles = [matplotlib.patches.Patch(color=WARNA[k], label=k) for k in WARNA]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False,
              handlelength=1, handleheight=1, fontsize=11)
    ax.set_title(judul, fontsize=10, color="#555555", loc="right", y=1.02)


def gambar_statis(data, judul, mulai_detik, n_titik, out):
    import matplotlib.pyplot as plt
    a = int(mulai_detik * FS_PLOT)
    b = min(a + n_titik, len(data["PPG"]))
    sumbu_x = np.arange(a, b)
    fig, ax = plt.subplots(figsize=(14, 6), dpi=150)
    for k in WARNA:
        ax.plot(sumbu_x, data[k][a:b], color=WARNA[k], lw=1.6)
    ax.set_xlim(a, b - 1)
    ax.set_xticks(np.linspace(a, b - 1, 5).round().astype(int))
    gaya_plotter(fig, ax, judul)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def animasi(data, judul, n_titik):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    fig, ax = plt.subplots(figsize=(14, 6))
    gaya_plotter(fig, ax, judul)
    garis = {k: ax.plot([], [], color=WARNA[k], lw=1.6)[0] for k in WARNA}

    def frame(j):
        a = max(0, j - n_titik + 1)
        sx = np.arange(a, j + 1)
        for k, g in garis.items():
            g.set_data(sx, data[k][a:j + 1])
        ax.set_xlim(a, a + n_titik - 1)
        return list(garis.values())

    anim = FuncAnimation(fig, frame, frames=len(data["PPG"]), interval=1000 / FS_PLOT, blit=False, repeat=False)
    plt.show()
    return anim


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, help="path serial_log.txt")
    ap.add_argument("--subjek", help="misal S01 (kosong = semua)")
    ap.add_argument("--kondisi", default="Normal")
    ap.add_argument("--percobaan", type=int, help="nomor percobaan (kosong = semua)")
    ap.add_argument("--mulai", type=float, default=10.0, help="detik awal tampilan (setelah 2 s dibuang)")
    ap.add_argument("--titik", type=int, default=50, help="jumlah titik di layar (Serial Plotter IDE 2 = 50)")
    ap.add_argument("--animasi", action="store_true", help="putar seperti Serial Plotter berjalan")
    ap.add_argument("--keluar", help="folder gambar (default: folder log/serial_plotter)")
    args = ap.parse_args()
    if not args.animasi:
        matplotlib.use("Agg")

    log = Path(args.log)
    keluar = Path(args.keluar) if args.keluar else log.parent / "serial_plotter"
    keluar.mkdir(parents=True, exist_ok=True)
    for (s, c, k), ir in baca_log(log).items():
        if (args.subjek and s != args.subjek) or (args.kondisi and c != args.kondisi) \
                or (args.percobaan and k != args.percobaan):
            continue
        x, peaks = proses(ir)
        data = titik_plotter(x, peaks)
        nn = np.diff(peaks) * 1000 / FS_BP
        judul = f"{s} | {c} | percobaan {k} | rata-rata NN {nn.mean():.1f} ms ({len(nn)} interval)"
        print(judul)
        if args.animasi:
            animasi(data, judul, args.titik)
        else:
            out = keluar / f"{s}_{c}_{k}_serial_plotter.png"
            gambar_statis(data, judul, args.mulai, args.titik, out)
            print("  ->", out)


if __name__ == "__main__":
    main()
