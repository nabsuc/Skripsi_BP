"""
Langkah 2: Unduh potongan sinyal ABP + PLETH dari record kandidat, cari jendela
2 menit yang bersih, tentukan kategori BP, lalu pilih 40 subjek:
Normotensi 40% (16), Hipertensi 40% (16), Hipotensi 20% (8)
sesuai Ali et al. (ICM 2023).

Satu record MIMIC II = satu subjek.

Kategori (berdasarkan rata-rata SBP/DBP dari ABP pada jendela 2 menit):
  Hipertensi : SBP >= 140 atau DBP >= 90
  Hipotensi  : SBP <  90  atau DBP <  60
  Normotensi : 90 <= SBP < 140 dan 60 <= DBP < 90
  Subjek yang memenuhi kriteria hipertensi DAN hipotensi sekaligus dibuang
  (ambigu, misal SBP 150 / DBP 55).

Output:
  data/<record>.csv      -> kolom: time_s, PPG, ABP (2 menit, 125 Hz)
  subjects_40.csv        -> daftar 40 subjek terpilih + SBP/DBP/HR/kategori
  all_evaluated.csv      -> semua kandidat yang dievaluasi (untuk transparansi)
"""
import csv
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from scipy.signal import butter, filtfilt, find_peaks

BASE = "https://archive.physionet.org/physiobank/database/mimic2wdb"
FS = 125
WIN = 2 * 60 * FS          # jendela 2 menit
CHUNK = 6 * 60 * FS        # potongan yang diunduh per segmen (6 menit)
STEP = 15 * FS             # geser jendela tiap 15 detik
QUOTA = {"Normotensi": 16, "Hipertensi": 16, "Hipotensi": 8}
MAX_SEG_PER_RECORD = 3

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
CACHE_DIR = HERE / "_cache"
session = requests.Session()


# ---------------------------------------------------------------- unduh data
def get(url, headers=None):
    for _ in range(3):
        try:
            r = session.get(url, timeout=60, headers=headers)
            if r.status_code in (200, 206):
                return r
        except requests.RequestException:
            pass
    return None


def parse_header(text):
    lines = [l for l in text.splitlines() if l and not l.startswith("#")]
    rec_line = lines[0].split()
    n_sig, n_samp = int(rec_line[1]), int(rec_line[3])
    sigs = []
    for l in lines[1:1 + n_sig]:
        p = l.split()
        fmt_field = p[1]
        fmt = int(re.match(r"\d+", fmt_field).group())
        m = re.match(r"(\d+)(?:x\d+)?(?::\d+)?(?:\+(\d+))?", fmt_field)
        byte_offset = int(m.group(2)) if m.group(2) else 0
        g = re.match(r"([-\d.eE]+)(?:\(([-\d]+)\))?", p[2])
        gain = float(g.group(1))
        adc_zero = int(p[4]) if len(p) > 4 else 0
        baseline = int(g.group(2)) if g.group(2) else adc_zero
        sigs.append(dict(file=p[0], fmt=fmt, offset=byte_offset,
                         gain=gain, baseline=baseline, name=p[-1]))
    return n_sig, n_samp, sigs


def fetch_chunk(path, seg, start, length):
    """Ambil sampel [start, start+length) untuk ABP dan PLETH (satuan fisik)."""
    cache = CACHE_DIR / f"{seg}_{start}_{length}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["abp"], z["ppg"]

    h = get(f"{BASE}/{path}{seg}.hea")
    if h is None:
        return None
    n_sig, n_samp, sigs = parse_header(h.text)
    files = {s["file"] for s in sigs}
    fmts = {s["fmt"] for s in sigs}
    if len(files) != 1 or len(fmts) != 1 or fmts.pop() not in (16, 80):
        return None
    fmt = sigs[0]["fmt"]
    bps = 2 if fmt == 16 else 1
    length = min(length, n_samp - start)
    b0 = sigs[0]["offset"] + start * n_sig * bps
    b1 = b0 + length * n_sig * bps - 1
    r = get(f"{BASE}/{path}{sigs[0]['file']}", headers={"Range": f"bytes={b0}-{b1}"})
    if r is None:
        return None
    raw = r.content
    if fmt == 16:
        d = np.frombuffer(raw, dtype="<i2").astype(np.int32)
        invalid = -32768
    else:
        d = np.frombuffer(raw, dtype=np.uint8).astype(np.int32) - 128
        invalid = -128
    d = d[: (len(d) // n_sig) * n_sig].reshape(-1, n_sig)

    out = {}
    for i, s in enumerate(sigs):
        if s["name"] in ("ABP", "PLETH"):
            col = d[:, i].astype(float)
            bad = d[:, i] == invalid
            col = (col - s["baseline"]) / s["gain"] if s["gain"] else col
            col[bad] = np.nan
            out[s["name"]] = col
    CACHE_DIR.mkdir(exist_ok=True)
    np.savez_compressed(cache, abp=out["ABP"], ppg=out["PLETH"])
    return out["ABP"], out["PLETH"]


# ------------------------------------------------------------- cek kualitas
B_PPG = butter(2, [0.5, 6], btype="bandpass", fs=FS)


def abp_beats(abp):
    """SBP = puncak tiap denyut, DBP = minimum sebelum puncak."""
    pk, _ = find_peaks(abp, distance=int(0.33 * FS), prominence=15)
    if len(pk) < 3:
        return None
    sbp = abp[pk[1:]]
    dbp = np.array([abp[pk[i]:pk[i + 1]].min() for i in range(len(pk) - 1)])
    return pk, sbp, dbp


def evaluate_window(abp, ppg):
    if np.isnan(abp).any() or np.isnan(ppg).any():
        return None
    if np.ptp(ppg) == 0 or np.std(ppg) < 1e-3:
        return None
    # PPG tidak boleh terpotong (saturasi) > 1% sampel
    if np.mean(ppg >= ppg.max() - 1e-9) > 0.01 or np.mean(ppg <= ppg.min() + 1e-9) > 0.01:
        return None

    beats = abp_beats(abp)
    if beats is None:
        return None
    pk, sbp, dbp = beats
    # ABP terpotong/saturasi: banyak puncak bernilai persis sama
    if np.std(sbp) < 0.5 or np.mean(sbp == sbp.max()) > 0.2:
        return None
    ok =(sbp > 60) & (sbp < 220) & (dbp > 30) & (dbp < 130) & (sbp - dbp > 15)
    valid_frac = ok.mean()
    if valid_frac < 0.95:
        return None
    hr_abp = 60 * FS / np.median(np.diff(pk))

    pf = filtfilt(*B_PPG, ppg)
    ppk, _ = find_peaks(pf, distance=int(0.33 * FS), prominence=0.3 * np.std(pf))
    if len(ppk) < 3:
        return None
    hr_ppg = 60 * FS / np.median(np.diff(ppk))
    # jumlah denyut PPG harus sesuai dengan denyut ABP (sinyal sinkron & bersih)
    count_err = abs(len(ppk) - len(pk)) / len(pk)
    hr_err = abs(hr_ppg - hr_abp) / hr_abp
    # variasi interval denyut PPG (indikator artefak)
    ibi = np.diff(ppk) / FS
    ibi_cv = np.std(ibi) / np.mean(ibi)

    if not (45 <= hr_abp <= 120):  # mengecualikan bayi (HR tinggi) & aritmia ekstrem
        return None
    if hr_err > 0.05 or count_err > 0.05 or ibi_cv > 0.15:
        return None

    s, d = sbp[ok], dbp[ok]
    return dict(SBP=float(np.mean(s)), DBP=float(np.mean(d)),
                SBP_sd=float(np.std(s)), DBP_sd=float(np.std(d)),
                HR=float(hr_abp), n_beats=int(len(pk)),
                quality=float(valid_frac - count_err - hr_err - ibi_cv))


def category(sbp, dbp):
    ht = sbp >= 140 or dbp >= 90
    ho = sbp < 90 or dbp < 60
    if ht and ho:
        return None
    if ht:
        return "Hipertensi"
    if ho:
        return "Hipotensi"
    return "Normotensi"


def concordant(sbp, dbp):
    """True jika kategori dari SBP dan dari DBP sama (subjek 'murni')."""
    cs = 0 if sbp < 90 else (2 if sbp >= 140 else 1)
    cd = 0 if dbp < 60 else (2 if dbp >= 90 else 1)
    return cs == cd


def best_window_for_record(rec, segs):
    """Cari jendela 2 menit terbaik dalam record (maks 3 segmen terpanjang)."""
    segs = sorted(segs, key=lambda s: -int(s["n_samples"]))[:MAX_SEG_PER_RECORD]
    best = None
    for s in segs:
        n = int(s["n_samples"])
        start = max(0, n // 4)  # hindari awal rekaman (sering kalibrasi/artefak)
        if n - start < WIN:
            start = 0
        res = fetch_chunk(s["path"], s["segment"], start, CHUNK)
        if res is None:
            continue
        abp, ppg = res
        for w0 in range(0, len(abp) - WIN + 1, STEP):
            ev = evaluate_window(abp[w0:w0 + WIN], ppg[w0:w0 + WIN])
            if ev is None:
                continue
            cat = category(ev["SBP"], ev["DBP"])
            if cat is None:
                continue
            if best is None or ev["quality"] > best["quality"]:
                best = dict(record=rec, path=s["path"], segment=s["segment"],
                            seg_start_sample=start + w0, category=cat, **ev)
                best["_abp"] = abp[w0:w0 + WIN]
                best["_ppg"] = ppg[w0:w0 + WIN]
        if best is not None and best["quality"] > 0.9:
            break
    return best


def main():
    cand_file = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "candidates_segments.csv"
    with open(cand_file) as f:
        rows = list(csv.DictReader(f))
    by_rec = {}
    for r in rows:
        by_rec.setdefault(r["record"], []).append(r)
    print(f"{len(by_rec)} record kandidat", flush=True)

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda kv: best_window_for_record(*kv), sorted(by_rec.items())))
    results = [r for r in results if r is not None]
    for r in results:
        r["concordant"] = concordant(r["SBP"], r["DBP"])

    keys = ["record", "path", "segment", "seg_start_sample", "category",
            "SBP", "DBP", "SBP_sd", "DBP_sd", "HR", "n_beats", "quality", "concordant"]
    with open(HERE / "all_evaluated.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(results, key=lambda r: r["record"]))

    counts = {c: sum(r["category"] == c for r in results) for c in QUOTA}
    print("Kandidat lolos kualitas per kategori:", counts)

    # pilih per kategori: utamakan subjek yang kategori SBP & DBP-nya konsisten,
    # lalu skor kualitas sinyal tertinggi
    chosen = []
    for cat, q in QUOTA.items():
        pool = sorted([r for r in results if r["category"] == cat],
                      key=lambda r: (not r["concordant"], -r["quality"]))
        chosen += pool[:q]
        if len(pool) < q:
            print(f"  PERINGATAN: {cat} hanya {len(pool)} dari {q} yang dibutuhkan")

    DATA_DIR.mkdir(exist_ok=True)
    for old in DATA_DIR.glob("*.csv"):
        old.unlink()
    t =np.arange(WIN) / FS
    for r in chosen:
        np.savetxt(DATA_DIR / f"{r['record']}.csv",
                   np.column_stack([t, r["_ppg"], r["_abp"]]),
                   delimiter=",", header="time_s,PPG,ABP", comments="", fmt="%.4f")
    with open(HERE / "subjects_40.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(chosen)
    print(f"Tersimpan {len(chosen)} subjek -> {DATA_DIR}")


if __name__ == "__main__":
    main()
