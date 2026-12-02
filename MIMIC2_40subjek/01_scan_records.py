"""
Langkah 1: Pindai MIMIC II Waveform Database (v3.2, arsip PhysioNet) untuk
mencari record yang memiliki sinyal ABP dan PLETH (PPG) secara bersamaan.

Output: candidates_segments.csv -> daftar segmen (record, segmen, panjang)
yang berisi ABP + PLETH dengan durasi >= 2 menit.
"""
import csv
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

BASE = "https://archive.physionet.org/physiobank/database/mimic2wdb"
FS = 125
MIN_LEN = 2 * 60 * FS  # 2 menit
OUT_DIR = Path(__file__).parent
N_RECORDS = int(sys.argv[1]) if len(sys.argv) > 1 else 3000

session = requests.Session()


def get_text(url):
    for _ in range(3):
        try:
            r = session.get(url, timeout=30)
            if r.status_code == 200:
                return r.text
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
    return None


def signal_names(header_text):
    # baris sinyal: kolom terakhir adalah nama sinyal
    lines = [l for l in header_text.splitlines() if l and not l.startswith("#")]
    return [l.split()[-1] for l in lines[1:]]


def scan_record(rec_path):
    """rec_path contoh: '30/3000003/'"""
    rec = rec_path.strip("/").split("/")[-1]
    layout = get_text(f"{BASE}/{rec_path}{rec}_layout.hea")
    if layout is None:
        return []
    names = signal_names(layout)
    if "ABP" not in names or "PLETH" not in names:
        return []

    master = get_text(f"{BASE}/{rec_path}{rec}.hea")
    if master is None:
        return []
    segs = []
    for line in master.splitlines()[1:]:
        parts = line.split()
        if len(parts) != 2 or parts[0] == "~" or parts[0].endswith("_layout"):
            continue
        if int(parts[1]) >= MIN_LEN:
            segs.append((parts[0], int(parts[1])))

    result = []
    for seg, n in segs:
        h = get_text(f"{BASE}/{rec_path}{seg}.hea")
        if h is None:
            continue
        lines = [l for l in h.splitlines() if l and not l.startswith("#")]
        sig_lines = lines[1:]
        names = [l.split()[-1] for l in sig_lines]
        if "ABP" in names and "PLETH" in names:
            fmt = sig_lines[0].split()[1]
            result.append({
                "record": rec, "path": rec_path, "segment": seg,
                "n_samples": n, "minutes": round(n / FS / 60, 1),
                "n_sig": len(names), "fmt": fmt, "signals": "|".join(names),
            })
    return result


def main():
    records = get_text(f"{BASE}/RECORDS").split()
    records = records[:N_RECORDS]
    print(f"Memindai {len(records)} record ...", flush=True)

    rows = []
    with ThreadPoolExecutor(max_workers=32) as ex:
        futures = {ex.submit(scan_record, r): r for r in records}
        for i, f in enumerate(as_completed(futures), 1):
            rows.extend(f.result())
            if i % 250 == 0:
                n_rec = len({r["record"] for r in rows})
                print(f"  {i}/{len(records)} dicek, {n_rec} record ABP+PLETH", flush=True)

    rows.sort(key=lambda r: (r["record"], r["segment"]))
    out = OUT_DIR / "candidates_segments.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Selesai: {len({r['record'] for r in rows})} record, {len(rows)} segmen -> {out}")


if __name__ == "__main__":
    main()
