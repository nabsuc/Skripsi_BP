"""
Menghitung tabel pengujian Rumusan Masalah 1-3 dari hasil analyze_rm4.py.

Masukan: folder sesi pengujian yang berisi rm4_results/trial_summary.csv dan
rm4_results/bp_segments.csv (keluaran analyze_rm4.py dari log Serial alat).
Data subjek tidak disertakan di repositori ini.

RM 1  NN interval  : NN tiap denyut = 60000 / HR segmen (kolom HR blok TRIAL_BP_CSV),
                     d = rata-rata NN, HR_NN = 60000 / d,
                     error = |HR sistem - HR_NN| / HR_NN x 100%
RM 2  HR vs oximeter: error = |HR sistem - HR oximeter| / HR oximeter x 100%
RM 3  BP vs Omron  : error = |BP sistem - BP Omron| (mmHg) dan / BP Omron x 100%,
                     MAE, MAPE, ME = rata-rata (sistem - Omron), SD, BHS (5/10/15 mmHg)
Akurasi = 100% - MAPE. Nilai sistem dibulatkan 1 desimal sebelum menghitung error,
sama seperti tabel di naskah skripsi.

Contoh:
  python hitung_tabel_rm.py --data ../testing-data --keluar hasil_tabel
"""
import argparse
import csv
import statistics as st
from pathlib import Path

# (subjek, percobaan di tabel, folder sesi, percobaan di sesi tersebut)
# Subjek 1 hanya memiliki dua percobaan pada sesi 10 November, sehingga percobaan
# ketiganya diambil dari sesi 22 Oktober (percobaan 1 sesi itu) dengan prosedur yang sama.
PILIHAN = [("S01", 1, "testing_11-10", 1), ("S01", 2, "testing_11-10", 2), ("S01", 3, "testing_10-22", 1)] + [
    (s, k, "testing_11-10", k) for s in ("S02", "S03", "S04", "S05") for k in (1, 2, 3)]


def baca(path):
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if r["condition"] == "Normal"]


def muat(data):
    ringkas, segmen = {}, {}
    for sesi in {p[2] for p in PILIHAN}:
        hasil = Path(data) / sesi / "rm4_results"
        for r in baca(hasil / "trial_summary.csv"):
            ringkas[(sesi, r["subject_id"], int(r["trial"]))] = r
        for r in baca(hasil / "bp_segments.csv"):
            segmen.setdefault((sesi, r["subject_id"], int(r["trial"])), []).append(float(r["HR"]))
    return ringkas, segmen


def tulis(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder berisi folder sesi (testing_11-10, testing_10-22)")
    ap.add_argument("--keluar", default="hasil_tabel")
    a = ap.parse_args()
    out = Path(a.keluar)
    out.mkdir(parents=True, exist_ok=True)
    ringkas, segmen = muat(a.data)

    rm1, rm2, rm3, e1, e2 = [], [], [], [], []
    bp = {"SBP": ([], [], []), "DBP": ([], [], [])}   # error mmHg, error %, selisih bertanda
    for s, k, sesi, kt in PILIHAN:
        t, hr_seg = ringkas[(sesi, s, kt)], segmen[(sesi, s, kt)]
        tgl = "22-Okt" if sesi == "testing_10-22" else "10-Nov"
        hr_sis = round(float(t["system_hr_bpm"]), 1)

        nn = [60000 / h for h in hr_seg]
        d = sum(nn) / len(nn)
        hr_nn = round(60000 / d, 1)
        err = abs(hr_sis - hr_nn) / hr_nn * 100
        e1.append(err)
        rm1.append([s, k, tgl, len(nn), f"{d:.1f}", round(min(nn)), round(max(nn)), hr_nn, hr_sis, f"{err:.2f}"])

        oxi = float(t["ref_hr_bpm"])
        err = abs(hr_sis - oxi) / oxi * 100
        e2.append(err)
        rm2.append([s, k, tgl, f"{oxi:.0f}", hr_sis, f"{abs(hr_sis - oxi):.1f}", f"{err:.2f}"])

        baris = [s, k, tgl]
        for nama, kol in (("SBP", "sbp"), ("DBP", "dbp")):
            om, sis = float(t[f"ref_{kol}"]), round(float(t[f"system_{kol}"]), 1)
            em, ep, es = bp[nama]
            em.append(abs(sis - om)); ep.append(abs(sis - om) / om * 100); es.append(sis - om)
            baris += [f"{om:.0f}", sis, f"{abs(sis - om):.1f}", f"{abs(sis - om) / om * 100:.2f}"]
        rm3.append(baris)

    mape1, mape2 = st.mean(e1), st.mean(e2)
    tulis(out / "tabel_RM1_NN_interval.csv",
          ["Subjek", "Percobaan", "Tanggal", "Jumlah interval", "d (ms)", "d min (ms)", "d maks (ms)",
           "HR NN (BPM)", "HR sistem (BPM)", "Error (%)"],
          rm1 + [["MAPE"] + [""] * 8 + [f"{mape1:.2f}"], ["Akurasi"] + [""] * 8 + [f"{100 - mape1:.2f}"]])
    tulis(out / "tabel_RM2_HR_vs_oximeter.csv",
          ["Subjek", "Percobaan", "Tanggal", "HR oximeter (BPM)", "HR sistem (BPM)", "Selisih (BPM)", "Error (%)"],
          rm2 + [["MAPE"] + [""] * 5 + [f"{mape2:.2f}"], ["Akurasi"] + [""] * 5 + [f"{100 - mape2:.2f}"]])
    tulis(out / "tabel_RM3_BP_vs_omron.csv",
          ["Subjek", "Percobaan", "Tanggal", "SBP Omron", "SBP sistem", "Error SBP (mmHg)", "Error SBP (%)",
           "DBP Omron", "DBP sistem", "Error DBP (mmHg)", "Error DBP (%)"], rm3)

    print(f"RM 1: MAPE {mape1:.2f}%  akurasi {100 - mape1:.2f}%")
    print(f"RM 2: MAPE {mape2:.2f}%  akurasi {100 - mape2:.2f}%  rata-rata selisih "
          f"{st.mean(float(r[5]) for r in rm2):.1f} BPM")
    for nama, (em, ep, es) in bp.items():
        n = len(em)
        bhs = "/".join(str(sum(e <= b for e in em)) for b in (5, 10, 15))
        print(f"RM 3 {nama}: MAE {st.mean(em):.2f} mmHg  MAPE {st.mean(ep):.2f}%  akurasi {100 - st.mean(ep):.2f}%  "
              f"ME {st.mean(es):+.2f} +/- SD {st.stdev(es):.2f}  dalam 5/10/15 mmHg: {bhs} dari {n}")
    print("Tabel tersimpan di", out.resolve())


if __name__ == "__main__":
    main()
