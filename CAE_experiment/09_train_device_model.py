"""
Langkah 9: Model CAE khusus ALAT (ESP32-S3 + MAX30102).

Arsitektur, hyperparameter, 40 subjek MIMIC II, split acak 80/20 = SAMA dengan replikasi paper.
Yang berbeda hanya pra-pemrosesan, dibuat identik dengan yang berjalan di alat (bp_cae.h):
  - rekaman 2 menit dipotong menjadi 4 jendela 30 s (alat mengukur 30 s)
  - 2 s awal tiap jendela dibuang, filtfilt + normalisasi min-max PER JENDELA
  - fungsi ekstraksi fitur = device_features() di 08_export_esp32.py (referensi C++)
Alasan: model replikasi paper bergantung pada skala SV dari normalisasi 2 menit; di jendela 30 s
skala SV berubah sehingga prediksi meleset (MAE SBP ~14 mmHg).

Output: results_device_<fs>Hz/ (CAE.keras, split.npz, metrics.json, features.csv)
"""
import importlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from sklearn.model_selection import train_test_split

e = importlib.import_module("08_export_esp32")
m = importlib.import_module("02_train_cae")
HERE = e.HERE
DATA = HERE.parent / "MIMIC2_40subjek"
WINDOW_STARTS = (0, 30, 60, 90)      # detik


def build(fs):
    subj = pd.read_csv(DATA / "subjects_40.csv", dtype={"record": str})
    rows = []
    for rec, cat in zip(subj.record, subj.category):
        d = np.loadtxt(DATA / "data" / f"{rec}.csv", delimiter=",", skiprows=1)
        ppg, abp = d[:, 1], d[:, 2]
        if fs != 125:
            ppg = resample_poly(ppg, fs, 125, padtype="line")
        for w0 in WINDOW_STARTS:
            win = ppg[w0 * fs:(w0 + e.WINDOW_S) * fs]
            # MIMIC sudah tegak; alat membalik IR -> beri -ppg agar jalurnya identik
            f, _, _, _, segs = e.device_features(-win, fs, return_segments=True)
            off = (w0 + e.SKIP_S) * 125
            for k, (feat, (v0, v1)) in enumerate(zip(f, segs)):
                a = abp[off + int(round(v0 * 125 / fs)): off + int(round(v1 * 125 / fs)) + 1]
                rows.append(dict(record=rec, category=cat, window=w0, seg=k,
                                 HR=feat[0], SV=feat[1], PW=feat[2], PVI=feat[3],
                                 SBP=a.max(), DBP=a.min()))
    return pd.DataFrame(rows)


def matrices(df):
    X, y = [], []
    for _, g in df.groupby(["record", "window"], sort=False):
        f = g[m.FEATURES].to_numpy()
        bp = g[["SBP", "DBP"]].to_numpy()
        for i in range(len(g) - m.N_SEG + 1):
            X.append(f[i:i + m.N_SEG])
            y.append(bp[i + m.N_SEG - 1])
    return np.array(X, np.float32), np.array(y, np.float32)


def main(fs):
    out = HERE / f"results_device_{fs}Hz"
    out.mkdir(exist_ok=True)
    df = build(fs)
    df.to_csv(out / "features.csv", index=False)
    X, y = matrices(df)
    print(f"[{fs} Hz] segmen {len(df)}, matriks {len(X)}")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=m.SEED, shuffle=True)
    X_tr_s, X_te_s, sc = m.scale(X_tr, X_te)
    model, _ = m.train(m.build_cae, X_tr_s, y_tr, X_te_s, y_te)
    r = m.metrics(y_te, model.predict(X_te_s, verbose=0))
    print(f"[{fs} Hz] CAE alat: SBP {m.fmt(r['SBP'])} | DBP {m.fmt(r['DBP'])}")
    model.save(out / "CAE.keras")
    np.savez(out / "split.npz", X_tr=X_tr_s, X_te=X_te_s, y_tr=y_tr, y_te=y_te,
             mean=sc.mean_, scale=sc.scale_)
    json.dump(dict(fs=fs, n_segments=len(df), n_matrices=len(X), metrics=r), open(out / "metrics.json", "w"), indent=2)


if __name__ == "__main__":
    for fs in [int(a) for a in sys.argv[1:]] or [125, 50]:
        main(fs)
