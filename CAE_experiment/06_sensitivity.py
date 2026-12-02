"""
Langkah 6: Uji sensitivitas asumsi (cross-check).
Setiap varian mengganti SATU asumsi yang tidak dijelaskan paper dengan alternatifnya,
lalu CAE dilatih ulang dengan protokol paper (split acak 80/20, 200 epoch, lr 0.007,
batch 32) pada 3 seed. Jika hasil tidak banyak berubah, berarti asumsi tersebut tidak
menentukan hasil replikasi.

Pemakaian: python 06_sensitivity.py <worker_id> <n_workers>   (paralel)
           python 06_sensitivity.py summary                    (gabung hasil)
"""
import importlib
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.signal import butter
from sklearn.model_selection import train_test_split

p1 = importlib.import_module("01_preprocess_features")
m = importlib.import_module("02_train_cae")
SEEDS = [0, 1, 2]

# (kode, asumsi yang diuji, perubahan)
VARIANTS = [
    ("A0", "Konfigurasi utama", {}),
    ("B1", "#4 Filter", {"causal": True}),
    ("B2", "#5 Ambang deteksi puncak", {"thr": 0.5}),
    ("B3", "#5 Ambang deteksi puncak", {"thr": 0.7}),
    ("B4", "#9 Normalisasi", {"local_norm": True}),
    ("B5", "#16 Outlier", {"iqr": True}),
    ("B6", "Sampling MAX30102", {"fs": 100}),
    ("C1", "#11 Label matriks", {"label": "mean"}),
    ("C2", "#10 Pembentukan matriks", {"stride": 8}),
    ("C3", "#12 Scaling", {"scaling": "minmax"}),
    ("D1", "#13 Jumlah filter", {"filters": 16}),
    ("D2", "#13 Jumlah filter", {"filters": 64}),
    ("D3", "#13 Ukuran kernel", {"kernel": (2, 2)}),
    ("D4", "#14 Loss", {"loss": "mae"}),
]
DESC = {
    "A0": "filtfilt, ambang 0.6, min-max per rekaman, 125 Hz, tanpa IQR, label segmen ke-8, stride 1, Z-score, 32 filter 3x3, MSE",
    "B1": "filter searah (lfilter) seperti di mikrokontroler",
    "B2": "ambang adaptif 0.5", "B3": "ambang adaptif 0.7",
    "B4": "min-max lokal (jendela geser 10 s) seperti di mikrokontroler",
    "B5": "buang outlier fitur dengan aturan IQR (seperti Ali & Atef 2022)",
    "B6": "sinyal di-resample ke 100 Hz",
    "C1": "label = rata-rata SBP/DBP 8 segmen",
    "C2": "matriks tidak tumpang tindih (stride 8 segmen)",
    "C3": "scaling min-max", "D1": "16 filter", "D2": "64 filter",
    "D3": "kernel 2x2", "D4": "loss MAE",
}


def local_minmax_preprocess(ppg):
    filt = p1.lfilter if p1.CAUSAL else p1.filtfilt
    x = filt(*p1.B_HP, filt(*p1.B_LP, ppg))
    w = 10 * p1.FS
    lo = uniform_filter1d(minimum_filter1d(x, w, mode="nearest"), p1.FS, mode="nearest")
    hi = uniform_filter1d(maximum_filter1d(x, w, mode="nearest"), p1.FS, mode="nearest")
    return np.clip((x - lo) / (hi - lo), 0, 1)


def features(cfg):
    orig_pre = p1.preprocess
    p1.FS = cfg.get("fs", 125)
    p1.B_LP = butter(2, 6, btype="low", fs=p1.FS)
    p1.B_HP = butter(2, 0.5, btype="high", fs=p1.FS)
    p1.THR_FRAC = cfg.get("thr", 0.6)
    p1.CAUSAL = cfg.get("causal", False)
    if cfg.get("local_norm"):
        p1.preprocess = local_minmax_preprocess
    subj = pd.read_csv(p1.DATA / "subjects_40.csv", dtype={"record": str})
    rows = []
    for rec, cat in zip(subj.record, subj.category):
        r, _ = p1.extract(rec)
        rows += [dict(x, category=cat) for x in r]
    p1.preprocess = orig_pre
    df = pd.DataFrame(rows)
    if cfg.get("iqr"):
        keep = np.ones(len(df), bool)
        for f in m.FEATURES:
            q1, q3 = df[f].quantile([0.25, 0.75])
            keep &= df[f].between(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
        df = df[keep]
    return df


def run_variant(code, cfg):
    df = features(cfg)
    X, y, _ = m.build_matrices(df, stride=cfg.get("stride", 1), label=cfg.get("label", "last"))
    m.N_FILTERS = cfg.get("filters", 32)
    m.KERNEL = cfg.get("kernel", (3, 3))
    m.LOSS = cfg.get("loss", "mse")
    out = []
    for seed in SEEDS:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, shuffle=True)
        X_tr, X_te, _ = m.scale(X_tr, X_te, method=cfg.get("scaling", "zscore"))
        model, _ = m.train(m.build_cae, X_tr, y_tr, X_te, y_te, seed=seed)
        r = m.metrics(y_te, model.predict(X_te, verbose=0))
        out.append(dict(code=code, seed=seed, n_segments=len(df), n_matrices=len(X),
                        SBP_MAE=r["SBP"]["MAE"], SBP_SD=r["SBP"]["SD_AE"],
                        DBP_MAE=r["DBP"]["MAE"], DBP_SD=r["DBP"]["SD_AE"]))
        print(out[-1], flush=True)
    return out


def summary():
    parts = [pd.read_csv(f) for f in sorted(m.OUT.glob("sens_part*.csv"))]
    d = pd.concat(parts)
    g = d.groupby("code").agg(n_segments=("n_segments", "first"), n_matrices=("n_matrices", "first"),
                              SBP_MAE=("SBP_MAE", "mean"), SBP_SD=("SBP_SD", "mean"),
                              DBP_MAE=("DBP_MAE", "mean"), DBP_SD=("DBP_SD", "mean"))
    info = pd.DataFrame([(c, a, DESC[c]) for c, a, _ in VARIANTS], columns=["code", "asumsi", "perubahan"])
    res = info.merge(g.reset_index(), on="code").round(2)
    res.to_csv(m.OUT / "sensitivity_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        k, n = int(sys.argv[1]), int(sys.argv[2])
        rows = []
        for i, (code, _, cfg) in enumerate(VARIANTS):
            if i % n == k:
                rows += run_variant(code, cfg)
        pd.DataFrame(rows).to_csv(m.OUT / f"sens_part{k}.csv", index=False)
