"""
Langkah 10: Perbandingan adil sampling rate 50 / 100 / 125 Hz untuk model ALAT.
Fitur per jendela 30 s (results_device_<fs>Hz/features.csv dari 09_train_device_model.py),
CAE dilatih ulang dengan protokol paper (split acak 80/20) pada 5 seed per sampling rate.

Output: results_device_fs_compare.csv dan ringkasannya
"""
import importlib
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

m = importlib.import_module("02_train_cae")
d = importlib.import_module("09_train_device_model")
FS_LIST = [int(a) for a in sys.argv[1:]] or [50, 100, 125]
SEEDS = [0, 1, 2, 3, 4]

rows = []
for fs in FS_LIST:
    df = pd.read_csv(m.HERE / f"results_device_{fs}Hz" / "features.csv", dtype={"record": str})
    X, y = d.matrices(df)
    for seed in SEEDS:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, shuffle=True)
        X_tr, X_te, _ = m.scale(X_tr, X_te)
        model, _ = m.train(m.build_cae, X_tr, y_tr, X_te, y_te, seed=seed)
        r = m.metrics(y_te, model.predict(X_te, verbose=0))
        rows.append(dict(fs=fs, seed=seed, SBP_MAE=r["SBP"]["MAE"], SBP_SD=r["SBP"]["SD_AE"],
                         DBP_MAE=r["DBP"]["MAE"], DBP_SD=r["DBP"]["SD_AE"]))
        print(rows[-1], flush=True)

res = pd.DataFrame(rows)
tag = "_".join(map(str, FS_LIST))
res.to_csv(m.HERE / f"results_device_fs_compare_{tag}.csv", index=False)
print(res.groupby("fs")[["SBP_MAE", "SBP_SD", "DBP_MAE", "DBP_SD"]].agg(["mean", "std"]).round(2))
