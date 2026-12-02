"""
Langkah 3: Uji kestabilan — protokol paper (split acak 80/20) diulang dengan 5 seed
berbeda (seed mengubah pembagian data DAN inisialisasi bobot).
"""
import importlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

m = importlib.import_module("02_train_cae")
SEEDS = [0, 1, 2, 3, 4]

df = pd.read_csv(m.FEAT_FILE)
X, y, _ = m.build_matrices(df)

rows = []
for seed in SEEDS:
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, shuffle=True)
    X_tr, X_te, _ = m.scale(X_tr, X_te)
    for name, build in [("CNN", m.build_cnn), ("CAE", m.build_cae)]:
        model, _ = m.train(build, X_tr, y_tr, X_te, y_te, seed=seed)
        r = m.metrics(y_te, model.predict(X_te, verbose=0))
        rows.append(dict(seed=seed, model=name,
                         SBP_MAE=r["SBP"]["MAE"], SBP_SD=r["SBP"]["SD_AE"],
                         DBP_MAE=r["DBP"]["MAE"], DBP_SD=r["DBP"]["SD_AE"]))
        print(rows[-1], flush=True)

res = pd.DataFrame(rows)
res.to_csv(m.OUT / "repeat_5seeds.csv", index=False)
summary = res.groupby("model")[["SBP_MAE", "SBP_SD", "DBP_MAE", "DBP_SD"]].agg(["mean", "std"]).round(2)
print(summary)
summary.to_csv(m.OUT / "repeat_5seeds_summary.csv")
