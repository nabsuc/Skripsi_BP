"""
Langkah 4 (EVALUASI TAMBAHAN, bukan bagian paper):
Split acak 80/20 pada paper membuat matriks dari subjek yang sama (bahkan matriks yang
berbagi 7 dari 8 segmen) ada di train dan test sekaligus. Untuk mengetahui kemampuan
model pada subjek BARU, dilakukan 5-fold cross-validation per subjek
(StratifiedGroupKFold: ~8 subjek uji per fold, proporsi kategori dijaga).

Pembanding: baseline yang selalu menebak rata-rata BP data latih.
"""
import importlib

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

m = importlib.import_module("02_train_cae")

df = pd.read_csv(m.FEAT_FILE)
X, y, groups = m.build_matrices(df)
cat_of = df.drop_duplicates("record").set_index("record")["category"]
strata = np.array([cat_of[g] for g in groups])

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=m.SEED)
rows = []
all_true, all_pred = [], {"CNN": [], "CAE": [], "Baseline": []}
for fold, (tr, te) in enumerate(cv.split(X, strata, groups)):
    X_tr, X_te, _ = m.scale(X[tr], X[te])
    y_tr, y_te = y[tr], y[te]
    all_true.append(y_te)
    preds = {"Baseline": np.tile(y_tr.mean(0), (len(y_te), 1))}
    for name, build in [("CNN", m.build_cnn), ("CAE", m.build_cae)]:
        model, _ = m.train(build, X_tr, y_tr, X_te, y_te)
        preds[name] = model.predict(X_te, verbose=0)
    for name, p in preds.items():
        all_pred[name].append(p)
        r = m.metrics(y_te, p)
        rows.append(dict(fold=fold, model=name, test_subjects=len(set(groups[te])),
                         SBP_MAE=r["SBP"]["MAE"], DBP_MAE=r["DBP"]["MAE"]))
        print(rows[-1], flush=True)

pd.DataFrame(rows).to_csv(m.OUT / "subjectwise_cv_folds.csv", index=False)
y_all = np.concatenate(all_true)
out = []
for name in ["Baseline", "CNN", "CAE"]:
    r = m.metrics(y_all, np.concatenate(all_pred[name]))
    out.append(dict(model=name, SBP=m.fmt(r["SBP"]), DBP=m.fmt(r["DBP"]),
                    SBP_ME_SD=f"{r['SBP']['ME']:.2f}±{r['SBP']['SD_E']:.2f}",
                    DBP_ME_SD=f"{r['DBP']['ME']:.2f}±{r['DBP']['SD_E']:.2f}"))
out = pd.DataFrame(out)
print(out.to_string(index=False))
out.to_csv(m.OUT / "subjectwise_cv_summary.csv", index=False)
