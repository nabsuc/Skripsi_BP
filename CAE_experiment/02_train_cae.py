"""
Langkah 2: Replikasi model CAE + CNN pembanding (Ali et al., ICM 2023, Bagian III.4, Tabel I)

Input   : matriks 8x4 (8 segmen berurutan x [HR, SV, PW, PVI])
CAE     : Conv1 -> Conv2 -> AvgPool -> Conv3 -> UpSampling -> Flatten -> Dense(2)
CNN     : Conv1 -> Conv2 -> AvgPool -> Conv3 -> Flatten -> Dense(2)
Training: split 80/20, epochs 200, learning rate 0.007, batch size 32 (Adam)
Output  : SBP & DBP sekaligus

Hal yang TIDAK disebutkan paper (pilihan kami, dicatat di README):
  - jumlah filter & ukuran kernel  -> 32 filter, kernel 3x3, padding 'same', ReLU
  - label matriks                  -> SBP/DBP segmen terakhir (ke-8) pada matriks
  - scaling fitur                  -> Z-score (dari pipeline penulis, Ali & Atef 2022)
  - optimizer                      -> Adam (dari Ali & Atef 2022: "ADAM was used")
  - loss                           -> MSE
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

HERE = Path(__file__).parent
DATASET = os.environ.get("CAE_DATASET", "MIMIC2")   # "MIMIC2" atau "UCI"
FS = int(os.environ.get("CAE_FS", 125))             # fs PPG (125 = asli)
SUFFIX = ("" if DATASET == "MIMIC2" else f"_{DATASET}") + ("" if FS == 125 else f"_{FS}Hz")
FEAT_FILE = HERE / f"features_segments{SUFFIX}.csv"
OUT = HERE / f"results{SUFFIX}"
OUT.mkdir(exist_ok=True)

N_SEG, FEATURES = 8, ["HR", "SV", "PW", "PVI"]
EPOCHS, LR, BATCH = 200, 0.007, 32
SEED = 42
N_FILTERS, KERNEL = 32, (3, 3)
LOSS = "mse"


# ------------------------------------------------------------------ data
def build_matrices(df, stride=1, label="last"):
    """stride: langkah jendela (segmen); label: 'last' = segmen ke-8, 'mean' = rata-rata 8 segmen."""
    X, y, groups = [], [], []
    for rec, g in df.groupby("record", sort=False):
        g = g.sort_values("seg")
        f = g[FEATURES].to_numpy()
        bp = g[["SBP", "DBP"]].to_numpy()
        for i in range(0, len(g) - N_SEG + 1, stride):
            X.append(f[i:i + N_SEG])
            y.append(bp[i + N_SEG - 1] if label == "last" else bp[i:i + N_SEG].mean(0))
            groups.append(rec)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), np.array(groups)


def scale(X_tr, X_te, method="zscore"):
    scaler = StandardScaler() if method == "zscore" else MinMaxScaler()
    sc = scaler.fit(X_tr.reshape(-1, len(FEATURES)))
    f = lambda X: sc.transform(X.reshape(-1, len(FEATURES))).reshape(X.shape)[..., None]
    return f(X_tr).astype(np.float32), f(X_te).astype(np.float32), sc


# ------------------------------------------------------------------ model
def conv(x, name):
    return tf.keras.layers.Conv2D(N_FILTERS, KERNEL, padding="same", activation="relu", name=name)(x)


def build_cae():
    inp = tf.keras.Input((N_SEG, len(FEATURES), 1), name="input_8x4")
    x = conv(inp, "conv1")                                          # encoder
    x = conv(x, "conv2")
    x = tf.keras.layers.AveragePooling2D((2, 2), name="avg_pool_bottleneck")(x)
    x = conv(x, "conv3")                                            # decoder
    x = tf.keras.layers.UpSampling2D((2, 2), name="upsampling")(x)
    x = tf.keras.layers.Flatten(name="flatten")(x)
    out = tf.keras.layers.Dense(2, name="SBP_DBP")(x)
    return tf.keras.Model(inp, out, name="CAE")


def build_cnn():
    inp = tf.keras.Input((N_SEG, len(FEATURES), 1), name="input_8x4")
    x = conv(inp, "conv1")
    x = conv(x, "conv2")
    x = tf.keras.layers.AveragePooling2D((2, 2), name="avg_pool")(x)
    x = conv(x, "conv3")
    x = tf.keras.layers.Flatten(name="flatten")(x)
    out = tf.keras.layers.Dense(2, name="SBP_DBP")(x)
    return tf.keras.Model(inp, out, name="CNN")


def train(build, X_tr, y_tr, X_te, y_te, seed=SEED):
    tf.keras.utils.set_random_seed(seed)
    model = build()
    model.compile(optimizer=tf.keras.optimizers.Adam(LR), loss=LOSS, metrics=["mae"])
    hist = model.fit(X_tr, y_tr, epochs=EPOCHS, batch_size=BATCH,
                     validation_data=(X_te, y_te), verbose=0)
    return model, hist.history


# ------------------------------------------------------------------ metrik
def metrics(y_true, y_pred):
    res = {}
    for i, name in enumerate(["SBP", "DBP"]):
        e = y_pred[:, i] - y_true[:, i]
        ae = np.abs(e)
        res[name] = {
            "MAE": float(ae.mean()), "SD_AE": float(ae.std()),        # format paper: MAE±SD
            "ME": float(e.mean()), "SD_E": float(e.std()),            # AAMI: ME<=5, SD<=8
            "BHS_<=5": float((ae <= 5).mean() * 100),
            "BHS_<=10": float((ae <= 10).mean() * 100),
            "BHS_<=15": float((ae <= 15).mean() * 100),
        }
    return res


def fmt(m):
    return f"{m['MAE']:.2f}±{m['SD_AE']:.2f}"


def main():
    df = pd.read_csv(FEAT_FILE)
    X, y, groups = build_matrices(df)
    print(f"Segmen: {len(df)} | matriks 8x4: {len(X)} | subjek: {len(set(groups))}")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, shuffle=True)
    X_tr, X_te, scaler = scale(X_tr, X_te)
    print(f"Train: {len(X_tr)} | Test: {len(X_te)}")
    np.savez(OUT / "scaler.npz", mean=scaler.mean_, scale=scaler.scale_)

    results, preds, histories = {}, {}, {}
    for name, build in [("CNN", build_cnn), ("CAE", build_cae)]:
        model, hist = train(build, X_tr, y_tr, X_te, y_te)
        p = model.predict(X_te, verbose=0)
        results[name] = metrics(y_te, p)
        results[name]["params"] = int(model.count_params())
        preds[name], histories[name] = p, hist
        model.save(OUT / f"{name}.keras")
        if name == "CAE":
            model.summary(print_fn=lambda s: open(OUT / "CAE_summary.txt", "a", encoding="utf-8").write(s + "\n"))
        print(f"{name}: SBP {fmt(results[name]['SBP'])} | DBP {fmt(results[name]['DBP'])} "
              f"| params {results[name]['params']}")

    # ---------------- Tabel I
    rows = [["Model", "Layers", "MAE±SD (SBP) mmHg", "MAE±SD (DBP) mmHg"],
            ["CNN", "3 Convolution, 1 Average Pooling", fmt(results["CNN"]["SBP"]), fmt(results["CNN"]["DBP"])],
            ["Proposed CAE", "3 Convolution, 1 Average Pooling, 1 Up-sampling",
             fmt(results["CAE"]["SBP"]), fmt(results["CAE"]["DBP"])],
            ["CNN (paper)", "", "3.72±4.01", "2.27±2.56"],
            ["CAE (paper)", "", "2.81±2.84", "1.51±1.85"]]
    pd.DataFrame(rows[1:], columns=rows[0]).to_csv(OUT / "tabel_I_replikasi.csv", index=False)
    json.dump(results, open(OUT / "metrics_split80_20.json", "w"), indent=2)

    # ---------------- plot
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for name, c in [("CNN", "tab:gray"), ("CAE", "tab:blue")]:
        ax[0].plot(histories[name]["val_mae"], color=c, label=f"{name} test")
        ax[0].plot(histories[name]["mae"], color=c, ls="--", alpha=0.6, label=f"{name} train")
    ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("MAE (mmHg, SBP+DBP)"); ax[0].legend()
    ax[0].set_ylim(0, 20)
    p = preds["CAE"]
    ax[1].scatter(y_te[:, 0], p[:, 0], s=4, alpha=0.4, label="SBP")
    ax[1].scatter(y_te[:, 1], p[:, 1], s=4, alpha=0.4, label="DBP")
    lim = [30, 210]
    ax[1].plot(lim, lim, "k--", lw=1)
    ax[1].set_xlabel("BP referensi (mmHg)"); ax[1].set_ylabel("BP prediksi CAE (mmHg)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "kurva_training_dan_prediksi.png", dpi=100)

    np.savez(OUT / "test_set.npz", X_te=X_te, y_te=y_te, pred_cae=preds["CAE"], pred_cnn=preds["CNN"])


if __name__ == "__main__":
    main()
