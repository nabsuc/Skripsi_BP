"""
Langkah 8: Ekspor model CAE + konfigurasi pra-pemrosesan untuk ESP32-S3 (Arduino IDE).

Untuk setiap sampling rate (125 Hz dan 50 Hz):
  1. Model CAE dibangun ulang dengan batch tetap = 1 dan UpSampling2D(2x2) ditulis sebagai
     Concatenation + Reshape (nearest-neighbour, hasil identik). Alasannya: konversi UpSampling2D
     Keras 3 menghasilkan operator TILE/SHAPE/STRIDED_SLICE yang belum tentu didukung
     library TensorFlowLite_ESP32. Bobot TIDAK berubah.
  2. Konversi ke TFLite float32 & int8, cek operator, cek selisih vs Keras.
  3. Header Arduino: cae_bp_model.h (float32 + int8), bp_cae_config.h (fs, koefisien filter,
     scaler Z-score), bp_selftest.h (sinyal uji 30 s + hasil yang diharapkan).
  4. Referensi Python dari pipeline di alat (bp_device_reference) dipakai untuk menghitung
     hasil self-test dan menguji pipeline jendela 30 s pada 40 subjek MIMIC II.

Output: ../ESP32_BP/export_<fs>Hz/
"""
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.integrate import simpson
from scipy.signal import butter, filtfilt, lfilter_zi, resample_poly
from sklearn.model_selection import train_test_split

HERE = Path(__file__).parent
OUT_ROOT = HERE.parent / "ESP32_BP"
FEATURES = ["HR", "SV", "PW", "PVI"]
N_SEG = 8
WINDOW_S, SKIP_S = 30, 2          # jendela alat 30 s, 2 s awal dibuang (filter alat belum stabil)
N_AVG = 5                         # paper: rata-rata 5 prediksi berturut-turut
THR_FRAC, REFRACTORY = 0.6, 0.33
SELFTEST_RECORD = "3000397"       # subjek normotensi, sinyal bersih


# ============================================================== model
def up2x2(z):
    """UpSampling2D(2x2) nearest = concat + reshape (static shape)."""
    _, h, w, c = z.shape
    z = tf.keras.ops.concatenate([z, z], axis=-1)            # (1,h,w,2c)
    z = tf.keras.ops.reshape(z, (1, h, 2 * w, c))            # duplikasi kolom
    z = tf.keras.ops.concatenate([z, z], axis=2)             # (1,h,4w,c)
    return tf.keras.ops.reshape(z, (1, 2 * h, 2 * w, c))     # duplikasi baris


def rebuild_fixed_batch(model):
    inp = tf.keras.Input((N_SEG, 4, 1), batch_size=1, name="input_8x4")
    x = inp
    for layer in model.layers[1:]:
        x = up2x2(x) if isinstance(layer, tf.keras.layers.UpSampling2D) else layer(x)
    return tf.keras.Model(inp, x, name="CAE_esp32")


def run_tflite(blob, X):
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    out = []
    for x in X:
        x = x[None].astype(np.float32)
        if i["dtype"] == np.int8:
            s, z = i["quantization"]
            x = np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
        it.set_tensor(i["index"], x)
        it.invoke()
        p = it.get_tensor(o["index"])[0]
        if o["dtype"] == np.int8:
            s, z = o["quantization"]
            p = (p.astype(np.float32) - z) * s
        out.append(p)
    ops = sorted({d["op_name"] for d in it._get_ops_details()} - {"DELEGATE"})
    return np.array(out), ops, i, o


# ============================================================== referensi pipeline alat
def detect_peaks_valleys(x, fs):
    cand = np.where((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]))[0] + 1
    w = 2 * fs
    n = len(x)
    lo = np.array([x[max(0, i - w // 2):min(n, i + w - w // 2)].min() for i in range(n)])
    hi = np.array([x[max(0, i - w // 2):min(n, i + w - w // 2)].max() for i in range(n)])
    cand = cand[x[cand] >= lo[cand] + THR_FRAC * (hi[cand] - lo[cand])]
    peaks = []
    for c in cand:
        if peaks and c - peaks[-1] < REFRACTORY * fs:
            if x[c] > x[peaks[-1]]:
                peaks[-1] = c
        else:
            peaks.append(c)
    peaks = np.array(peaks, int)
    valleys = np.array([p0 + np.argmin(x[p0:p1]) for p0, p1 in zip(peaks[:-1], peaks[1:])], int)
    return peaks, valleys


def half_width(x, v0, p, v1, fs):
    level = x[v0] + 0.5 * (x[p] - x[v0])
    left = np.where(x[v0:p + 1] < level)[0]
    right = np.where(x[p:v1 + 1] < level)[0]
    if len(left) == 0 or len(right) == 0:
        return np.nan
    i, j = v0 + left[-1], p + right[0]
    tl = i + (level - x[i]) / (x[i + 1] - x[i])
    tr = j - 1 + (x[j - 1] - level) / (x[j - 1] - x[j])
    return (tr - tl) / fs


def device_features(raw_window, fs, invert=True, return_segments=False):
    """Sama persis dengan bp_cae.h: input = jendela 30 s sinyal IR alat (belum dibalik).
    return_segments=True -> juga mengembalikan (v0, v1) tiap segmen, indeks relatif setelah skip."""
    x = -np.asarray(raw_window, float) if invert else np.asarray(raw_window, float)
    x = x[SKIP_S * fs:]
    x = x - x.mean()
    b_lp, a_lp = butter(2, 6, btype="low", fs=fs)
    b_hp, a_hp = butter(2, 0.5, btype="high", fs=fs)
    x = filtfilt(b_hp, a_hp, filtfilt(b_lp, a_lp, x))
    x = (x - x.min()) / (x.max() - x.min())
    peaks, valleys = detect_peaks_valleys(x, fs)
    rows, segs = [], []
    for k in range(len(valleys) - 1):
        v0, v1, p = valleys[k], valleys[k + 1], peaks[k + 1]
        pw = half_width(x, v0, p, v1, fs)
        if np.isnan(pw):
            continue
        rows.append([60 / ((peaks[k + 1] - peaks[k]) / fs), simpson(x[v0:v1 + 1], dx=1 / fs),
                     pw, (v1 - p) / fs])
        segs.append((v0, v1))
    if return_segments:
        return np.array(rows), x, peaks, valleys, segs
    return np.array(rows), x, peaks, valleys


def device_predict(feats, mean, scale, blob):
    if len(feats) < N_SEG:
        return None, None
    M = np.array([feats[i:i + N_SEG] for i in range(len(feats) - N_SEG + 1)])
    M = ((M - mean) / scale)[..., None].astype(np.float32)
    pred, *_ = run_tflite(blob, M)
    return pred, pred[-N_AVG:].mean(0)


def abp_ref(abp, fs_abp, n_beats=N_AVG):
    """SBP/DBP referensi = rata-rata 5 denyut ABP terakhir (label 5 matriks terakhir = segmen ke-8-nya)."""
    from scipy.signal import find_peaks
    pk, _ = find_peaks(abp, distance=int(0.33 * fs_abp), prominence=15)
    pk = pk[-(n_beats + 1):]
    sbp = abp[pk[1:]]
    dbp = [abp[a:b].min() for a, b in zip(pk[:-1], pk[1:])]
    return float(np.mean(sbp)), float(np.mean(dbp))


# ============================================================== header helpers
def c_array(name, data, per_line=16):
    hexes = [f"0x{b:02x}" for b in data]
    lines = [", ".join(hexes[i:i + per_line]) for i in range(0, len(hexes), per_line)]
    return (f"alignas(16) const unsigned char {name}[] = {{\n  " + ",\n  ".join(lines) +
            f"\n}};\nconst unsigned int {name}_len = {len(data)};\n")


def c_float(x):
    s = f"{x:.9g}"
    if "." not in s and "e" not in s and "n" not in s:   # "1" -> "1.0" (literal "1f" tidak valid di C++)
        s += ".0"
    return s + "f"


def f_array(name, v, per_line=8, ctype="float"):
    v = [c_float(x) for x in np.asarray(v, float)]
    lines = [", ".join(v[i:i + per_line]) for i in range(0, len(v), per_line)]
    return f"static const {ctype} {name}[{len(v)}] = {{\n  " + ",\n  ".join(lines) + "\n};\n"


class _Scaler:
    def __init__(self, mean, scale):
        self.mean_, self.scale_ = mean, scale


def main(fs):
    # model khusus alat (09_train_device_model.py): pra-pemrosesan identik dengan bp_cae.h
    res = HERE / f"results_device_{fs}Hz"
    out = OUT_ROOT / f"export_{fs}Hz"
    out.mkdir(parents=True, exist_ok=True)

    m2 = importlib.import_module("02_train_cae")        # metrics() & fmt()
    z = np.load(res / "split.npz")
    X_tr, X_te, y_te = z["X_tr"], z["X_te"], z["y_te"]
    sc = _Scaler(z["mean"], z["scale"])

    # ---------- model
    keras_model = tf.keras.models.load_model(res / "CAE.keras")
    fixed = rebuild_fixed_batch(keras_model)
    ref = keras_model.predict(X_te, verbose=0)
    assert np.abs(fixed.predict(X_te, batch_size=1, verbose=0) - ref).max() < 1e-3

    blob_f32 = tf.lite.TFLiteConverter.from_keras_model(fixed).convert()

    def rep():
        for i in range(0, len(X_tr), 10):
            yield [X_tr[i:i + 1]]
    conv = tf.lite.TFLiteConverter.from_keras_model(fixed)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    blob_i8 = conv.convert()

    report = {"fs": fs}
    for name, blob in [("float32", blob_f32), ("int8", blob_i8)]:
        p, ops, i, o = run_tflite(blob, X_te)
        r = m2.metrics(y_te, p)
        report[name] = dict(size_bytes=len(blob), ops=ops, max_abs_diff_vs_keras=float(np.abs(p - ref).max()),
                            SBP=m2.fmt(r["SBP"]), DBP=m2.fmt(r["DBP"]),
                            input_quant=[float(v) for v in i["quantization"]],
                            output_quant=[float(v) for v in o["quantization"]])
        (out / f"cae_bp_{name}.tflite").write_bytes(blob)
    print(json.dumps(report, indent=2))

    (out / "cae_bp_model.h").write_text(
        "// Model CAE estimasi SBP/DBP (Ali et al., ICM 2023), dilatih pada MIMIC II 40 subjek\n"
        "// Versi ALAT: fitur dihitung per jendela 30 s persis seperti bp_cae.h (09_train_device_model.py)\n"
        f"// PPG {fs} Hz. Input [1,8,4,1] = 8 segmen x [HR, SV, PW, PVI] (Z-score). Output [1,2] = SBP, DBP (mmHg)\n"
        "// UpSampling2D direalisasikan sebagai Concatenation+Reshape (identik, kompatibel TFLite Micro).\n"
        "#pragma once\n#include <stdint.h>\n\n"
        f"// float32: {len(blob_f32)} bytes | test {report['float32']['SBP']} / {report['float32']['DBP']} mmHg\n"
        + c_array("cae_bp_model_f32", blob_f32) +
        f"\n// int8: {len(blob_i8)} bytes | test {report['int8']['SBP']} / {report['int8']['DBP']} mmHg\n"
        + c_array("cae_bp_model_int8", blob_i8), encoding="utf-8")

    # ---------- konfigurasi pra-pemrosesan
    b_lp, a_lp = butter(2, 6, btype="low", fs=fs)
    b_hp, a_hp = butter(2, 0.5, btype="high", fs=fs)
    cfg = [
        "// Konfigurasi pra-pemrosesan BP-CAE (dihasilkan otomatis oleh CAE_experiment/08_export_esp32.py)",
        "#pragma once", "",
        f"#define BP_FS                {fs}",
        f"#define BP_WINDOW_SECONDS    {WINDOW_S}",
        f"#define BP_SKIP_SECONDS      {SKIP_S}",
        f"#define BP_N_SEG             {N_SEG}",
        f"#define BP_N_AVG             {N_AVG}",
        f"#define BP_THR_FRAC          {THR_FRAC}f",
        f"#define BP_REFRACTORY_S      {REFRACTORY}f", "",
        "// Butterworth orde 2 (scipy.signal.butter), dipakai dua arah (filtfilt)",
        f_array("BP_LP_B", b_lp, ctype="float"), f_array("BP_LP_A", a_lp, ctype="float"),
        f_array("BP_LP_ZI", lfilter_zi(b_lp, a_lp), ctype="float"),
        f_array("BP_HP_B", b_hp, ctype="float"), f_array("BP_HP_A", a_hp, ctype="float"),
        f_array("BP_HP_ZI", lfilter_zi(b_hp, a_hp), ctype="float"),
        "// Z-score fitur [HR, SV, PW, PVI] dari data latih (split 80/20, seed 42)",
        f_array("BP_FEAT_MEAN", sc.mean_), f_array("BP_FEAT_SCALE", sc.scale_),
    ]
    (out / "bp_cae_config.h").write_text("\n".join(cfg), encoding="utf-8")

    # ---------- self-test: 30 s sinyal MIMIC II, dibalik agar menyerupai IR mentah MAX30102
    d = np.loadtxt(HERE.parent / "MIMIC2_40subjek" / "data" / f"{SELFTEST_RECORD}.csv", delimiter=",", skiprows=1)
    ppg = d[:WINDOW_S * 125, 1]
    if fs != 125:
        ppg = resample_poly(ppg, fs, 125, padtype="line")
    raw_ir = (-ppg).astype(np.float32)            # simulasi polaritas MAX30102
    feats, xs, pk, vl = device_features(raw_ir, fs)
    # deteksi puncak referensi alat harus identik dengan skrip training (01)
    os.environ["CAE_FS"] = str(fs)
    p1 = importlib.reload(importlib.import_module("01_preprocess_features"))
    pk1, vl1 = p1.detect_peaks_valleys(xs)
    assert np.array_equal(pk, pk1) and np.array_equal(vl, vl1), "deteksi puncak berbeda dengan 01"
    pred, final = device_predict(feats, sc.mean_, sc.scale_, blob_f32)
    pred8, final8 = device_predict(feats, sc.mean_, sc.scale_, blob_i8)
    abp = d[:WINDOW_S * 125, 2]
    st = [
        f"// Self-test: record MIMIC II {SELFTEST_RECORD}, 30 s pertama, PPG {fs} Hz dikali -1",
        "// Nilai harapan dihitung oleh referensi Python (08_export_esp32.py) dengan langkah yang sama.",
        "#pragma once", "",
        f"#define BP_SELFTEST_N            {len(raw_ir)}",
        f"#define BP_SELFTEST_N_SEGMENTS   {len(feats)}",
        f"#define BP_SELFTEST_SBP_F32      {final[0]:.3f}f",
        f"#define BP_SELFTEST_DBP_F32      {final[1]:.3f}f",
        f"#define BP_SELFTEST_SBP_INT8     {final8[0]:.3f}f",
        f"#define BP_SELFTEST_DBP_INT8     {final8[1]:.3f}f",
        f"// referensi ABP 5 denyut terakhir jendela ini: SBP {abp_ref(abp, 125)[0]:.1f} / DBP {abp_ref(abp, 125)[1]:.1f} mmHg",
        f_array("BP_SELFTEST_FEAT0", feats[0]),
        f_array("BP_SELFTEST_SIGNAL", raw_ir, per_line=10),
    ]
    (out / "bp_selftest.h").write_text("\n".join(st), encoding="utf-8")
    print(f"Self-test {fs} Hz: {len(feats)} segmen, {len(pred)} matriks, "
          f"prediksi f32 {final.round(2)}, int8 {final8.round(2)}")

    # ---------- evaluasi pipeline jendela 30 s pada 40 subjek (sanity check: sebagian besar
    #            matriks ini ikut data latih, jadi angka ini hanya memastikan pipeline konsisten)
    subj = pd.read_csv(HERE.parent / "MIMIC2_40subjek" / "subjects_40.csv", dtype={"record": str})
    rows = []
    for rec in subj.record:
        d = np.loadtxt(HERE.parent / "MIMIC2_40subjek" / "data" / f"{rec}.csv", delimiter=",", skiprows=1)
        for w0 in (0, 30, 60, 90):                         # 4 jendela 30 s per subjek
            seg = d[w0 * 125:(w0 + WINDOW_S) * 125]
            ppg = seg[:, 1] if fs == 125 else resample_poly(seg[:, 1], fs, 125, padtype="line")
            f, *_ = device_features(-ppg, fs)
            _, fin = device_predict(f, sc.mean_, sc.scale_, blob_f32)
            if fin is None:
                continue
            sbp_r, dbp_r = abp_ref(seg[:, 2], 125)
            rows.append(dict(record=rec, start_s=w0, n_seg=len(f), SBP_pred=fin[0], DBP_pred=fin[1],
                             SBP_ref=sbp_r, DBP_ref=dbp_r))
    ev = pd.DataFrame(rows)
    ev.to_csv(out / "eval_window30s_40subjek.csv", index=False)
    print(f"Pipeline 30 s ({len(ev)} jendela): MAE SBP {np.abs(ev.SBP_pred - ev.SBP_ref).mean():.2f}, "
          f"DBP {np.abs(ev.DBP_pred - ev.DBP_ref).mean():.2f} mmHg")
    json.dump(report, open(out / "export_report.json", "w"), indent=2)


if __name__ == "__main__":
    for fs in [int(a) for a in sys.argv[1:]] or [125, 50]:
        main(fs)
