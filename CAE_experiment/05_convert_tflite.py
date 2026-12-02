"""
Langkah 5: Konversi model CAE Keras -> TensorFlow Lite -> array C (header .h)
(Ali et al., ICM 2023, Bagian III.5 / Fig. 1). Dibuat dua versi:
  - float32 (sesuai paper)
  - int8 full-integer quantization (opsional, untuk mikrokontroler dengan RAM kecil)
Akurasi kedua versi dievaluasi ulang pada test set yang sama.
"""
import importlib

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

m = importlib.import_module("02_train_cae")
OUT = m.OUT

df = pd.read_csv(m.FEAT_FILE)
X, y, _ = m.build_matrices(df)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=m.SEED, shuffle=True)
X_tr, X_te, _ = m.scale(X_tr, X_te)

model = tf.keras.models.load_model(OUT / "CAE.keras")


def to_c_array(data, name):
    hexes = ", ".join(f"0x{b:02x}" for b in data)
    return (f"// Model CAE BP (TFLite) - {len(data)} bytes\n"
            f"alignas(16) const unsigned char {name}[] = {{\n{hexes}\n}};\n"
            f"const unsigned int {name}_len = {len(data)};\n")


def run_tflite(blob, X):
    interp = tf.lite.Interpreter(model_content=blob)
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    preds = []
    for x in X:
        x = x[None]
        if inp["dtype"] == np.int8:
            s, z = inp["quantization"]
            x = np.round(x / s + z).astype(np.int8)
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        p = interp.get_tensor(out["index"])
        if out["dtype"] == np.int8:
            s, z = out["quantization"]
            p = (p.astype(np.float32) - z) * s
        preds.append(p[0])
    return np.array(preds)


# float32
conv = tf.lite.TFLiteConverter.from_keras_model(model)
blob_f32 = conv.convert()

# int8 penuh
def rep_data():
    for i in range(0, len(X_tr), 10):
        yield [X_tr[i:i + 1]]

conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = rep_data
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.int8
conv.inference_output_type = tf.int8
blob_i8 = conv.convert()

rows = []
keras_pred = model.predict(X_te, verbose=0)
for name, blob, pred in [("Keras float32", None, keras_pred),
                         ("TFLite float32", blob_f32, None),
                         ("TFLite int8", blob_i8, None)]:
    if blob is not None:
        pred = run_tflite(blob, X_te)
        fname = "cae_bp_" + ("f32" if "float" in name else "int8")
        (OUT / f"{fname}.tflite").write_bytes(blob)
        (OUT / f"{fname}.h").write_text(to_c_array(blob, fname))
    r = m.metrics(y_te, pred)
    rows.append(dict(model=name, size_KB=round(len(blob) / 1024, 1) if blob else None,
                     SBP=m.fmt(r["SBP"]), DBP=m.fmt(r["DBP"])))

res = pd.DataFrame(rows)
print(res.to_string(index=False))
res.to_csv(OUT / "tflite_comparison.csv", index=False)
