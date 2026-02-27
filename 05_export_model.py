"""Export the trained PyTorch model to ONNX, then convert to TFLite.

Pipeline:
  - PyTorch → ONNX via torch.onnx.export
  - PyTorch → TFLite by rebuilding the same FCN in TensorFlow and
    copying weights (avoids onnx2tf version-conflict headaches)
  - Optionally produces a float16-quantized TFLite variant
"""

import importlib
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch

import config

# 04_train_model.py starts with a digit, so we import via importlib
_train_mod = importlib.import_module("04_train_model")
build_model = _train_mod.build_model


def load_pytorch_model() -> tuple[torch.nn.Module, tuple[int, ...]]:
    """Load the trained PyTorch model and return (model, input_shape)."""
    input_shape_arr = np.load(str(config.MODELS_DIR / "model_input_shape.npy"))
    input_shape = tuple(int(x) for x in input_shape_arr)  # (1, timesteps, features)

    input_dim = input_shape[1] * input_shape[2]
    model = build_model(input_dim)
    model.load_state_dict(torch.load(str(config.TORCH_STATE_DICT_PATH), weights_only=True))
    model.eval()
    return model, input_shape


def export_onnx(model: torch.nn.Module, input_shape: tuple[int, ...]) -> None:
    """Export PyTorch model to ONNX."""
    print("── Exporting to ONNX ──────────────────────────────────────────")
    dummy = torch.zeros(input_shape)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(config.ONNX_PATH),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17,
    )
    onnx_model = onnx.load(str(config.ONNX_PATH))
    onnx.checker.check_model(onnx_model)
    size_kb = config.ONNX_PATH.stat().st_size / 1024
    print(f"  Saved → {config.ONNX_PATH}  ({size_kb:.1f} KB)")


def convert_to_tflite(pt_model: torch.nn.Module, input_shape: tuple[int, ...]) -> None:
    """Rebuild the FCN in TensorFlow, copy weights from PyTorch, and convert to TFLite."""
    print("\n── Converting to TFLite ───────────────────────────────────────")
    import tensorflow as tf

    d = config.LAYER_DIM

    # Rebuild the identical architecture in Keras (no dropout — it's a no-op at inference)
    tf_model = tf.keras.Sequential([
        tf.keras.layers.InputLayer(shape=(input_shape[1], input_shape[2])),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(d),
        tf.keras.layers.LayerNormalization(),
        tf.keras.layers.ReLU(),
        tf.keras.layers.Dense(d),
        tf.keras.layers.LayerNormalization(),
        tf.keras.layers.ReLU(),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    tf_model.build(input_shape=(None, input_shape[1], input_shape[2]))

    # Extract PyTorch state dict and copy weights dynamically
    sd = pt_model.state_dict()

    # Find PyTorch layer indices for Linear and LayerNorm layers
    linear_keys = sorted(set(k.split(".")[0] for k in sd if "weight" in k and k.split(".")[0].isdigit()))
    # Separate Linear layers (have 2D weights) from LayerNorm (have 1D weights)
    pt_dense_indices = [k for k in linear_keys if sd[f"{k}.weight"].dim() == 2]
    pt_ln_indices = [k for k in linear_keys if sd[f"{k}.weight"].dim() == 1]

    # Keras layers with weights
    keras_dense = [l for l in tf_model.layers if isinstance(l, tf.keras.layers.Dense)]
    keras_ln = [l for l in tf_model.layers if isinstance(l, tf.keras.layers.LayerNormalization)]

    # Copy Dense weights (PyTorch stores (out, in), Keras stores (in, out))
    for pt_idx, keras_layer in zip(pt_dense_indices, keras_dense):
        keras_layer.set_weights([sd[f"{pt_idx}.weight"].numpy().T, sd[f"{pt_idx}.bias"].numpy()])

    # Copy LayerNorm weights (gamma, beta)
    for pt_idx, keras_layer in zip(pt_ln_indices, keras_ln):
        keras_layer.set_weights([sd[f"{pt_idx}.weight"].numpy(), sd[f"{pt_idx}.bias"].numpy()])

    # Sanity check TF model output
    dummy_np = np.random.randn(1, input_shape[1], input_shape[2]).astype(np.float32)
    tf_out = tf_model(dummy_np).numpy().flatten()
    with torch.no_grad():
        pt_out = pt_model(torch.from_numpy(dummy_np)).numpy().flatten()
    print(f"  TF vs PT sanity check: {np.allclose(tf_out, pt_out, atol=1e-5)}")

    # Convert to TFLite (float32)
    converter = tf.lite.TFLiteConverter.from_keras_model(tf_model)
    tflite_model = converter.convert()
    with open(str(config.TFLITE_PATH), "wb") as f:
        f.write(tflite_model)
    size_kb = config.TFLITE_PATH.stat().st_size / 1024
    print(f"  Saved → {config.TFLITE_PATH}  ({size_kb:.1f} KB)")

    # Float16 quantization
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(tf_model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        fp16_model = converter.convert()
        with open(str(config.TFLITE_FP16_PATH), "wb") as f:
            f.write(fp16_model)
        size_kb_fp16 = config.TFLITE_FP16_PATH.stat().st_size / 1024
        print(f"  Saved FP16 → {config.TFLITE_FP16_PATH}  ({size_kb_fp16:.1f} KB)")
    except Exception as e:
        print(f"  [WARN] FP16 quantization skipped: {e}")


def validate_outputs(model: torch.nn.Module, input_shape: tuple[int, ...]) -> None:
    """Check that PyTorch, ONNX, and TFLite all produce matching outputs."""
    print("\n── Validating outputs ─────────────────────────────────────────")
    import tensorflow as tf

    dummy = np.random.randn(*input_shape).astype(np.float32)

    # PyTorch
    with torch.no_grad():
        pt_out = model(torch.from_numpy(dummy)).numpy().flatten()

    # ONNX
    sess = ort.InferenceSession(str(config.ONNX_PATH))
    onnx_out = sess.run(None, {"input": dummy})[0].flatten()

    # TFLite
    interp = tf.lite.Interpreter(model_path=str(config.TFLITE_PATH))
    interp.allocate_tensors()
    input_details = interp.get_input_details()
    output_details = interp.get_output_details()
    interp.set_tensor(input_details[0]["index"], dummy)
    interp.invoke()
    tflite_out = interp.get_tensor(output_details[0]["index"]).flatten()

    print(f"  PyTorch : {pt_out}")
    print(f"  ONNX    : {onnx_out}")
    print(f"  TFLite  : {tflite_out}")

    atol = 1e-4
    pt_onnx_ok = np.allclose(pt_out, onnx_out, atol=atol)
    onnx_tfl_ok = np.allclose(onnx_out, tflite_out, atol=atol)
    print(f"  PyTorch↔ONNX   match (atol={atol}): {pt_onnx_ok}")
    print(f"  ONNX↔TFLite    match (atol={atol}): {onnx_tfl_ok}")

    if not (pt_onnx_ok and onnx_tfl_ok):
        print("  WARNING: outputs diverge beyond tolerance – inspect manually")


def main() -> int:
    model, input_shape = load_pytorch_model()
    export_onnx(model, input_shape)
    convert_to_tflite(model, input_shape)
    validate_outputs(model, input_shape)
    print("\nExport complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
