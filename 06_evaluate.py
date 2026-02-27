"""Evaluate the trained Hey Merfy model.

1. Sanity-check on a synthetic test clip (held-out TTS voice)
2. False-accept rate test on the Santa Barbara Corpus (~1 hr speech)
3. Test both ONNX and TFLite models
"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import openwakeword
import openwakeword.metrics

import config


def evaluate_onnx() -> None:
    """Evaluate the ONNX model via the openWakeWord inference engine."""
    print("── ONNX Model Evaluation ──────────────────────────────────────")

    oww = openwakeword.Model(
        wakeword_models=[str(config.ONNX_PATH)],
        enable_speex_noise_suppression=False,
        vad_threshold=0.5,
    )

    # ── Sanity test on a generated positive clip ─────────────────────────
    positive_clips = sorted(config.POSITIVE_DIR.glob("*.wav"))
    if positive_clips:
        # Use a clip from near the end (likely a less-common voice)
        test_clip = positive_clips[-1]
        print(f"  Sanity test clip: {test_clip.name}")
        scores = oww.predict_clip(str(test_clip))
        max_score = max(s[config.MODEL_NAME] for s in scores)
        print(f"  Max score on positive clip: {max_score:.4f}")
        if max_score >= config.DETECTION_THRESHOLD:
            print("  ✓ Positive clip detected correctly")
        else:
            print("  ✗ Positive clip NOT detected – model may need more data")

    # ── False-accept rate on Santa Barbara Corpus ────────────────────────
    if config.SANTA_BARBARA_PATH.exists():
        print(f"\n  False-accept rate test on Santa Barbara Corpus …")
        scores = oww.predict_clip(str(config.SANTA_BARBARA_PATH))

        score_values = [s[config.MODEL_NAME] for s in scores]
        false_accepts = openwakeword.metrics.get_false_positives(
            score_values, threshold=config.DETECTION_THRESHOLD
        )

        # Santa Barbara clip ≈ 1 hour
        print(f"  False accepts: {false_accepts}")
        print(f"  False-accept rate per hour: {false_accepts / 1:.1f}")

        # Plot scores
        plt.figure(figsize=(12, 3))
        plt.plot(score_values, linewidth=0.5)
        plt.ylim(0, 1)
        plt.title("ONNX – Santa Barbara Corpus Scores")
        plt.xlabel("Frame")
        plt.ylabel("Score")
        plt.savefig(
            str(config.MODELS_DIR / "eval_onnx_santa_barbara.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()
        print(f"  Saved plot → {config.MODELS_DIR / 'eval_onnx_santa_barbara.png'}")
    else:
        print("  Santa Barbara clip not found – skipping false-accept test")


def evaluate_tflite() -> None:
    """Quick inference sanity check with the TFLite model."""
    print("\n── TFLite Model Evaluation ────────────────────────────────────")

    if not config.TFLITE_PATH.exists():
        print("  TFLite model not found – skipping")
        return

    import tensorflow as tf

    interp = tf.lite.Interpreter(model_path=str(config.TFLITE_PATH))
    interp.allocate_tensors()
    input_details = interp.get_input_details()
    output_details = interp.get_output_details()

    input_shape = input_details[0]["shape"]
    print(f"  TFLite input shape: {input_shape}")

    # Run a few random inputs to confirm it doesn't crash
    for i in range(5):
        dummy = np.random.randn(*input_shape).astype(np.float32)
        interp.set_tensor(input_details[0]["index"], dummy)
        interp.invoke()
        out = interp.get_tensor(output_details[0]["index"])
        score = float(out.flatten()[0])
        print(f"  Random input {i + 1}: score={score:.4f}")

    # Test with zeros (should score low)
    zeros = np.zeros(input_shape, dtype=np.float32)
    interp.set_tensor(input_details[0]["index"], zeros)
    interp.invoke()
    zero_score = float(interp.get_tensor(output_details[0]["index"]).flatten()[0])
    print(f"  Zero input: score={zero_score:.4f}")

    size_kb = config.TFLITE_PATH.stat().st_size / 1024
    print(f"  Model size: {size_kb:.1f} KB")


def main() -> int:
    evaluate_onnx()
    evaluate_tflite()
    print("\nEvaluation complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
