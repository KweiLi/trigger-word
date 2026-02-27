"""End-to-end orchestrator for the Hey Merfy wake word training pipeline.

Runs all steps in order:
  1. Generate positive TTS clips
  2. Download negative datasets
  3. Compute audio embeddings
  4. Train the PyTorch model
  5. Export to ONNX + TFLite
  6. Evaluate

Usage:
    python run_all.py              # run everything
    python run_all.py --from 3     # resume from step 3
    python run_all.py --only 1     # run only step 1
"""

import argparse
import subprocess
import sys
import time

STEPS = [
    ("01_generate_positive.py", "Generate positive 'Hey Merfy' clips"),
    ("02_download_negative.py", "Download negative datasets"),
    ("03_compute_features.py", "Compute audio embeddings"),
    ("04_train_model.py", "Train PyTorch model"),
    ("05_export_model.py", "Export ONNX + TFLite"),
    ("06_evaluate.py", "Evaluate model"),
]


def run_step(script: str, description: str, step_num: int) -> bool:
    """Run a single pipeline step. Returns True on success."""
    print(f"\n{'=' * 70}")
    print(f"  Step {step_num}/{len(STEPS)}: {description}")
    print(f"  Script: {script}")
    print(f"{'=' * 70}\n")

    t0 = time.time()
    result = subprocess.run([sys.executable, script])
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"\n  FAILED (exit code {result.returncode}) after {elapsed:.1f}s")
        return False

    print(f"\n  Completed in {elapsed:.1f}s")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Hey Merfy training pipeline")
    parser.add_argument(
        "--from", dest="from_step", type=int, default=1,
        help="Start from this step number (1-6)",
    )
    parser.add_argument(
        "--only", type=int, default=None,
        help="Run only this step number (1-6)",
    )
    args = parser.parse_args()

    print("Hey Merfy Wake Word Training Pipeline")
    print("=" * 70)

    total_t0 = time.time()
    failed = False

    for i, (script, desc) in enumerate(STEPS, start=1):
        if args.only is not None and i != args.only:
            continue
        if i < args.from_step:
            print(f"  Skipping step {i}: {desc}")
            continue

        if not run_step(script, desc, i):
            failed = True
            print(f"\nPipeline stopped at step {i}.")
            break

    total_elapsed = time.time() - total_t0
    print(f"\n{'=' * 70}")
    print(f"  Total elapsed: {total_elapsed / 60:.1f} minutes")

    if not failed:
        # Final summary
        import config
        print(f"\n  Output files:")
        for p in [config.ONNX_PATH, config.TFLITE_PATH, config.TFLITE_FP16_PATH]:
            if p.exists():
                size_kb = p.stat().st_size / 1024
                print(f"    {p.name}: {size_kb:.1f} KB")
        print(f"\n  Pipeline completed successfully!")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
