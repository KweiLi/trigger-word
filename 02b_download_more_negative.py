"""Download additional negative speech data from LibriSpeech splits."""

import sys
from pathlib import Path

import numpy as np
import scipy.io.wavfile
from tqdm import tqdm

import config


def download_librispeech_split(name: str, split: str, limit: int = 5000) -> int:
    """Download clips from a LibriSpeech split. Returns count of clips saved."""
    import datasets as hf_datasets

    output_dir = config.CV11_DIR  # reuse same dir for all speech clips
    output_dir.mkdir(parents=True, exist_ok=True)

    tag = f"{name}/{split}"
    print(f"  Streaming {tag} (up to {limit} clips) …")

    try:
        ds = hf_datasets.load_dataset(
            "openslr/librispeech_asr",
            name=name,
            split=split,
            streaming=True,
        )
        ds = ds.cast_column("audio", hf_datasets.Audio(sampling_rate=config.SAMPLE_RATE))
    except Exception as e:
        print(f"  {tag} unavailable: {e}")
        return 0

    count = 0
    for i, example in enumerate(tqdm(ds, total=limit, desc=f"  {tag}")):
        if i >= limit:
            break

        if "id" in example:
            stem = str(example["id"])
        elif "path" in example and example["path"]:
            stem = Path(example["path"]).stem
        else:
            stem = f"{name}_{split}_{i:06d}"

        output = output_dir / f"{stem}.wav"
        if output.exists():
            continue

        audio_array = example["audio"]["array"]
        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=-1)
        wav_data = (audio_array * 32767).astype(np.int16)
        scipy.io.wavfile.write(str(output), config.SAMPLE_RATE, wav_data)
        count += 1

    print(f"  {tag}: saved {count} new clips")
    return count


def main() -> int:
    total_before = len(list(config.CV11_DIR.glob("*.wav"))) if config.CV11_DIR.exists() else 0
    print(f"Speech clips before: {total_before}")

    # Download additional splits
    splits_to_fetch = [
        ("other", "test", 5000),
        ("clean", "validation", 5000),
        ("other", "validation", 5000),
        ("clean", "train.100", 10000),
    ]

    for name, split, limit in splits_to_fetch:
        download_librispeech_split(name, split, limit)

    total_after = len(list(config.CV11_DIR.glob("*.wav")))
    print(f"\nSpeech clips after: {total_after} (+{total_after - total_before})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
