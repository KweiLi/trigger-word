"""Download negative datasets: FMA music, FSD50k noise, Common Voice 11 speech,
and the Santa Barbara Corpus evaluation clip."""

import io
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import requests
import scipy.io.wavfile
from tqdm import tqdm

import config


def download_and_extract_zip(url: str, dest_dir: Path, label: str) -> None:
    """Download a ZIP from *url* and extract into *dest_dir*."""
    if dest_dir.exists() and any(dest_dir.iterdir()):
        print(f"  {label}: already exists at {dest_dir} – skipping download")
        return

    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"  {label}: downloading {url} …")
    resp = requests.get(url, stream=True, timeout=600)
    resp.raise_for_status()

    total = int(resp.headers.get("content-length", 0))
    buf = io.BytesIO()
    with tqdm(total=total, unit="B", unit_scale=True, desc=f"  {label}") as pbar:
        for chunk in resp.iter_content(chunk_size=1 << 16):
            buf.write(chunk)
            pbar.update(len(chunk))

    print(f"  {label}: extracting …")
    buf.seek(0)
    with zipfile.ZipFile(buf) as zf:
        zf.extractall(dest_dir.parent)  # ZIPs already contain their folder name
    print(f"  {label}: done")


def download_file(url: str, dest: Path, label: str) -> None:
    """Download a single file."""
    if dest.exists():
        print(f"  {label}: already exists at {dest} – skipping download")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  {label}: downloading {url} …")
    resp = requests.get(url, stream=True, timeout=600)
    resp.raise_for_status()

    total = int(resp.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=f"  {label}") as pbar:
        for chunk in resp.iter_content(chunk_size=1 << 16):
            f.write(chunk)
            pbar.update(len(chunk))
    print(f"  {label}: done")


def download_common_voice() -> None:
    """Stream first N clips from a Common Voice speech dataset and save as WAV.

    Tries Common Voice 11 first; if that fails (requires HF auth / agreement),
    falls back to the LibriSpeech-clean-100 test split which is openly available.
    """
    if config.CV11_DIR.exists() and len(list(config.CV11_DIR.glob("*.wav"))) >= config.CV11_LIMIT:
        print(f"  Speech data: already have {config.CV11_LIMIT}+ clips – skipping")
        return

    import datasets as hf_datasets

    config.CV11_DIR.mkdir(parents=True, exist_ok=True)

    # Try multiple speech datasets in order of preference
    dataset_options = [
        # Common Voice 11 — requires HF agreement / auth
        {"path": config.CV11_DATASET, "name": config.CV11_LANG, "split": config.CV11_SPLIT},
        # LibriSpeech clean test — openly available
        {"path": "openslr/librispeech_asr", "name": "clean", "split": "test"},
        # LibriSpeech other test
        {"path": "openslr/librispeech_asr", "name": "other", "split": "test"},
    ]

    cv_iter = None
    for opts in dataset_options:
        ds_name = opts["path"]
        try:
            print(f"  Trying dataset: {ds_name} ({opts.get('name', '')}) …")
            cv = hf_datasets.load_dataset(
                opts["path"],
                name=opts.get("name"),
                split=opts["split"],
                streaming=True,
            )
            cv = cv.cast_column("audio", hf_datasets.Audio(sampling_rate=config.SAMPLE_RATE))
            cv_iter = iter(cv)
            print(f"  Using {ds_name}")
            break
        except Exception as e:
            print(f"  {ds_name} unavailable: {e}")
            continue

    if cv_iter is None:
        print("  WARNING: Could not access any speech dataset. Skipping CV clips.")
        print("  Training will use FMA + FSD50k for negative data (1200 clips).")
        return

    for i in tqdm(range(config.CV11_LIMIT), desc="  Speech clips"):
        try:
            example = next(cv_iter)
        except StopIteration:
            print(f"  Speech dataset: exhausted at {i} clips")
            break

        # Use 'path' if available, otherwise use index as filename
        if "path" in example and example["path"]:
            stem = Path(example["path"]).stem
        else:
            stem = f"clip_{i:06d}"
        output = config.CV11_DIR / f"{stem}.wav"
        if output.exists():
            continue

        audio_array = example["audio"]["array"]
        # Ensure mono
        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=-1)
        wav_data = (audio_array * 32767).astype(np.int16)
        scipy.io.wavfile.write(str(output), config.SAMPLE_RATE, wav_data)

    total = len(list(config.CV11_DIR.glob("*.wav")))
    print(f"  Common Voice 11: {total} clips on disk")


def main() -> int:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Step 1/4: FMA music sample")
    download_and_extract_zip(config.FMA_URL, config.FMA_DIR, "FMA")

    print("Step 2/4: FSD50k noise sample")
    download_and_extract_zip(config.FSD50K_URL, config.FSD50K_DIR, "FSD50k")

    print("Step 3/4: Common Voice 11 speech clips")
    download_common_voice()

    print("Step 4/4: Santa Barbara Corpus test clip")
    download_file(config.SANTA_BARBARA_URL, config.SANTA_BARBARA_PATH, "Santa Barbara")

    print("\nAll negative data ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
