"""Compute openWakeWord audio embeddings for positive and negative clips.

Saves pre-computed feature arrays as .npy files so that training only needs
to operate on compact embedding vectors rather than raw audio.
"""

import sys

import numpy as np
from numpy.lib.format import open_memmap
from tqdm import tqdm

import datasets as hf_datasets
import openwakeword
import openwakeword.data
import openwakeword.utils

import config


def compute_negative_features() -> None:
    """Embed all negative audio clips and save to a memory-mapped .npy file."""
    print("── Negative features ──────────────────────────────────────────")

    if config.NEGATIVE_FEATURES_FILE.exists():
        existing = np.load(str(config.NEGATIVE_FEATURES_FILE))
        if existing.shape[0] > 0:
            print(f"  Already computed ({existing.shape}) – skipping")
            return

    negative_dirs = [
        str(config.FMA_DIR),
        str(config.FSD50K_DIR),
        str(config.CV11_DIR),
    ]

    print("  Filtering audio paths …")
    negative_clips, negative_durations = openwakeword.data.filter_audio_paths(
        negative_dirs,
        min_length_secs=config.MIN_NEGATIVE_LENGTH,
        max_length_secs=config.MAX_NEGATIVE_LENGTH,
        duration_method="header",
    )
    print(
        f"  {len(negative_clips)} clips after filtering, "
        f"~{sum(negative_durations) // 3600:.0f} hours"
    )

    # Create AudioFeatures helper
    F = openwakeword.utils.AudioFeatures()

    # Load audio via HuggingFace datasets for efficient batched decoding
    audio_dataset = hf_datasets.Dataset.from_dict({"audio": negative_clips})
    audio_dataset = audio_dataset.cast_column(
        "audio", hf_datasets.Audio(sampling_rate=config.SAMPLE_RATE)
    )

    clip_samples = config.SAMPLE_RATE * config.CLIP_WINDOW_SECONDS
    N_total = int(sum(negative_durations) // config.CLIP_WINDOW_SECONDS)
    n_cols = F.get_embedding_shape(config.CLIP_WINDOW_SECONDS)

    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    output_file = str(config.NEGATIVE_FEATURES_FILE)
    fp = open_memmap(
        output_file, mode="w+", dtype=np.float32, shape=(N_total, n_cols[0], n_cols[1])
    )

    row = 0
    batch_size = config.FEATURE_BATCH_SIZE
    for i in tqdm(
        np.arange(0, audio_dataset.num_rows, batch_size), desc="  Neg embeddings"
    ):
        wav_data = [
            (j["array"] * 32767).astype(np.int16)
            for j in audio_dataset[int(i) : int(i) + batch_size]["audio"]
        ]
        wav_data = openwakeword.data.stack_clips(
            wav_data, clip_size=clip_samples
        ).astype(np.int16)

        features = F.embed_clips(
            x=wav_data,
            batch_size=config.EMBEDDING_BATCH_SIZE,
            ncpu=config.EMBEDDING_NCPU,
        )

        if row + features.shape[0] > N_total:
            remaining = N_total - row
            fp[row : row + remaining, :, :] = features[:remaining, :, :]
            fp.flush()
            break
        else:
            fp[row : row + features.shape[0], :, :] = features
            row += features.shape[0]
            fp.flush()

    openwakeword.data.trim_mmap(output_file)
    print(f"  Saved → {config.NEGATIVE_FEATURES_FILE}")


def compute_positive_features() -> None:
    """Embed positive clips with jitter + background mixing, save to .npy."""
    print("\n── Positive features ──────────────────────────────────────────")

    positive_clips, durations = openwakeword.data.filter_audio_paths(
        [str(config.POSITIVE_DIR)],
        min_length_secs=config.MIN_POSITIVE_LENGTH,
        max_length_secs=config.MAX_POSITIVE_LENGTH,
        duration_method="header",
    )
    print(f"  {len(positive_clips)} positive clips after filtering")

    if len(positive_clips) == 0:
        print("  ERROR: No positive clips found. Run 01_generate_positive.py first.")
        sys.exit(1)

    # Also need negative clips for background mixing
    negative_clips, _ = openwakeword.data.filter_audio_paths(
        [str(config.FMA_DIR), str(config.FSD50K_DIR), str(config.CV11_DIR)],
        min_length_secs=config.MIN_NEGATIVE_LENGTH,
        max_length_secs=config.MAX_NEGATIVE_LENGTH,
        duration_method="header",
    )

    F = openwakeword.utils.AudioFeatures()

    sr = config.SAMPLE_RATE
    total_length = sr * config.CLIP_WINDOW_SECONDS

    # Compute start positions with jitter so clip ends near window end
    # Clamp to 0 so very long clips don't get negative start indices
    jitters = (np.random.uniform(0, config.POSITIVE_JITTER_MAX, len(positive_clips)) * sr).astype(np.int32)
    starts = [max(0, total_length - (int(np.ceil(d * sr)) + j)) for d, j in zip(durations, jitters)]

    mixing_generator = openwakeword.data.mix_clips_batch(
        foreground_clips=positive_clips,
        background_clips=negative_clips,
        combined_size=total_length,
        batch_size=config.POSITIVE_MIX_BATCH_SIZE,
        snr_low=config.SNR_LOW,
        snr_high=config.SNR_HIGH,
        start_index=starts,
        volume_augmentation=True,
    )

    N_total = len(positive_clips)
    n_cols = F.get_embedding_shape(config.CLIP_WINDOW_SECONDS)

    # Accumulate in memory instead of memmap to avoid flush/sync issues
    all_features = []
    row = 0
    for batch in tqdm(
        mixing_generator,
        total=N_total // config.POSITIVE_MIX_BATCH_SIZE,
        desc="  Pos embeddings",
    ):
        wav_batch, _, _ = batch

        # Guard against empty or 1D batches at the tail
        if wav_batch.ndim < 2 or wav_batch.shape[0] == 0:
            continue

        features = F.embed_clips(wav_batch, batch_size=256)

        # Verify this batch produced non-zero features
        if np.all(features == 0):
            print(f"\n  WARNING: batch at row {row} produced all-zero features "
                  f"(wav range=[{wav_batch.min()},{wav_batch.max()}])")

        remaining = N_total - row
        n_take = min(features.shape[0], remaining)
        all_features.append(features[:n_take])
        row += n_take

        if row >= N_total:
            break

    # Stack and verify
    result = np.concatenate(all_features, axis=0)
    print(f"  Computed {result.shape[0]} feature vectors")
    print(f"  Feature range: [{result.min():.4f}, {result.max():.4f}]")
    nonzero_rows = np.any(result.reshape(result.shape[0], -1) != 0, axis=1).sum()
    print(f"  Non-zero rows: {nonzero_rows}/{result.shape[0]}")

    if np.all(result == 0):
        print("  ERROR: All features are zero! Aborting save.")
        sys.exit(1)

    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.save(str(config.POSITIVE_FEATURES_FILE), result)
    print(f"  Saved → {config.POSITIVE_FEATURES_FILE}")


def main() -> int:
    compute_negative_features()
    compute_positive_features()
    print("\nAll features computed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
