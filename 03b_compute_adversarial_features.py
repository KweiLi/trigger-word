"""Compute embeddings for adversarial negative clips.

Mixes adversarial clips with backgrounds (same as positive pipeline)
so the embeddings match the distribution the model sees during inference.
"""

import sys

import numpy as np
from tqdm import tqdm

import openwakeword
import openwakeword.data
import openwakeword.utils

import config

ADVERSARIAL_DIR = config.DATA_DIR / "adversarial"
ADVERSARIAL_FEATURES_FILE = config.FEATURES_DIR / "adversarial_features.npy"


def main() -> int:
    print("── Adversarial features ───────────────────────────────────────")

    clips, durations = openwakeword.data.filter_audio_paths(
        [str(ADVERSARIAL_DIR)],
        min_length_secs=config.MIN_POSITIVE_LENGTH,
        max_length_secs=config.MAX_POSITIVE_LENGTH,
        duration_method="header",
    )
    print(f"  {len(clips)} adversarial clips after filtering")

    if len(clips) == 0:
        print("  No adversarial clips found. Run 01b_generate_adversarial.py first.")
        return 1

    # Background clips for mixing
    negative_clips, _ = openwakeword.data.filter_audio_paths(
        [str(config.FMA_DIR), str(config.FSD50K_DIR), str(config.CV11_DIR)],
        min_length_secs=config.MIN_NEGATIVE_LENGTH,
        max_length_secs=config.MAX_NEGATIVE_LENGTH,
        duration_method="header",
    )

    F = openwakeword.utils.AudioFeatures()
    sr = config.SAMPLE_RATE
    total_length = sr * config.CLIP_WINDOW_SECONDS

    # Same jitter approach as positive clips
    jitters = (np.random.uniform(0, config.POSITIVE_JITTER_MAX, len(clips)) * sr).astype(np.int32)
    starts = [max(0, total_length - (int(np.ceil(d * sr)) + j)) for d, j in zip(durations, jitters)]

    mixing_gen = openwakeword.data.mix_clips_batch(
        foreground_clips=clips,
        background_clips=negative_clips,
        combined_size=total_length,
        batch_size=config.POSITIVE_MIX_BATCH_SIZE,
        snr_low=config.SNR_LOW,
        snr_high=config.SNR_HIGH,
        start_index=starts,
        volume_augmentation=True,
    )

    N_total = len(clips)
    all_features = []
    row = 0

    for batch in tqdm(
        mixing_gen,
        total=N_total // config.POSITIVE_MIX_BATCH_SIZE,
        desc="  Adv embeddings",
    ):
        wav_batch, _, _ = batch
        if wav_batch.ndim < 2 or wav_batch.shape[0] == 0:
            continue

        features = F.embed_clips(wav_batch, batch_size=256)
        remaining = N_total - row
        n_take = min(features.shape[0], remaining)
        all_features.append(features[:n_take])
        row += n_take

        if row >= N_total:
            break

    result = np.concatenate(all_features, axis=0)
    print(f"  Computed {result.shape[0]} adversarial feature vectors")
    print(f"  Range: [{result.min():.4f}, {result.max():.4f}]")

    nonzero = np.any(result.reshape(result.shape[0], -1) != 0, axis=1).sum()
    print(f"  Non-zero rows: {nonzero}/{result.shape[0]}")

    if np.all(result == 0):
        print("  ERROR: All features are zero!")
        return 1

    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.save(str(ADVERSARIAL_FEATURES_FILE), result)
    print(f"  Saved → {ADVERSARIAL_FEATURES_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
