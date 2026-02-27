"""Train the "Hey Merfy" wake word model.

Architecture: simple fully-connected network (FCN)
  Flatten → Linear(2688,32) → LayerNorm → ReLU →
  Linear(32,32) → LayerNorm → ReLU →
  Linear(32,1) → Sigmoid

Uses binary cross-entropy with 10× weight on the negative class
to suppress false positives.
"""

import collections
import sys

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

import config


def build_model(input_dim: int) -> nn.Sequential:
    """Return the FCN classifier with dropout for regularization."""
    d = config.LAYER_DIM
    p = getattr(config, "DROPOUT", 0.0)
    n_layers = getattr(config, "N_LAYERS", 2)

    layers: list[nn.Module] = [nn.Flatten()]
    # First hidden layer
    layers += [nn.Linear(input_dim, d), nn.LayerNorm(d), nn.ReLU(), nn.Dropout(p)]
    # Additional hidden layers
    for _ in range(n_layers - 1):
        layers += [nn.Linear(d, d), nn.LayerNorm(d), nn.ReLU(), nn.Dropout(p)]
    # Output layer
    layers += [nn.Linear(d, 1), nn.Sigmoid()]
    return nn.Sequential(*layers)


def main() -> int:
    # ── Load features ─────────────────────────────────────────────────────
    print("Loading features …")
    np.random.seed(42)
    neg = np.load(str(config.NEGATIVE_FEATURES_FILE))
    pos = np.load(str(config.POSITIVE_FEATURES_FILE))
    print(f"  Negative: {neg.shape}  Positive: {pos.shape}")

    # Add synthetic out-of-distribution negatives so the model doesn't default
    # to "positive" for unseen embedding patterns (zeros, random noise, etc.)
    n_synthetic = len(pos)  # match positive count
    shape_2d = (n_synthetic, neg.shape[1], neg.shape[2])

    # 1. Zero vectors
    synth_zeros = np.zeros(shape_2d, dtype=np.float32)

    # 2. Gaussian noise with same mean/std as real negatives
    neg_mean = neg.mean()
    neg_std = neg.std()
    synth_randn = np.random.randn(*shape_2d).astype(np.float32) * neg_std + neg_mean

    # 3. Uniform random in the range of real negatives
    synth_uniform = np.random.uniform(neg.min(), neg.max(), shape_2d).astype(np.float32)

    # 4. Scaled versions of real negatives (shifted distribution)
    indices = np.random.choice(len(neg), n_synthetic, replace=True)
    synth_scaled = neg[indices] * np.random.uniform(0.1, 3.0, (n_synthetic, 1, 1)).astype(np.float32)

    parts = [neg, synth_zeros, synth_randn, synth_uniform, synth_scaled]

    # 5. Hard negatives from Santa Barbara corpus (oversample to increase weight)
    sb_path = config.FEATURES_DIR / "santa_barbara_features.npy"
    hard_neg_mult = getattr(config, "HARD_NEG_OVERSAMPLE", 10)
    if sb_path.exists():
        sb_feats = np.load(str(sb_path))
        sb_oversampled = np.tile(sb_feats, (hard_neg_mult, 1, 1))
        parts.append(sb_oversampled)
        print(f"  Hard negatives (dense): {sb_feats.shape[0]} × {hard_neg_mult} = {len(sb_oversampled)}")

    # 6. Targeted hard negatives mined at false-positive positions
    targeted_path = config.FEATURES_DIR / "santa_barbara_hard_negatives.npy"
    if targeted_path.exists():
        targeted = np.load(str(targeted_path))
        targeted_mult = max(1, hard_neg_mult * 3)
        targeted_oversampled = np.tile(targeted, (targeted_mult, 1, 1))
        parts.append(targeted_oversampled)
        print(f"  Targeted hard negatives: {targeted.shape[0]} × {targeted_mult} = {len(targeted_oversampled)}")

    # 7. Adversarial negatives (phonetically similar phrases)
    adv_path = config.FEATURES_DIR / "adversarial_features.npy"
    if adv_path.exists():
        adv_feats = np.load(str(adv_path))
        # Oversample to make these confusable examples prominent
        adv_mult = max(1, hard_neg_mult * 2)
        adv_oversampled = np.tile(adv_feats, (adv_mult, 1, 1))
        parts.append(adv_oversampled)
        print(f"  Adversarial negatives: {adv_feats.shape[0]} × {adv_mult} = {len(adv_oversampled)}")

    neg_augmented = np.concatenate(parts, axis=0)
    print(f"  Total negative: {neg_augmented.shape[0]} "
          f"(original {len(neg)} + {len(neg_augmented) - len(neg)} augmented)")

    X = np.vstack((neg_augmented, pos))
    y = np.array([0] * len(neg_augmented) + [1] * len(pos), dtype=np.float32)[..., None]

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
        batch_size=config.BATCH_SIZE,
        shuffle=True,
    )

    # ── Build model ───────────────────────────────────────────────────────
    torch.manual_seed(42)
    np.random.seed(42)
    input_dim = X.shape[1] * X.shape[2]
    model = build_model(input_dim)
    print(f"  Model input dim: {input_dim}  (timesteps={X.shape[1]}, features={X.shape[2]})")

    wd = getattr(config, "WEIGHT_DECAY", 0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=wd)
    loss_fn = torch.nn.functional.binary_cross_entropy

    # ── Training loop ─────────────────────────────────────────────────────
    history = collections.defaultdict(list)
    print(f"Training for {config.N_EPOCHS} epochs …")

    for epoch in range(config.N_EPOCHS):
        epoch_loss, epoch_tp, epoch_fn = 0.0, 0, 0
        n_batches = 0

        for x_batch, y_batch in loader:
            # Class weights: negative class gets NEGATIVE_WEIGHT× more weight
            # than positive class, encouraging the model to avoid false positives.
            # But we also need to account for class imbalance so positives
            # aren't drowned out by sheer number of negatives.
            weights = torch.ones(y_batch.shape[0])
            weights[y_batch.flatten() == 0] = config.NEGATIVE_WEIGHT
            weights[y_batch.flatten() == 1] = 1.0

            optimizer.zero_grad()
            preds = model(x_batch)
            loss = loss_fn(preds, y_batch, weights[..., None])
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.detach())
            tp = int((preds.flatten()[y_batch.flatten() == 1] >= 0.5).sum())
            fn = int((preds.flatten()[y_batch.flatten() == 1] < 0.5).sum())
            epoch_tp += tp
            epoch_fn += fn
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        recall = epoch_tp / max(epoch_tp + epoch_fn, 1)
        history["loss"].append(avg_loss)
        history["recall"].append(recall)
        print(f"  Epoch {epoch + 1:2d}/{config.N_EPOCHS}  loss={avg_loss:.4f}  recall={recall:.4f}")

    # ── Save model ────────────────────────────────────────────────────────
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(config.TORCH_STATE_DICT_PATH))
    print(f"  Saved state dict → {config.TORCH_STATE_DICT_PATH}")

    # ── Save training plot ────────────────────────────────────────────────
    plt.figure()
    plt.plot(history["loss"], label="loss")
    plt.plot(history["recall"], label="recall")
    plt.legend()
    plt.ylim(0, 1)
    plt.xlabel("Epoch")
    plt.title("Hey Merfy – Training Metrics")
    plt.savefig(str(config.TRAINING_PLOT_PATH), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved training plot → {config.TRAINING_PLOT_PATH}")

    # Store model shape info for export
    np.save(
        str(config.MODELS_DIR / "model_input_shape.npy"),
        np.array([1, X.shape[1], X.shape[2]]),
    )

    print("\nTraining complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
