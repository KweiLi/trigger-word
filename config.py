"""Central configuration for Hey Merfy wake word training pipeline."""

from pathlib import Path

# ── Project root ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent

# ── Data directories ──────────────────────────────────────────────────────────
DATA_DIR = ROOT / "data"
POSITIVE_DIR = DATA_DIR / "positive"
FMA_DIR = DATA_DIR / "fma_sample"
FSD50K_DIR = DATA_DIR / "fsd50k_sample"
CV11_DIR = DATA_DIR / "cv11_test_clips"

# ── Feature / model output directories ────────────────────────────────────────
FEATURES_DIR = ROOT / "features"
MODELS_DIR = ROOT / "models"

# ── Download URLs ─────────────────────────────────────────────────────────────
FMA_URL = "https://f002.backblazeb2.com/file/openwakeword-resources/data/fma_sample.zip"
FSD50K_URL = "https://f002.backblazeb2.com/file/openwakeword-resources/data/fsd50k_sample.zip"
SANTA_BARBARA_URL = "https://f002.backblazeb2.com/file/openwakeword-resources/data/santa_barbara_corpus_test_clip.wav"

# ── Common Voice 11 ──────────────────────────────────────────────────────────
CV11_DATASET = "mozilla-foundation/common_voice_11_0"
CV11_LANG = "en"
CV11_SPLIT = "test"
CV11_LIMIT = 5000

# ── Audio parameters ─────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
CLIP_WINDOW_SECONDS = 3  # window size for the openWakeWord model (seconds)

# ── Positive clip generation (edge-tts) ──────────────────────────────────────
PHRASE_VARIANTS = [
    "Hey Merfy",
    "Hey, Merfy",
    "Hey Merfy!",
    "Hey Merfy.",
    "hey merfy",
    "Hey Murfy",
    "Hey, Murfy",
    "Hey Merfie",
    "Hey Merphy",
    "Hey Merfy, hello",
]

SPEECH_RATES = ["-30%", "-20%", "-10%", "+0%", "+10%", "+20%", "+30%"]
PITCH_SHIFTS = ["-20Hz", "-10Hz", "+0Hz", "+10Hz", "+20Hz"]

TTS_CONCURRENCY = 10  # max simultaneous edge-tts requests

# ── Feature file names ───────────────────────────────────────────────────────
NEGATIVE_FEATURES_FILE = FEATURES_DIR / "negative_features.npy"
POSITIVE_FEATURES_FILE = FEATURES_DIR / "hey_merfy_features.npy"

# ── Training hyperparameters ─────────────────────────────────────────────────
BATCH_SIZE = 512
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0
N_EPOCHS = 25
LAYER_DIM = 64
N_LAYERS = 2  # number of hidden layers
NEGATIVE_WEIGHT = 25.0  # weight multiplier for negative class
DROPOUT = 0.3  # dropout rate for regularization
HARD_NEG_OVERSAMPLE = 5  # how many times to repeat hard negatives

# ── Model output paths ───────────────────────────────────────────────────────
MODEL_NAME = "hey_merfy"
ONNX_PATH = MODELS_DIR / f"{MODEL_NAME}.onnx"
TFLITE_PATH = MODELS_DIR / f"{MODEL_NAME}.tflite"
TFLITE_FP16_PATH = MODELS_DIR / f"{MODEL_NAME}_fp16.tflite"
TORCH_STATE_DICT_PATH = MODELS_DIR / f"{MODEL_NAME}.pt"
TRAINING_PLOT_PATH = MODELS_DIR / f"{MODEL_NAME}_training.png"

# ── Evaluation ───────────────────────────────────────────────────────────────
SANTA_BARBARA_PATH = DATA_DIR / "santa_barbara_corpus_test_clip.wav"
DETECTION_THRESHOLD = 0.7  # higher threshold to reduce false positives

# ── Feature computation ──────────────────────────────────────────────────────
FEATURE_BATCH_SIZE = 64
EMBEDDING_BATCH_SIZE = 1024
EMBEDDING_NCPU = 8
POSITIVE_JITTER_MAX = 0.2  # seconds — random offset from end of window
SNR_LOW = 5
SNR_HIGH = 15
POSITIVE_MIX_BATCH_SIZE = 8
MIN_NEGATIVE_LENGTH = 1.0  # seconds
MAX_NEGATIVE_LENGTH = 60 * 30  # seconds
MIN_POSITIVE_LENGTH = 0.3  # seconds  (short TTS clips)
MAX_POSITIVE_LENGTH = 3.0  # seconds
