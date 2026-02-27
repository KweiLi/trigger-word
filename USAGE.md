# How to Use the "Hey Merfy" Wake Word Model

## What You Need

The trained model lives in the `models/` directory:
- `hey_merfy.onnx` — for desktop/server (691 KB)
- `hey_merfy.tflite` — for mobile (697 KB)
- `hey_merfy_fp16.tflite` — smaller mobile variant (353 KB)

The model takes audio embeddings as input and outputs a score from 0.0 to 1.0.
A score above your chosen threshold means "Hey Merfy" was detected.

---

## Option 1: Using openWakeWord (Easiest)

The openWakeWord library handles all audio preprocessing (melspectrogram, embeddings)
for you. Just point it at the `.onnx` model file.

### Install

```bash
pip install openwakeword
```

### Real-Time Microphone Detection

```python
import pyaudio
import numpy as np
import openwakeword

THRESHOLD = 0.7  # Adjust: lower = more sensitive, higher = fewer false triggers

# Load the model
model = openwakeword.Model(
    wakeword_models=["models/hey_merfy.onnx"],
    inference_framework="onnx",
)

# Open microphone stream (16 kHz, 16-bit, mono)
audio = pyaudio.PyAudio()
stream = audio.open(
    rate=16000,
    channels=1,
    format=pyaudio.paInt16,
    input=True,
    frames_per_buffer=1280,  # 80ms chunks
)

print("Listening for 'Hey Merfy'... (Ctrl+C to stop)")

while True:
    # Read 80ms of audio
    raw = stream.read(1280, exception_on_overflow=False)
    audio_chunk = np.frombuffer(raw, dtype=np.int16)

    # Get prediction
    scores = model.predict(audio_chunk)
    score = scores["hey_merfy"]

    if score > THRESHOLD:
        print(f"Detected 'Hey Merfy'! (score: {score:.3f})")

        # Reset internal buffers to avoid repeated triggers
        model.reset()
```

### Detect in an Audio File

```python
import openwakeword

model = openwakeword.Model(
    wakeword_models=["models/hey_merfy.onnx"],
    inference_framework="onnx",
)

# Returns a list of scores, one per 80ms frame
frame_scores = model.predict_clip("path/to/audio.wav")

for i, frame in enumerate(frame_scores):
    score = frame["hey_merfy"]
    if score > 0.7:
        time_sec = i * 0.08  # each frame = 80ms
        print(f"Detection at {time_sec:.1f}s (score: {score:.3f})")
```

---

## Option 2: Using TFLite Directly (For Mobile Apps)

On mobile (iOS/Android), you run the TFLite model directly. However, you also need
the two preprocessing models that convert raw audio into embeddings:

1. **melspectrogram.tflite** — converts raw audio → mel spectrogram
2. **embedding_model.tflite** — converts mel spectrogram → 96-dim embeddings
3. **hey_merfy.tflite** — converts embeddings → wake word score

The preprocessing models ship with the openwakeword package. Copy them from:
```
openwakeword/resources/models/melspectrogram.tflite
openwakeword/resources/models/embedding_model.tflite
```

### Processing Pipeline

```
Raw Audio (16 kHz, 16-bit, mono)
    │
    ▼  [melspectrogram.tflite]
    │  Input:  1280 samples (float32)
    │  Output: 76 × 32 mel spectrogram
    │
    ▼  [embedding_model.tflite]
    │  Input:  76 × 32 mel spectrogram
    │  Output: 96-dim embedding vector
    │
    │  (accumulate 28 embeddings ≈ 2.2 seconds of audio)
    │
    ▼  [hey_merfy.tflite]
       Input:  1 × 28 × 96 (float32)
       Output: 1 × 1 score (0.0 to 1.0)
```

### Python Example (TFLite Without openWakeWord)

```python
import numpy as np
import tensorflow as tf
import scipy.io.wavfile as wav

# Load all three models
mel_interp = tf.lite.Interpreter(model_path="melspectrogram.tflite")
mel_interp.allocate_tensors()

emb_interp = tf.lite.Interpreter(model_path="embedding_model.tflite")
emb_interp.allocate_tensors()

ww_interp = tf.lite.Interpreter(model_path="models/hey_merfy.tflite")
ww_interp.allocate_tensors()

# Load audio (must be 16 kHz, mono)
sr, audio = wav.read("test.wav")
audio = audio.astype(np.float32)

# Process in 1280-sample chunks
embeddings = []
for i in range(0, len(audio) - 1280, 1280):
    chunk = audio[i : i + 1280].reshape(1, -1)

    # Step 1: Audio → Mel spectrogram
    mel_interp.set_tensor(mel_interp.get_input_details()[0]["index"], chunk)
    mel_interp.invoke()
    mel = mel_interp.get_tensor(mel_interp.get_output_details()[0]["index"])
    mel = mel / 10 + 2  # scaling to match training

    # Step 2: Mel spectrogram → Embedding (96-dim)
    emb_interp.set_tensor(emb_interp.get_input_details()[0]["index"], mel)
    emb_interp.invoke()
    emb = emb_interp.get_tensor(emb_interp.get_output_details()[0]["index"])
    embeddings.append(emb.flatten())

    # Step 3: When we have 28 embeddings, run wake word model
    if len(embeddings) >= 28:
        features = np.array(embeddings[-28:], dtype=np.float32).reshape(1, 28, 96)

        ww_interp.set_tensor(ww_interp.get_input_details()[0]["index"], features)
        ww_interp.invoke()
        score = ww_interp.get_tensor(ww_interp.get_output_details()[0]["index"])

        if score.flatten()[0] > 0.7:
            time_sec = i / 16000
            print(f"Detection at {time_sec:.1f}s (score: {score.flatten()[0]:.3f})")
```

---

## Choosing a Threshold

The threshold controls the tradeoff between false triggers and missed detections:

| Threshold | False triggers/hr | Detection rate | Best for |
|-----------|-------------------|----------------|----------|
| 0.50      | ~12               | 90%            | Quiet environments |
| 0.70      | ~8                | 88%            | General use (recommended) |
| 0.90      | ~2                | 84%            | Noisy environments |
| 0.95      | ~0                | 78%            | Maximum precision |

Start with **0.7** and adjust based on your experience.

---

## Audio Requirements

| Property    | Value |
|-------------|-------|
| Sample Rate | 16,000 Hz |
| Bit Depth   | 16-bit signed integer |
| Channels    | 1 (mono) |
| Chunk Size  | 1280 samples (80 ms) |

If your audio is in a different format, convert it first:
```python
# Example: convert any audio file to the right format
from pydub import AudioSegment

audio = AudioSegment.from_file("input.mp3")
audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
audio.export("output.wav", format="wav")
```

---

## Tips

- **Reset after detection**: Call `model.reset()` after a detection to clear internal
  buffers and avoid repeated triggers on the same utterance.
- **Debounce**: Use `model.predict(chunk, debounce_time=1.0)` to suppress duplicate
  detections within 1 second.
- **Noise suppression**: Enable with `enable_speex_noise_suppression=True` in the
  Model constructor for noisy environments.
- **VAD filtering**: Set `vad_threshold=0.5` to ignore predictions when no speech
  is detected (reduces false triggers from music/noise).
