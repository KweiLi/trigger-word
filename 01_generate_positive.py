"""Generate positive "Hey Merfy" clips using Microsoft edge-tts.

Produces ~3,750 clips via Cartesian product of phrase variants, voices,
speech rates, and pitch shifts.  Outputs 16 kHz / 16-bit / mono WAV files.
"""

import asyncio
import itertools
import os
import sys
from pathlib import Path

import edge_tts
from pydub import AudioSegment

import config

# ── Discover English voices ──────────────────────────────────────────────────

async def get_english_voices() -> list[dict]:
    """Return all English edge-tts voices."""
    voices = await edge_tts.list_voices()
    return [v for v in voices if v["Locale"].startswith("en-")]


# ── Generate a single clip ───────────────────────────────────────────────────

async def generate_clip(
    phrase: str,
    voice: str,
    rate: str,
    pitch: str,
    output_path: Path,
    semaphore: asyncio.Semaphore,
) -> bool:
    """Generate one TTS clip and convert MP3 → WAV (16 kHz, mono, 16-bit)."""
    mp3_path = output_path.with_suffix(".mp3")

    async with semaphore:
        try:
            communicate = edge_tts.Communicate(
                text=phrase, voice=voice, rate=rate, pitch=pitch
            )
            await communicate.save(str(mp3_path))
        except Exception as e:
            print(f"  [WARN] TTS failed for {voice} / {rate} / {pitch}: {e}")
            return False

    try:
        audio = AudioSegment.from_mp3(str(mp3_path))
        audio = audio.set_frame_rate(config.SAMPLE_RATE).set_channels(1).set_sample_width(2)
        audio.export(str(output_path), format="wav")
    except Exception as e:
        print(f"  [WARN] MP3→WAV conversion failed for {mp3_path}: {e}")
        return False
    finally:
        mp3_path.unlink(missing_ok=True)

    return True


# ── Main ─────────────────────────────────────────────────────────────────────

async def main() -> int:
    config.POSITIVE_DIR.mkdir(parents=True, exist_ok=True)

    print("Discovering English edge-tts voices …")
    voices = await get_english_voices()
    voice_names = [v["ShortName"] for v in voices]
    print(f"  Found {len(voice_names)} English voices")

    # Build Cartesian product of all generation parameters
    combos = list(itertools.product(
        config.PHRASE_VARIANTS,
        voice_names,
        config.SPEECH_RATES,
        config.PITCH_SHIFTS,
    ))
    print(f"  Total clips to generate: {len(combos)}")

    semaphore = asyncio.Semaphore(config.TTS_CONCURRENCY)
    tasks: list[asyncio.Task] = []

    # Build a phrase→index mapping so filenames are unique even on case-insensitive FS
    phrase_index = {p: i for i, p in enumerate(config.PHRASE_VARIANTS)}

    for phrase, voice, rate, pitch in combos:
        # Build a unique filename using phrase index to avoid collisions
        pidx = phrase_index[phrase]
        safe_rate = rate.replace("+", "p").replace("-", "m").replace("%", "pct")
        safe_pitch = pitch.replace("+", "p").replace("-", "m")
        filename = f"p{pidx}__{voice}__{safe_rate}__{safe_pitch}.wav"
        output_path = config.POSITIVE_DIR / filename

        if output_path.exists():
            continue  # skip already-generated clips

        tasks.append(
            asyncio.create_task(
                generate_clip(phrase, voice, rate, pitch, output_path, semaphore)
            )
        )

    if not tasks:
        print("  All clips already exist – nothing to generate.")
        return 0

    print(f"  Generating {len(tasks)} new clips (concurrency={config.TTS_CONCURRENCY}) …")
    results = await asyncio.gather(*tasks)

    ok = sum(results)
    fail = len(results) - ok
    print(f"  Done: {ok} succeeded, {fail} failed")

    total = len(list(config.POSITIVE_DIR.glob("*.wav")))
    print(f"  Total positive clips on disk: {total}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
