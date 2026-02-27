"""Generate adversarial negative clips — phrases that sound similar to "Hey Merfy".

These teach the model to reject phonetically confusable speech, which is a
major source of false accepts.
"""

import asyncio
import itertools
import sys
from pathlib import Path

import edge_tts
from pydub import AudioSegment

import config

# Phrases that are phonetically close to "Hey Merfy" but should NOT trigger
CONFUSABLE_PHRASES = [
    # Close phonetic matches
    "Hey Murphy",
    "Hey Mercy",
    "Hey Marty",
    "Hey Morty",
    "Hey Nerfy",
    "Hey Murray",
    "Hey Mersey",
    "Her Fury",
    "Hey Murph",
    "Hey Merry",
    # Common wake words (should not trigger)
    "Hey Siri",
    "Hey Google",
    "Hey Alexa",
    "Hey Cortana",
    "OK Google",
    # Similar starting sounds
    "Hey there",
    "Hey buddy",
    "Hey man",
    "Hey maybe",
    "Hey Martha",
    "Hey Mary",
    "Hey Mark",
    "Hey Marco",
    # Words with "merfy"-like sounds
    "Perfect",
    "Perfectly",
    "Murmuring",
    "Merciful",
    "Mercury",
    "Mermaid",
    "Merchant",
]

OUTPUT_DIR = config.DATA_DIR / "adversarial"

async def get_english_voices() -> list[str]:
    voices = await edge_tts.list_voices()
    return [v["ShortName"] for v in voices if v["Locale"].startswith("en-")]


async def generate_clip(phrase, voice, rate, pitch, output_path, semaphore):
    mp3_path = output_path.with_suffix(".mp3")
    async with semaphore:
        try:
            comm = edge_tts.Communicate(text=phrase, voice=voice, rate=rate, pitch=pitch)
            await comm.save(str(mp3_path))
        except Exception:
            return False
    try:
        audio = AudioSegment.from_mp3(str(mp3_path))
        audio = audio.set_frame_rate(config.SAMPLE_RATE).set_channels(1).set_sample_width(2)
        audio.export(str(output_path), format="wav")
    except Exception:
        return False
    finally:
        mp3_path.unlink(missing_ok=True)
    return True


async def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Discovering English voices …")
    voice_names = await get_english_voices()
    # Use a subset of voices for speed (every 3rd voice)
    voice_names = voice_names[::3]
    print(f"  Using {len(voice_names)} voices")

    rates = ["-10%", "+0%", "+10%"]
    pitches = ["-10Hz", "+0Hz", "+10Hz"]

    combos = list(itertools.product(CONFUSABLE_PHRASES, voice_names, rates, pitches))
    print(f"  Total clips to generate: {len(combos)}")

    semaphore = asyncio.Semaphore(config.TTS_CONCURRENCY)
    tasks = []

    phrase_index = {p: i for i, p in enumerate(CONFUSABLE_PHRASES)}

    for phrase, voice, rate, pitch in combos:
        pidx = phrase_index[phrase]
        safe_rate = rate.replace("+", "p").replace("-", "m").replace("%", "pct")
        safe_pitch = pitch.replace("+", "p").replace("-", "m")
        filename = f"adv{pidx}__{voice}__{safe_rate}__{safe_pitch}.wav"
        output_path = OUTPUT_DIR / filename

        if output_path.exists():
            continue

        tasks.append(asyncio.create_task(
            generate_clip(phrase, voice, rate, pitch, output_path, semaphore)
        ))

    if not tasks:
        print("  All clips already exist.")
    else:
        print(f"  Generating {len(tasks)} clips …")
        results = await asyncio.gather(*tasks)
        ok = sum(results)
        print(f"  Done: {ok} succeeded, {len(results) - ok} failed")

    total = len(list(OUTPUT_DIR.glob("*.wav")))
    print(f"  Total adversarial clips: {total}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
