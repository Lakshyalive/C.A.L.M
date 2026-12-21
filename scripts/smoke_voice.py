"""Optional model smoke test. No audio device is opened."""

from scripts.config import RATE, SPEED, VOICE
from scripts.sample import passages


def main():
    from kokoro import KPipeline
    import numpy as np
    from scripts.voice_input import SAMPLE_RATE, transcribe

    text = passages()[0].split(".")[0] + "."
    tts = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
    samples = np.concatenate([a for _, _, a in tts(text, voice=VOICE, speed=SPEED)
                              if a is not None])
    audio = np.interp(np.arange(0, len(samples), RATE / SAMPLE_RATE),
                      np.arange(len(samples)), samples)
    result = transcribe(audio.astype(np.float32)) or ""
    print("Input:", text)
    print("Whisper:", result)
    if "deadline" not in result.casefold():
        raise SystemExit("Expected the sample keyword in the transcription")


if __name__ == "__main__":
    main()
