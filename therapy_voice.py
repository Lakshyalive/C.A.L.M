"""
therapy_voice.py — Main application
Experimental AI companion with Kokoro Voice
Run: python3 therapy_voice.py
"""

import random
import time
import numpy as np
import ollama
from scripts.pipeline import run_turn, remember, wait_for_retrieval
from scripts.config import TURN_TIMEOUT, RETRIEVAL_TIMEOUT, INFERENCE_TIMEOUT

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from kokoro import KPipeline
from scripts.voice_input import listen
from scripts.prompt_builder import (
    build_system_prompt,
    format_retrieved_docs,
    CRISIS_RESPONSE, route, relevant
)
from scripts.web_server import (
    start_ui_server,
    send_to_ui,
    mic_enabled,
    interrupt_event,
    stop_listening_event,
)

# ═══════════════════════════════════════════════════════════
# CONFIGURATION — Edit these if needed
# ═══════════════════════════════════════════════════════════

from scripts.config import LLM_MODEL, EMBED_MODEL, DB_DIR, VOICE, SPEED, TOP_K, RATE, BLOCK, OPTIONS

# ═══════════════════════════════════════════════════════════
# VARIED OPENING GREETINGS
# One is chosen at random each session so it never feels scripted.
# ═══════════════════════════════════════════════════════════

OPENINGS = [
    (
        "Hello. I'm really glad you're here. "
        "This is your space — no judgment, no rush. "
        "What's on your mind today?"
    ),
    (
        "Hi. However you're feeling right now, that's exactly where we'll start. "
        "I'm here to listen. "
        "What would you like to talk about?"
    ),
    (
        "Hello. Sometimes just showing up is the hardest part, "
        "and you've already done that. "
        "What's been weighing on you lately?"
    ),
    (
        "Hi there. I'm Samantha, and I'm here to listen — really listen. "
        "There's no right or wrong thing to say. "
        "What's on your heart today?"
    ),
    (
        "Welcome. I'm glad you took this step. "
        "Say whatever feels true — this is your space. "
        "How are you really doing?"
    ),
    (
        "Hello. Take a breath — if you like. "
        "We'll go at whatever pace feels right. "
        "Where would you like to begin?"
    ),
    (
        "Hi. It takes courage to reach out, and I don't take that lightly. "
        "I'm here with you. "
        "What's been going on?"
    ),
]


def synthesize_sentence(tts, sentence):
    """Convert one sentence to audio array (public, used by the pipeline)."""
    sentence = sentence.strip()
    if not sentence:
        return None
    chunks = []
    try:
        for _, _, audio in tts(sentence, voice=VOICE, speed=SPEED):
            if audio is not None:
                chunks.append(audio)
        if chunks:
            return np.concatenate(chunks)
    except Exception as e:
        print(f"\n  [TTS error: {e}]")
    return None



# ═══════════════════════════════════════════════════════════
# INITIALIZATION
# ═══════════════════════════════════════════════════════════

model_client = ollama.Client(timeout=INFERENCE_TIMEOUT)


def initialize():
    """Load all models and databases. Runs once at startup."""

    print("\n" + "="*55)
    print("  C.A.L.M. — Experimental AI companion — Initializing")
    print("="*55)

    print("\n[1/4] Loading knowledge base...")
    embeddings  = OllamaEmbeddings(model=EMBED_MODEL, client_kwargs={"timeout": RETRIEVAL_TIMEOUT})
    from pathlib import Path
    if not (Path(DB_DIR) / "chroma.sqlite3").exists():
        raise RuntimeError("Run python -m scripts.build_database first.")
    vectorstore = Chroma(
        persist_directory  = DB_DIR,
        embedding_function = embeddings,
        collection_name    = "therapy_knowledge"
    )
    collection_size = vectorstore._collection.count()
    if not collection_size:
        raise RuntimeError("Empty index. Run python -m scripts.build_database first.")
    print(f"      Loaded {collection_size} passages")

    print("[2/4] Loading voice model (Kokoro)...")
    tts = KPipeline(lang_code='a', repo_id='hexgrad/Kokoro-82M')
    print("      Voice model ready")

    print("[3/4] Verifying LLM connection...")
    model_client.chat(
        model    = LLM_MODEL,
        messages = [{"role": "user", "content": "Say OK"}]
    )
    print(f"      LLM ready: {LLM_MODEL}")

    print("[4/4] Starting UI Server...")
    start_ui_server()

    print("\n  All systems ready.\n")
    return vectorstore, tts

# ═══════════════════════════════════════════════════════════
# RETRIEVAL
# ═══════════════════════════════════════════════════════════

def retrieve(vectorstore, query, k=TOP_K):
    """Semantic search over the therapy knowledge base."""
    return vectorstore.similarity_search_with_score(query, k=k)

# ═══════════════════════════════════════════════════════════
# STREAMING PIPELINE
# ═══════════════════════════════════════════════════════════

def output():
    import sounddevice as sd
    return sd.OutputStream(samplerate=RATE, channels=1, dtype="float32", blocksize=BLOCK)


def audio_for(tts, text):
    audio = synthesize_sentence(tts, text)
    if audio is None:
        return None
    peak = np.max(np.abs(audio))
    if peak > .01:
        audio = audio * (.88 / peak)
    return np.asarray(audio, dtype=np.float32).reshape(-1, 1)


def speak(tts, text):
    run_turn(lambda: [text], lambda s: audio_for(tts, s), output, interrupt_event)
    time.sleep(.25)


def stream_response_with_voice(vectorstore, user_input, history, tts):
    deadline = time.monotonic() + TURN_TIMEOUT
    retrieved = wait_for_retrieval(
        lambda: retrieve(vectorstore, user_input), interrupt_event,
        min(deadline, time.monotonic() + RETRIEVAL_TIMEOUT))
    if retrieved is None or interrupt_event.is_set():
        return None, [], ""
    context = format_retrieved_docs(retrieved)
    messages = [{"role": "system", "content": build_system_prompt(context)}, *history,
                {"role": "user", "content": user_input}]

    def tokens():
        if interrupt_event.is_set():
            return
        for chunk in model_client.chat(model=LLM_MODEL, messages=messages, stream=True, options=OPTIONS):
            yield chunk["message"]["content"]

    def emit(token):
        print(token, end="", flush=True)
        send_to_ui({"type": "stream", "role": "samantha", "token": token})

    if interrupt_event.is_set():
        return None, [], ""
    send_to_ui({"type": "state", "value": "speaking"})
    reply = run_turn(tokens, lambda s: audio_for(tts, s), output, interrupt_event, emit,
                     timeout=deadline - time.monotonic())
    if reply and not interrupt_event.is_set():
        remember(history, user_input, reply)
    time.sleep(.25)
    return reply, [doc.metadata["author"] for doc, score in retrieved if relevant(doc, score)], context


def print_welcome():
    print("="*55)
    print("  C.A.L.M. — Experimental AI companion")
    print("  For reflection only. No clinical care or emergency monitoring.")
    print("="*55)
    print("  'clear'  — start a fresh conversation")
    print("  'quit'   — exit")

    print("="*55 + "\n")


def main():
    vectorstore, tts = initialize()
    history      = []

    print_welcome()

    # Pick a random opening so it never sounds scripted
    opening = random.choice(OPENINGS)
    print(f"Samantha: {opening}\n")

    mic_enabled.wait()
    send_to_ui({"type": "transcript", "role": "samantha", "text": opening})
    send_to_ui({"type": "state", "value": "speaking"})
    speak(tts, opening)
    send_to_ui({"type": "state", "value": "idle"})

    while True:
        mic_enabled.wait()
        interrupt_event.clear()
        stop_listening_event.clear()
        if not mic_enabled.is_set():
            continue
        try:
            user_input = listen(stop_event=stop_listening_event, cancel=interrupt_event,
                                on_open=lambda: send_to_ui({"type": "state", "value": "listening"}),
                                on_closed=lambda: send_to_ui({"type": "state", "value": "thinking"}))
            if interrupt_event.is_set():
                send_to_ui({"type": "state", "value": "idle"})
                continue

            if not user_input:
                print("  [Didn't catch that — try speaking again]\n")
                send_to_ui({"type": "state", "value": "idle"})
                continue

            print(f"\nYou: {user_input}")
            send_to_ui({"type": "transcript", "role": "user", "text": user_input})
            action = route(user_input)
            if action == "safety":
                print(f"\nSamantha: {CRISIS_RESPONSE}\n")
                send_to_ui({"type": "state", "value": "speaking"})
                send_to_ui({"type": "transcript", "role": "samantha", "text": CRISIS_RESPONSE})
                speak(tts, CRISIS_RESPONSE)
                send_to_ui({"type": "state", "value": "idle"})
                continue

            if action == "quit":
                farewell = (
                    "Take good care of yourself. "
                    "Reaching out is always a sign of strength. Goodbye."
                )
                print(f"\nSamantha: {farewell}\n")
                send_to_ui({"type": "state", "value": "speaking"})
                send_to_ui({"type": "transcript", "role": "samantha", "text": farewell})
                speak(tts, farewell)
                break

            if action == "clear":
                history.clear()
                print("\n[Conversation cleared]\n")
                ack = "Of course. Let's start fresh. What's on your mind?"
                print(f"Samantha: {ack}\n")
                send_to_ui({"type": "state", "value": "speaking"})
                send_to_ui({"type": "transcript", "role": "samantha", "text": ack})
                speak(tts, ack)
                send_to_ui({"type": "state", "value": "idle"})
                continue

            print("  Searching knowledge base...\n")
            start = time.monotonic()
            send_to_ui({"type": "state", "value": "thinking"})

            reply, sources, context = stream_response_with_voice(
                vectorstore, user_input, history, tts
            )

            # Samantha's reply is already streamed token-by-token via 'stream' messages.
            send_to_ui({"type": "state", "value": "idle"})

            elapsed = time.monotonic() - start

            if sources:
                print(f"  [Sources: {' | '.join(set(sources))}]")
            print(f"  [{elapsed:.1f}s]\n")

        except KeyboardInterrupt:
            print("\n\nGoodbye. Take care of yourself.")
            break

        except Exception as e:
            print(f"\n[Error: {e}]")
            mic_enabled.clear()
            print("Fix the error and restart the microphone.\n")
            send_to_ui({"type": "state", "value": "idle"})

if __name__ == "__main__":
    main()