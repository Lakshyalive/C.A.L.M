"""One turn owns its queues and cancellation latch, even after a timeout."""
import queue
import threading
import time

from scripts.config import BLOCK, HISTORY_TURNS


def remember(history, question, answer):
    history.extend([{"role": "user", "content": question},
                    {"role": "assistant", "content": answer}])
    del history[:-2 * HISTORY_TURNS]


def run_turn(tokens, synthesize, open_sink, interrupt, emit=lambda token: None,
             blocking=False, timeout=180, grace=1):
    sentences, samples = queue.Queue(), queue.Queue()
    cancelled = threading.Event()
    errors = queue.Queue()
    parts = []

    def stopped():
        return cancelled.is_set() or interrupt.is_set()

    def generate():
        sentence = ""
        for token in tokens():
            if stopped():
                return
            parts.append(token)
            emit(token)
            sentence += token
            if not blocking and sentence.rstrip().endswith((".", "!", "?", "…")):
                sentences.put(sentence.strip())
                sentence = ""
        if sentence.strip():
            sentences.put(sentence.strip())
        sentences.put(None)

    def synth():
        while not stopped():
            sentence = sentences.get()
            if sentence is None:
                samples.put(None)
                return
            audio = synthesize(sentence)
            if audio is None or not len(audio):
                raise RuntimeError("Synthesis returned no audio")
            if not stopped():
                samples.put(audio)

    def play():
        sink = open_sink()
        try:
            sink.start()
            while not stopped():
                audio = samples.get()
                if audio is None:
                    break
                for offset in range(0, len(audio), BLOCK):
                    if stopped():
                        return
                    sink.write(audio[offset:offset + BLOCK])
        finally:
            try:
                if stopped():
                    sink.abort()
                else:
                    sink.stop()
            finally:
                sink.close()

    def guarded(fn):
        try:
            fn()
        except Exception as exc:
            errors.put(exc)
            cancelled.set()

    workers = [threading.Thread(target=guarded, args=(fn,), daemon=True)
               for fn in (generate, synth, play)]
    deadline = time.monotonic() + timeout
    for worker in workers:
        worker.start()
    try:
        while any(w.is_alive() for w in workers) and not stopped():
            if time.monotonic() >= deadline:
                raise TimeoutError("Voice turn exceeded deadline")
            interrupt.wait(0.01)
    finally:
        cancelled.set()
        sentences.put(None)
        samples.put(None)
        end = time.monotonic() + grace
        for worker in workers:
            worker.join(max(0, end - time.monotonic()))
    if not errors.empty():
        raise errors.get()
    if interrupt.is_set():
        return None
    if not "".join(parts).strip():
        raise RuntimeError("No model response")
    return "".join(parts)
