"""One turn owns its queues and cancellation latch, even after a timeout."""
import queue
import threading
import time

from scripts.config import BLOCK, HISTORY_TURNS, TURN_TIMEOUT


def remember(history, question, answer):
    history.extend([{"role": "user", "content": question},
                    {"role": "assistant", "content": answer}])
    del history[:-2 * HISTORY_TURNS]


def wait_for_retrieval(search, interrupt, deadline):
    """Detach a slow native search without letting it advance the turn."""
    if interrupt.is_set():
        return None
    result = queue.Queue(maxsize=1)
    abandoned = threading.Event()

    def fetch():
        if abandoned.is_set() or interrupt.is_set():
            return
        try:
            result.put((search(), None))
        except Exception as exc:
            result.put((None, exc))

    if time.monotonic() >= deadline:
        raise TimeoutError("Retrieval deadline expired")
    threading.Thread(target=fetch, daemon=True).start()
    try:
        while not interrupt.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Retrieval deadline expired")
            try:
                value, error = result.get(timeout=min(.02, remaining))
            except queue.Empty:
                continue
            if interrupt.is_set():
                return None
            if error is not None:
                raise error
            return value
    finally:
        abandoned.set()
    return None


def run_turn(tokens, synthesize, open_sink, interrupt, emit=lambda token: None,
             blocking=False, timeout=TURN_TIMEOUT, grace=1):
    if interrupt.is_set():
        return None
    if timeout <= 0:
        raise TimeoutError("Voice turn exceeded deadline")
    sentences, samples = queue.Queue(4), queue.Queue(2)
    cancelled = threading.Event()
    errors = queue.Queue()
    parts = []

    def stopped():
        return cancelled.is_set() or interrupt.is_set()

    def send(channel, item):
        while not stopped():
            try:
                channel.put(item, timeout=.02)
                return
            except queue.Full:
                continue

    def receive(channel):
        while not stopped():
            try:
                return channel.get(timeout=.02)
            except queue.Empty:
                continue
        return None

    def generate():
        if stopped():
            return
        sentence = ""
        for token in tokens():
            if stopped():
                return
            parts.append(token)
            emit(token)
            sentence += token
            if not blocking and sentence.rstrip().endswith((".", "!", "?", "…")):
                send(sentences, sentence.strip())
                sentence = ""
        if sentence.strip():
            send(sentences, sentence.strip())
        send(sentences, None)

    def synth():
        while not stopped():
            sentence = receive(sentences)
            if stopped():
                return
            if sentence is None:
                send(samples, None)
                return
            audio = synthesize(sentence)
            if audio is None or not len(audio):
                raise RuntimeError("Synthesis returned no audio")
            if not stopped():
                send(samples, audio)

    def play():
        audio = receive(samples)
        if audio is None or stopped():
            return
        sink = open_sink()
        started = False
        try:
            if stopped():
                return
            sink.start()
            started = True
            while audio is not None and not stopped():
                for offset in range(0, len(audio), BLOCK):
                    if stopped():
                        return
                    sink.write(audio[offset:offset + BLOCK])
                audio = receive(samples)
        finally:
            try:
                if started:
                    if stopped():
                        sink.abort()
                    else:
                        sink.stop()
            finally:
                sink.close()

    def guarded(fn):
        try:
            if not stopped():
                fn()
        except Exception as exc:
            errors.put(exc)
            cancelled.set()

    workers = [threading.Thread(target=guarded, args=(fn,), daemon=True)
               for fn in (generate, synth, play)]
    deadline = time.monotonic() + timeout
    launched = []
    try:
        for worker in workers:
            if stopped():
                break
            worker.start()
            launched.append(worker)
        while any(w.is_alive() for w in workers) and not stopped():
            if time.monotonic() >= deadline:
                raise TimeoutError("Voice turn exceeded deadline")
            interrupt.wait(0.01)
    finally:
        cancelled.set()
        end = time.monotonic() + grace
        for worker in launched:
            worker.join(max(0, end - time.monotonic()))
    if not errors.empty():
        raise errors.get()
    if interrupt.is_set():
        return None
    if not "".join(parts).strip():
        raise RuntimeError("No model response")
    return "".join(parts)
