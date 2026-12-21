"""Matched post-transcription benchmark with a paced, silent output device."""
import argparse
import json
import math
import statistics
import threading
import time

from scripts.pipeline import run_turn
from scripts.config import RATE, OPTIONS, LLM_MODEL, EMBED_MODEL, DB_DIR, TOP_K, VOICE, SPEED
from scripts.prompt_builder import build_system_prompt, format_retrieved_docs


class PacedSink:
    def __init__(self):
        self.first = None

    def start(self):
        self.until = time.perf_counter()

    def write(self, block):
        now = time.perf_counter()
        if self.first is None:
            self.first = now
        self.until = max(now, self.until) + len(block) / RATE
        time.sleep(max(0, self.until - time.perf_counter()))

    def stop(self):
        pass

    abort = close = stop


def summary(rows):
    result = {}
    for mode in ("blocking", "streaming"):
        trials = [r for r in rows if r["mode"] == mode]
        ok = [r for r in trials if "error" not in r]
        stats = {"trials": len(trials), "failed": len(trials) - len(ok)}
        for key in ("first_write_s", "total_s"):
            values = sorted(r[key] for r in ok)
            if values:
                stats[key] = {"median": statistics.median(values),
                              "p95": values[math.ceil(.95 * len(values)) - 1]}
        result[mode] = stats
    return result


def main():
    import ollama
    import numpy as np
    from kokoro import KPipeline
    from langchain_chroma import Chroma
    from langchain_ollama import OllamaEmbeddings
    from scripts.sample import passages

    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("Use at least one pair")
    db = Chroma(collection_name="therapy_knowledge", persist_directory=DB_DIR,
                embedding_function=OllamaEmbeddings(model=EMBED_MODEL))
    if sorted(db.get(limit=5)["documents"]) != sorted(passages()):
        raise SystemExit("Build the four-passage sample first")
    query = "I have three deadlines this week. Please reply in two short sentences."
    docs = db.similarity_search_with_score(query, k=TOP_K)
    prompt = build_system_prompt(format_retrieved_docs(docs, distance_limit=1.5))
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": query}]
    options = dict(OPTIONS, temperature=0, seed=17, num_predict=60)
    tts = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")

    def generate():
        for chunk in ollama.chat(model=LLM_MODEL, messages=messages,
                                 options=options, stream=True):
            yield chunk["message"]["content"]

    def synth(text):
        return np.concatenate([audio for _, _, audio in tts(text, voice=VOICE, speed=SPEED)
                               if audio is not None])

    rows = []
    modes = ["blocking", "streaming"]
    for pair in range(args.trials + 1):
        for mode in modes[::(-1 if pair % 2 else 1)]:
            sink = PacedSink()
            row = {"pair": pair, "mode": mode}
            start = time.perf_counter()
            try:
                reply = run_turn(generate, synth, lambda: sink,
                                 threading.Event(), blocking=mode == "blocking")
                row.update(first_write_s=sink.first - start,
                           total_s=time.perf_counter() - start, text=reply)
            except Exception as exc:
                row["error"] = str(exc)
                if not pair:
                    raise
            if pair:
                rows.append(row)
                print(json.dumps(row), flush=True)
    print(json.dumps({"summary": summary(rows), "options": options, "model": LLM_MODEL,
                      "mismatched_pairs": sum(a.get("text") != b.get("text")
                                              for a, b in zip(rows[::2], rows[1::2]))}))
    if any("error" in r for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
