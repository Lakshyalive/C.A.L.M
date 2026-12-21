# C.A.L.M. · Context-Aware Language Memory

[![Core checks](https://github.com/Lakshyalive/C.A.L.M/actions/workflows/ci.yml/badge.svg)](https://github.com/Lakshyalive/C.A.L.M/actions/workflows/ci.yml)
[Contribute](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [Security](SECURITY.md)

How quickly can an 8 GB laptop start speaking a response? C.A.L.M. is an
experimental English voice companion for studying that question. It retrieves
local passages and starts synthesizing the first sentence while the model
continues writing. You can test the conversation logic with Python alone.

> **For experiments with fictional prompts.** The system can miss danger, give
> harmful answers and mishear speech. It provides no clinical care or emergency
> monitoring. In immediate danger, contact local emergency services.

![Sample replay of a fictional workload question in the local interface](examples/demo.png)

*Replay of a generated response from the sample benchmark. The microphone was off.*

## Try the core in under a minute

Use Python 3.11. If you cloned before v0.2.0-alpha.1, save your own work
privately and clone again. Avoid merging old branches, which can restore removed files.

```sh
git clone --depth 1 https://github.com/Lakshyalive/C.A.L.M.git
cd C.A.L.M
python3.11 -m unittest discover -s tests -v
```

These checks exercise dialogue routing, context filtering, sample content and
browser origin rules, queue cancellation and worker deadlines. They require no network after checkout, model or microphone.

## Run local retrieval

The reference machine is an Apple Silicon Mac. Install [Ollama](https://ollama.com/)
and start the app or run `ollama serve` in a separate terminal. Keep Ollama local.
Run the following from the repository root.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-retrieval.txt
ollama pull nomic-embed-text
python -m scripts.build_database
python -m scripts.test_retrieval
```

The default build indexes four [original paragraphs](examples/reflections.txt).
The retrieval check requires the correct top match for all four queries.
On the reference run the largest positive distance was 0.514 and the nearest
runner-up was 0.912. The [hosted macOS run](https://github.com/Lakshyalive/C.A.L.M/actions/runs/50864888962)
reported 0.616 and 0.962 respectively. We use 0.70 for this fixture and check both sides in CI.
This is an in-sample check. The private corpus retains its unvalidated 1.5 cutoff. The fixture checks plumbing and is too small to evaluate answer quality.
The builder refuses to merge with an existing index. With the app stopped,
move an existing `therapy_db/` to a private backup location before rebuilding.

## Add voice and the browser UI

Allow several GB for packages and weights. With the same environment active,
install [Homebrew](https://brew.sh/) audio prerequisites and the full stack.

```sh
brew install portaudio espeak-ng
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m unittest discover -s integration -v
python -m scripts.smoke_voice
ollama pull llama3.2:3b
python therapy_voice.py
```

The smoke test synthesizes one sample sentence and checks that Whisper hears “deadline”.
It uses no audio device and may download models on first use. Allow
microphone access for the terminal. In the automatically opened private tab,
press **Start microphone**. Wait for the recording indicator and try “I have
three deadlines this week.” Pause for five seconds or click the orb to finish.
During playback click the orb to interrupt. Say “clear” to reset model history
or “quit” to exit. **Stop microphone** disables capture and cancels the turn.
Closing the authenticated tab disables capture once the server detects the
disconnect. A broken network connection can delay detection. Stop the terminal
process to end the session.

**Privacy limits.** Local inference needs no API key. Downloads, update checks
and library telemetry can involve network traffic. Check your Ollama endpoint
and tracing settings. Transcripts appear in the terminal and the active tab.
Clearing history leaves visible text in those places. The loopback UI checks
browser origins and accepts one tab with a random session token. Keep the
launch URL private and use a trusted device. Never include real conversations
in reports.

**Optional private corpus.** With full dependencies installed, use
`python -m scripts.build_database --books` only with material you have permission
to process. The legacy filename mapping lives in [the builder](scripts/build_database.py).
The default command never reads those PDFs. The index stores source text.
Keep it private.

## How a turn works

```text
Microphone → Whisper small → English routing
                             ├─ safety match → fixed response
                             ├─ clear or quit → local command
                             └─ conversation → nomic embeddings → Chroma (top 4)
                                                    ↓
                                   Llama 3.2 3B streams tokens
                                                    ↓ sentence queue
                                   Kokoro synthesizes speech
                                                    ↓ audio queue
                                   sounddevice plays at 24 kHz
```

[The main loop](therapy_voice.py) retains four completed conversation pairs.
[Each turn](scripts/pipeline.py) has separate generation, synthesis and playback
workers. Playback checks cancellation between 20 ms blocks. The application
allows 180 seconds from the start of retrieval through playback, plus one
second for worker shutdown. Retrieval has a 30-second limit and Ollama chat
uses a 60-second network inactivity timeout. Recording and transcription are
outside that budget. The queues hold up to four sentences and two audio arrays.
Stopping during retrieval discards its result. Audio opens only once the
first synthesized block is available. A blocked native call
may outlive this grace period. Cancellation cannot retract already buffered sound.
[The browser bridge](scripts/web_server.py) delivers transcript updates and
forwards interruption events. [Routing](scripts/prompt_builder.py) runs before
commands and retrieval. Its English phrase list can both miss and overflag
statements. The [fictional routing cases](tests/safety_cases.json) track misses
and false positives separately. These are regression tests, not a clinical
evaluation. The model can ignore prompt instructions. See the
[safety test plan](CONTRIBUTING.md#safety-checks).

## Measuring the wait

From a sample index and the full voice environment, run

```sh
python -m scripts.benchmark --trials 10 > results.jsonl
```

The benchmark retrieves the same workload query once with a fixed 1.5 cutoff
to hold the original benchmark context constant. Both paths consume the same
seeded Ollama stream settings. Blocking buffers the entire answer before
synthesis. Streaming sends completed sentences to Kokoro as they arrive.
After one warm-up per mode, paired trials alternate execution order.

The first-write interval begins before worker creation and ends at the first
write to a silent sink paced at 24 kHz. Total time includes simulated playback.
The JSON lines report generated text, failures, mismatched pairs, medians and
nearest-rank p95. With ten trials p95 is the maximum. These timings exclude
recording, transcription, retrieval and physical speaker latency.

### M1 sample run

These measurements predate the bounded queues and delayed speaker opening in
v0.2.0-alpha.1. They describe the earlier pipeline.

[Raw paired trials](examples/m1-sample.jsonl) · Apple M1, 8 GB, macOS 26.3.1,
Python 3.11.15, Ollama 0.24.0, Llama 3.2 3B, Kokoro 0.9.4, af_heart at 0.92×.
The input was the fictional workload question above, with the four-passage
sample index. All twenty replies contained the same text.

| Mode | Trials | First write median | First write p95 | Total median | Total p95 | Failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blocking | 10 | 13.81 s | 25.70 s | 29.09 s | 41.27 s | 0 |
| Streaming | 10 | 10.34 s | 17.51 s | 26.53 s | 36.96 s | 0 |

Streaming reached the first write earlier in 9 of 10 pairs. Installation,
browser rendering and other model checks overlapped portions of this run.
The spread includes that background activity. Repeat on an idle machine with
more prompts before generalizing the result.

## Troubleshooting

| Symptom | Next check |
| --- | --- |
| Ollama connection refused | Run `ollama list` and check the local server and model names. |
| Empty or interrupted build | Move the incomplete database aside, then rerun the builder. |
| Microphone silent | Check macOS Privacy & Security → Microphone and run `python -m scripts.test_mic`. |
| CoreAudio error -9986 | Close competing audio apps and restart the process. |
| Browser reconnects | Use the tab opened by the app. Restart the process if the session token was lost. |

Maintained by [Lakshya Soni](https://github.com/Lakshyalive).

## License

The original code, documentation and sample in this version are available
under the [MIT License](LICENSE). Third-party books, media, models and
dependencies retain their own terms. No rights to those materials are granted
by this license.
