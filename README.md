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

## Try the core in under a minute

Use Python 3.11. A shallow clone skips earlier versions containing third-party
PDFs and large media. Use a fresh directory for the sample.

```sh
git clone --depth 1 https://github.com/Lakshyalive/C.A.L.M.git
cd C.A.L.M
python3.11 -m unittest discover -s tests -v
```

These checks exercise dialogue routing, context filtering, sample content and
browser origin rules. They require no network after checkout, model or microphone.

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
For example, the first query about deadlines should surface the paragraph about
workload. The fixture checks plumbing and is too small to evaluate answer quality.
The builder refuses to merge with an existing index. With the app stopped,
move an existing `therapy_db/` to a private backup location before rebuilding.

## Add voice and the browser UI

Allow several GB for packages and weights. With the same environment active,
install [Homebrew](https://brew.sh/) audio prerequisites and the full stack.

```sh
brew install portaudio espeak-ng
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
python therapy_voice.py
```

The first start can download Whisper, Kokoro and language resources. Allow
microphone access for the terminal. Open http://127.0.0.1:8000 if the browser
doesn't open. Try “I have three deadlines this week.” Pause for about five
seconds. Click the orb to interrupt playback. Say “clear” to reset model
history or “quit” to exit. Closing a tab does not stop the microphone. Stop
the terminal process when finished.

**Privacy limits.** Local inference needs no API key. Downloads, update checks
and library telemetry can involve network traffic. Check your Ollama endpoint
and tracing settings. Transcripts appear in the terminal and connected tabs.
Clearing history leaves visible text in those places. The loopback UI checks
browser origins but has no authentication. Use a trusted machine, keep the
port private and never include real conversations in reports.

**Optional private corpus.** With full dependencies installed, use
`python -m scripts.build_database --books` only with material you have permission
to process. The legacy filename mapping lives in [the builder](scripts/build_database.py).
The default command never reads those PDFs. The index stores source text.
Keep it private. Older Git commits contain third-party material outside the
scope of this project's licensing.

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

[The main loop](therapy_voice.py) coordinates generation, synthesis and playback.
[The browser bridge](scripts/web_server.py) delivers transcript updates and
forwards interruption events. [Routing](scripts/prompt_builder.py) runs before
commands and retrieval. Its English phrase list can both miss and overflag
statements. The model can ignore prompt instructions. See the
[safety test plan](CONTRIBUTING.md#safety-checks).

## Measuring the wait

An earlier M1 MacBook Air run with 8 GB RAM and 7,379 indexed passages
reported **12.48 s** to synthesize a complete blocking reply and **4.35 s**
to prepare the first streamed sentence. The experiments used different prompts,
different retrieval times and different amounts of speech. These figures
illustrate the original motivation. They cannot isolate the effect of threading
or predict results on the sample. Neither measures the speaker's acoustic onset.

```sh
python -m scripts.test_blocking_latency
python -m scripts.diagnose_latency
```

Report the commit, hardware, model versions, corpus size and warm-up state.
Record multiple runs including failures. The [roadmap](ROADMAP.md) describes
how to make the comparison more rigorous.

## Troubleshooting

| Symptom | Next check |
| --- | --- |
| Ollama connection refused | Run `ollama list` and check the local server and model names. |
| Empty or interrupted build | Move the incomplete database aside, then rerun the builder. |
| Microphone silent | Check macOS Privacy & Security → Microphone and run `python -m scripts.test_mic`. |
| CoreAudio error -9986 | Close competing audio apps and restart the process. |
| Browser reconnects | Use the exact loopback URL above and check port 8000 is available. |

Maintained by [Lakshya Soni](https://github.com/Lakshyalive).

## License

The original code, documentation and sample in this version are available
under the [MIT License](LICENSE). Third-party books, media, models and
dependencies retain their own terms. No rights to those materials are granted
by this license.
