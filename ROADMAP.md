# Development roadmap

The next milestone is a reproducible voice run on a second machine. Work is
ordered by what will make that result easier to evaluate. Dates depend on
testing and contributor availability.

## 1. Verify a fresh install on another device

Run the README from a shallow clone and an empty environment. Record the OS,
CPU, RAM, Python and Ollama versions, top match for each sample query and any
audio setup changes. Use invented input. A redacted report plus a documentation
fix or a confirmed working setup completes this task.

## 2. Test interruption without physical audio

Inject a fake token stream, synthesizer and output sink into the voice loop.
Cover interruption during generation and playback. Assert workers stop within
a timeout, no old audio reaches the next turn and a second turn succeeds in CI.

## 3. Compare latency with matched inputs

Use identical prompts, retrieved text, model settings and warm-up for both
modes. Measure time to first audio write and total duration separately. Emit
machine-readable results for at least ten runs per mode with median, p95 and
failure counts. Include device details and a sample-only reproduction command.

## Before a stable release

Review safety false positives and missed cases with synthetic prompts, verify
model download behavior on first launch, and review third-party asset rights
before adding any demo recordings.
