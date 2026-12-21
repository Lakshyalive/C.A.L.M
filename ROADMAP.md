# Development roadmap

## Verified on hosted macOS and Linux runners

[Hosted macOS checks](https://github.com/Lakshyalive/C.A.L.M/actions/runs/50864888962)
installed the voice stack, ran synthetic microphone and playback tests and
verified all four sample rankings against Ollama and Chroma. The Linux jobs
tested the model-free pipeline on Python 3.11 and 3.12.

The [turn pipeline](scripts/pipeline.py) checks interruptions between blocks.
The [matched benchmark](scripts/benchmark.py) compares the time to first write
and total duration with a simulated device. See the README for reproduction.

## Remaining work before a stable release

1. Collect a [first-run report](https://github.com/Lakshyalive/C.A.L.M/issues/1)
   from an independent tester with real audio hardware. Record OS, memory,
   Python and Ollama versions, setup friction and whether playback actually
   stops. Use fictional input and omit recordings.
2. Measure physical onset and interruption delay separately from simulated
   playback. Compare cold and warm results on at least two devices.
3. Test retrieval distance on unseen paraphrases and unrelated queries.
   Review missed risk phrases and false positives using invented examples.
4. Document which models need network access at first launch and verify a
   subsequent offline run from a populated cache.
