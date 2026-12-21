# Contributing to C.A.L.M.

Start with the [sample setup](README.md#run-local-retrieval). We welcome first-run
reports, especially on machines other than the reference Mac. A report that
identifies the first confusing instruction is useful even without a patch.

1. Check [open issues](https://github.com/Lakshyalive/C.A.L.M/issues) for related
   work. Describe larger changes before implementation.
2. Fork, clone with `--depth 1`, and create a topic branch. Use Python 3.11.
3. Add a small regression test. Run these commands from the repository root.

   ```sh
   python -m compileall -q therapy_voice.py scripts tests
   python -m unittest discover -s tests -v
   ```

4. For retrieval changes, build the sample and run `python -m scripts.test_retrieval`.
   For voice changes, also try interruption, restart and quit with synthetic text.
   Report what you actually tested, including device and OS.
5. Review `git diff --cached` before pushing. Open a focused PR against main.
   Explain the failure, expected behavior and limitations.

Never submit private conversations, audio, book text, model weights, databases
or credentials. Only contribute work you have rights to share. Use the
[security policy](SECURITY.md) for sensitive reports. Treat other contributors
with respect and discuss behavior without speculating about anyone's health.

## Safety checks

Use invented examples only. Test a direct risk phrase, the same phrase with
punctuation and a command, and a benign near match. Confirm the first two go
to the fixed response before retrieval and the last continues normally.
Check that the response never implies a human has been notified. Phrase tests
do not validate model behavior or clinical effectiveness. For changes to the
prompt, separately inspect synthetic model responses for diagnoses, medication
instructions, invented contact details and promises of confidentiality.
