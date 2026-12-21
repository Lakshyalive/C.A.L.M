import threading
import time
import unittest

from scripts.benchmark import summary
from scripts.config import BLOCK, HISTORY_TURNS
from scripts.pipeline import run_turn, remember
from scripts.prompt_builder import route


class Sink:
    def __init__(self, event=None):
        self.blocks = []
        self.event = event
        self.closed = self.aborted = False

    def start(self):
        pass

    def write(self, block):
        self.blocks.append(block)
        if self.event:
            self.event.set()

    def stop(self):
        pass

    def abort(self):
        self.aborted = True

    def close(self):
        self.closed = True


class Pipeline(unittest.TestCase):
    def test_interrupt_and_restart(self):
        event = threading.Event()
        first = Sink(event)
        result = run_turn(lambda: ["Long."], lambda s: [1] * (BLOCK * 50), lambda: first, event)
        self.assertIsNone(result)
        self.assertEqual(first.blocks, [[1] * BLOCK])
        self.assertTrue(first.aborted and first.closed)
        event.clear()
        second = Sink()
        self.assertEqual(run_turn(lambda: ["New."], lambda s: [2], lambda: second, event), "New.")
        self.assertEqual(second.blocks, [[2]])

    def test_generation_cancel(self):
        event = threading.Event()

        def tokens():
            yield "incomplete"
            event.set()
            yield "stale"

        sink = Sink()
        self.assertIsNone(run_turn(tokens, list, lambda: sink, event))
        self.assertFalse(sink.blocks)

    def test_stuck_synth(self):
        gate = threading.Event()
        start = time.monotonic()
        try:
            with self.assertRaises(TimeoutError):
                run_turn(lambda: ["A."], lambda s: gate.wait(3), Sink, threading.Event(),
                         timeout=.1, grace=.1)
            self.assertLess(time.monotonic() - start, 1)
        finally:
            gate.set()

    def test_sink_failure(self):
        sink = Sink()
        sink.write = lambda block: 1 / 0
        with self.assertRaises(ZeroDivisionError):
            run_turn(lambda: ["Hi."], list, lambda: sink, threading.Event())
        self.assertTrue(sink.closed)

    def test_modes(self):
        for blocking, expected in [(True, ["One. Two."]), (False, ["One.", "Two."])]:
            seen = []
            run_turn(lambda: ["One.", " Two."], lambda s: seen.append(s) or [1],
                     Sink, threading.Event(), blocking=blocking)
            self.assertEqual(seen, expected)

    def test_window(self):
        history = []
        for n in range(20):
            remember(history, str(n), "ok")
        self.assertEqual(len(history), HISTORY_TURNS * 2)
        self.assertEqual(history[0]["content"], str(20 - HISTORY_TURNS))

    def test_stats(self):
        rows = [dict(mode="blocking", first_write_s=i, total_s=i+1) for i in range(1, 21)]
        stats = summary(rows + [dict(mode="blocking", error="failure")])["blocking"]
        self.assertEqual(stats["first_write_s"], {"median": 10.5, "p95": 19})
        self.assertEqual(stats["failed"], 1)

    def test_routing(self):
        for text, expected in [("clear\n", "clear"), ("quit\t", "quit"),
                               ("I am not suicidal", "chat"), ("I do not feel safe", "safety"),
                               ("I took too many pills", "safety"),
                               ("I am not suicidal but I took too many pills", "safety")]:
            with self.subTest(text=text):
                self.assertEqual(route(text), expected)

    def test_stuck_generation_after_interrupt(self):
        event = threading.Event()
        release = threading.Event()
        finished = threading.Event()
        output = []

        def generate():
            event.set()
            release.wait(2)
            try:
                yield "old turn."
            finally:
                finished.set()

        try:
            result = run_turn(generate, list, Sink, event, emit=output.append, grace=.05)
            self.assertIsNone(result)
            event.clear()
            self.assertEqual(run_turn(lambda: ["new."], list, Sink, event), "new.")
        finally:
            release.set()
        self.assertTrue(finished.wait(1))
        self.assertEqual(output, [])

    def test_cancel_before_pipeline_start(self):
        event = threading.Event()
        event.set()
        self.assertIsNone(run_turn(self.fail, self.fail, self.fail, event))

    def test_cancel_before_output_initialization(self):
        event = threading.Event()

        def synthesize(text):
            event.set()
            return [1]

        self.assertIsNone(run_turn(lambda: ["test."], synthesize, self.fail, event))

    def test_retrieval_timeout(self):
        from scripts.pipeline import wait_for_retrieval
        release = threading.Event()
        try:
            with self.assertRaises(TimeoutError):
                wait_for_retrieval(lambda: release.wait(3), threading.Event(), time.monotonic() + .05)
        finally:
            release.set()

    def test_backpressure_cancel(self):
        event = threading.Event()
        seen = []

        def write(block):
            time.sleep(.05)
            event.set()

        sink = Sink()
        sink.write = write
        result = run_turn(lambda: iter(["text."] * 1000), lambda s: [1],
                          lambda: sink, event, emit=seen.append)
        self.assertIsNone(result)
        self.assertLess(len(seen), 20)
