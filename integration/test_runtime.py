import unittest
from unittest.mock import patch, Mock

import numpy as np
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import therapy_voice
from scripts import voice_input, web_server as ui
from scripts.sample import passages
from scripts.test_retrieval import evaluate


class Runtime(unittest.TestCase):
    def test_microphone_frames(self):
        def open_stream(callback, size):
            for value in [0.] * 8 + [.5] + [0.] * 4:
                callback(np.full((size, 1), value), size, None, None)
            return Mock()

        with patch.object(voice_input, "_open_input_stream", open_stream), \
                patch.object(voice_input, "SILENCE_SECONDS", 0), \
                patch.object(voice_input, "MIN_SPEECH_SECS", 0):
            audio = voice_input.record_until_silence()
        self.assertEqual(np.flatnonzero(audio)[0], 6 * 800)

    def test_socket_lifecycle(self):
        client = TestClient(ui.app)
        url = "ws://127.0.0.1:8000/ws"
        headers = {"origin": "http://127.0.0.1:8000"}
        with client.websocket_connect(url, headers=headers) as ws:
            ws.send_text("invalid")
            with self.assertRaises(WebSocketDisconnect):
                ws.receive_json()
        with client.websocket_connect(url, headers=headers) as ws:
            ws.send_text(ui.SESSION)
            self.assertFalse(ws.receive_json()["enabled"])
            ws.send_json({"action": "start"})
            self.assertTrue(ws.receive_json()["enabled"])
            with client.websocket_connect(url, headers=headers) as other:
                other.send_text(ui.SESSION)
                with self.assertRaises(WebSocketDisconnect):
                    other.receive_json()
        self.assertFalse(ui.mic_enabled.is_set())
        self.assertTrue(ui.stop_listening_event.is_set())

    def test_wrong_passage_fails(self):
        db = Mock()
        db.get.return_value = {"documents": passages()}
        db.similarity_search_with_score.return_value = [(Mock(page_content="wrong"), .1)] * 2
        with self.assertRaises(AssertionError):
            evaluate(db)

    def test_interrupted_app_history(self):
        store = Mock()
        store.similarity_search_with_score.return_value = []
        history = []
        sink = Mock()
        sink.write.side_effect = lambda data: ui.interrupt_event.set()
        ui.interrupt_event.clear()
        with patch.object(therapy_voice.model_client, "chat", return_value=[{"message": {"content": "Hi."}}]), \
                patch.object(therapy_voice, "output", return_value=sink), \
                patch.object(therapy_voice, "audio_for", return_value=[1] * 1000):
            therapy_voice.stream_response_with_voice(store, "test", history, None)
        self.assertEqual(history, [])
        sink.abort.assert_called_once()

    def test_reconnect_reports_current_state_without_transcript_replay(self):
        client = TestClient(ui.app)
        url = "ws://127.0.0.1:8000/ws"
        headers = {"origin": "http://127.0.0.1:8000"}
        with patch.object(ui, "_state", "thinking"):
            with client.websocket_connect(url, headers=headers) as ws:
                ws.send_text(ui.SESSION)
                self.assertEqual(ws.receive_json(), {"type": "state", "value": "thinking",
                                                     "enabled": False})
                ws.send_json({"action": "start"})
                self.assertTrue(ws.receive_json()["enabled"])
                ws.send_json({"action": "stop"})
                self.assertFalse(ws.receive_json()["enabled"])
                self.assertTrue(ui.stop_listening_event.is_set())
                self.assertTrue(ui.interrupt_event.is_set())


class Cancellation(unittest.TestCase):
    def setUp(self):
        ui.interrupt_event.clear()
        self.addCleanup(ui.interrupt_event.clear)
        self.store = Mock()
        self.store.similarity_search_with_score.return_value = []

    def check_cancelled(self, allow_state=False):
        history = []
        with patch.object(therapy_voice.model_client, "chat") as model, \
                patch.object(therapy_voice, "output") as output, \
                patch.object(therapy_voice, "send_to_ui") as send:
            if allow_state:
                send.side_effect = lambda msg: ui.interrupt_event.set()
            reply, _, _ = therapy_voice.stream_response_with_voice(self.store, "test", history, None)
            self.assertIsNone(reply)
            self.assertEqual(history, [])
            model.assert_not_called()
            output.assert_not_called()
            if not allow_state:
                send.assert_not_called()

    def test_cancel_before_retrieval(self):
        ui.interrupt_event.set()
        self.check_cancelled()
        self.store.similarity_search_with_score.assert_not_called()

    def test_cancel_during_retrieval(self):
        def search(*args, **kwargs):
            ui.interrupt_event.set()
            return []

        self.store.similarity_search_with_score.side_effect = search
        self.check_cancelled()
        self.store.similarity_search_with_score.assert_called_once()

    def test_cancel_blocked_retrieval(self):
        import threading
        import time
        release = threading.Event()

        def search(*args, **kwargs):
            ui.interrupt_event.set()
            release.wait(3)
            return []

        self.store.similarity_search_with_score.side_effect = search
        start = time.monotonic()
        try:
            self.check_cancelled()
            self.assertLess(time.monotonic() - start, 1)
        finally:
            release.set()

    def test_cancel_before_model_request(self):
        self.check_cancelled(allow_state=True)
