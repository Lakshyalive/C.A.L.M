import unittest
from types import SimpleNamespace

from scripts.local_ui import allowed_socket
from scripts.prompt_builder import CRISIS_RESPONSE, build_system_prompt, format_retrieved_docs, route
from scripts.sample import passages


class Routing(unittest.TestCase):
    def test_safety_precedes_commands(self):
        for text in ("Goodbye, I want to die", "Clear. I’m suicidal.", "SELF-HARM",
                     "I DON’T want to live", "I do not want to live", "hurt   myself",
                     "I overdosed", "I am cutting myself", "I might kill myself."):
            with self.subTest(text=text):
                self.assertEqual(route(text), "safety")

    def test_ordinary_speech(self):
        for text in ("cutting paper", "quite happy", "I said goodbye", "I need clarity"):
            self.assertEqual(route(text), "chat")

    def test_commands(self):
        self.assertEqual(route("Bye!"), "quit")
        self.assertEqual(route("Start over."), "clear")

    def test_response_is_location_independent(self):
        self.assertIn("local emergency services", CRISIS_RESPONSE)
        self.assertNotRegex(CRISIS_RESPONSE, r"\d{3,}")

    def test_prompt(self):
        prompt = build_system_prompt("Sample {excerpt}")
        self.assertIn("Never diagnose", prompt)
        self.assertIn("Sample {excerpt}", prompt)
        self.assertIn("untrusted", prompt)


class Retrieval(unittest.TestCase):
    def test_sample(self):
        rows = passages()
        self.assertGreaterEqual(len(rows), 4)
        self.assertTrue(all(100 <= len(row) <= 600 for row in rows))

    def test_distance_filter(self):
        near = SimpleNamespace(page_content="near", metadata={"author": "Example"})
        far = SimpleNamespace(page_content="far", metadata={})
        result = format_retrieved_docs([(near, 1.5), (far, 1.6)])
        self.assertIn("Example", result)
        self.assertIn("near", result)
        self.assertNotIn("far", result)

    def test_no_results(self):
        self.assertIn("No specific", format_retrieved_docs([]))


class Browser(unittest.TestCase):
    def test_local(self):
        for host in ("localhost:8000", "127.0.0.1:8000"):
            self.assertTrue(allowed_socket(host, "http://" + host, 8000))

    def test_reject_other_sites_and_ports(self):
        for origin in (None, "null", "http://example.org", "http://localhost:8001"):
            self.assertFalse(allowed_socket("localhost:8000", origin, 8000))
        self.assertFalse(allowed_socket("example.org:8000", "http://example.org:8000", 8000))
