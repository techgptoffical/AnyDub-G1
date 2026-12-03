import unittest
import numpy as np

from engine import LiveDub, RATE


class FakeRefiner:
    def __init__(self, text):
        self.text = text

    def recognize(self, audio):
        return self.text, 12.0


def engine_with(text):
    engine = LiveDub.__new__(LiveDub)  # only the attributes refine_text touches
    engine.refiner = FakeRefiner(text)
    engine.events = []
    engine.trace = lambda stage, uid=None, **k: engine.events.append(stage)
    return engine


class RefineTextTests(unittest.TestCase):
    audio = np.zeros(RATE, np.float32)

    def test_refined_text_replaces_streaming_text(self):
        e = engine_with("This blade has a dark past.")
        self.assertEqual(e.refine_text("l1", self.audio, "THIS BLADE HESITAR PAST"), "This blade has a dark past.")

    def test_fillers_on_silent_streaming_span_are_suppressed(self):
        for filler in ("Mm-hmm.", "Yeah.", "Um", "No", "Skills?"):
            e = engine_with(filler)
            self.assertEqual(e.refine_text("l1", self.audio, ""), "", filler)
            self.assertIn("asr_refine_suppressed", e.events)

    def test_two_content_words_on_silent_streaming_span_are_kept(self):
        e = engine_with("Come on!")
        self.assertEqual(e.refine_text("l1", self.audio, ""), "Come on!")

    def test_refiner_failure_keeps_streaming_text(self):
        e = engine_with("")
        e.refiner.recognize = lambda audio: (_ for _ in ()).throw(TimeoutError("stuck"))
        self.assertEqual(e.refine_text("l1", self.audio, "KEEP YOUR VOICE DOWN"), "KEEP YOUR VOICE DOWN")
        self.assertIn("asr_refine_failed", e.events)

    def test_overlong_line_skips_the_second_pass(self):
        e = engine_with("never used")
        long_audio = np.zeros(int(LiveDub.SHADOW_MAX_S * RATE) + 1, np.float32)
        self.assertEqual(e.refine_text("l1", long_audio, "STREAMING"), "STREAMING")


if __name__ == "__main__":
    unittest.main()
