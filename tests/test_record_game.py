from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

from record_game import RATE, record


class GameRecordingTests(unittest.TestCase):
    def test_reported_discontinuity_preserves_the_source_timeline(self):
        def frames(pid, stop, event, *, channels):
            yield np.full(320,1500,dtype="<i2"),100.00
            event("capture_discontinuity")
            yield None,100.08
            yield np.full(320,-1500,dtype="<i2"),100.08

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"capture.wav"
            with patch("record_game.live_frames",frames), redirect_stdout(io.StringIO()):
                meta = record(9000,1,path,{})
            with wave.open(str(path),"rb") as f:
                audio = np.frombuffer(f.readframes(f.getnframes()),"<i2")
            self.assertEqual(len(audio),round(.10*RATE))
            np.testing.assert_array_equal(audio[320:-320],0)
            self.assertEqual(meta["inserted_silence_samples"],960)
            self.assertEqual(meta["captured_samples"],640)
            self.assertEqual(meta["capture_gaps"][0]["sample_offset"],320)
            self.assertEqual(meta["captured_peak_pcm"],1500)
            self.assertEqual(meta["captured_rms_pcm"],1500)

    def test_capture_failure_leaves_a_marked_partial_recording(self):
        def frames(pid, stop, event, *, channels):
            yield np.full(320,1500,dtype="<i2"),100
            raise OSError("capture failed")

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"partial.wav"
            with patch("record_game.live_frames",frames), self.assertRaisesRegex(OSError,"capture failed"):
                record(9000,1,path,{})
            sidecar = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(sidecar["status"],"capture_failed")
            with wave.open(str(path),"rb") as f:
                self.assertEqual(f.getnframes(),320)

    def test_stereo_recording_keeps_frames_channels_and_levels_separate(self):
        def frames(pid, stop, event, *, channels):
            self.assertEqual(channels,2)
            yield np.tile(np.array([1000,-1000],dtype="<i2"),(320,1)),100
            yield None,100.06
            yield np.tile(np.array([-2000,2000],dtype="<i2"),(320,1)),100.06

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"stereo.wav"
            with patch("record_game.live_frames",frames), redirect_stdout(io.StringIO()):
                meta = record(9000,1,path,{},channels=2)
            with wave.open(str(path),"rb") as stream:
                self.assertEqual((stream.getnchannels(),stream.getnframes()),(2,1280))
                pcm = np.frombuffer(stream.readframes(1280),dtype="<i2").reshape(-1,2)
            np.testing.assert_array_equal(pcm[0],[1000,-1000])
            np.testing.assert_array_equal(pcm[320:960],0)
            np.testing.assert_array_equal(pcm[-1],[-2000,2000])
            self.assertEqual(meta["captured_samples"],640)
            self.assertEqual(meta["inserted_silence_samples"],640)
            self.assertAlmostEqual(meta["captured_rms_pcm"],(2_500_000)**.5)
