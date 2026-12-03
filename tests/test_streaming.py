import base64
from contextlib import ExitStack, closing, contextmanager
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from characters import Characters, known_voices, set_voice
from benchmark import init_recording_reference, make, reference_timing, speaker_metrics, subtitle_reference, validate_recording_reference
from engine import LiveDub
from maya_voice import MayaVoice, maya_server, queue_deadline_ms
from player import Player, Utterance
from stereo_focus import StereoFocus
from veena import server


class StreamingTests(unittest.TestCase):
    def test_center_focus_retains_sample_alignment_across_chunks(self):
        center = np.sin(np.arange(3200)*.05).astype(np.float32)*.2
        stereo = np.column_stack((center,center))
        mixer = StereoFocus()
        actual = np.concatenate([
            mixer.feed(stereo[:190]),mixer.feed(stereo[190:1290]),
            mixer.feed(stereo[1290:]),mixer.feed(stereo[:0],last=True),
        ])
        self.assertEqual(len(actual),len(center))
        np.testing.assert_allclose(actual,center,atol=1e-5)

    def test_reference_timing_combines_split_lines_and_reports_merges(self):
        refs = [{"start":0,"end":1,"speaker":"a"},{"start":2,"end":3,"speaker":"a"},
                {"start":4,"end":5,"speaker":"b"}]
        spans = [
            {"id":"part-1","source_start":100,"source_end":100.45,"english":"a"},
            {"id":"part-2","source_start":100.4,"source_end":101,"english":"b"},
            {"id":"merged","source_start":102,"source_end":105,"english":"c d"},
        ]
        result = reference_timing(refs,spans,{"part-1","part-2"},100)
        self.assertEqual(result["reference_lines_with_85pct_recognized_time"],3)
        self.assertEqual(result["reference_lines_with_85pct_completed_time"],1)
        self.assertEqual(result["spans_covering_at_least_half_of_multiple_references"],1)
        self.assertEqual(result["labeled_cross_speaker_overlap_pairs"],0)

    def test_reference_must_match_the_recorded_audio(self):
        import wave
        with tempfile.TemporaryDirectory() as folder:
            wav = Path(folder)/"capture.wav"
            def write(amplitude):
                with wave.open(str(wav),"wb") as output:
                    output.setparams((1,2,16000,0,"NONE",""))
                    output.writeframes(np.full(16000,amplitude,dtype="<i2").tobytes())
            write(100)
            wav.with_suffix(".json").write_text(json.dumps(
                {"game":"test-renderer.exe","split":"dev","duration_s":1}),encoding="utf-8")
            path = init_recording_reference(wav,wav.with_suffix(".reference.json"))
            ref = json.loads(path.read_text(encoding="utf-8"))
            ref["lines"] = [{"start":0.1,"end":0.8,"speaker":"a","text":"Hold on."}]
            validate_recording_reference(wav,ref)
            write(101)
            with self.assertRaisesRegex(ValueError,"different recording"):
                validate_recording_reference(wav,ref)

    def test_subtitle_reference_offsets_cues_without_inventing_speakers(self):
        import wave
        with tempfile.TemporaryDirectory() as folder:
            wav=Path(folder)/"clip.wav"
            srt=wav.with_suffix(".srt")
            with wave.open(str(wav),"wb") as output:
                output.setparams((1,2,16000,0,"NONE",""))
                output.writeframes(np.full(16000,100,dtype="<i2").tobytes())
            srt.write_text("1\n00:00:10,250 --> 00:00:10,750\n<i>Hold on.</i>\n",encoding="utf-8")
            path=subtitle_reference(wav,srt,10)
            ref=json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(ref["lines"],[{"start":0.25,"end":0.75,"speaker":None,"text":"Hold on."}])
            validate_recording_reference(wav,ref)
            ref["annotation_kind"]="manual"
            with self.assertRaisesRegex(ValueError,"speaker ID"):
                validate_recording_reference(wav,ref)

    def test_pairwise_speaker_scores_keep_merges_separate_from_identity_errors(self):
        result = speaker_metrics([
            ("a","1","first"), ("a","2","second"), ("b","1","third"),
            ("b","uncertain","fourth"), ("a","1","shared"), ("b","1","shared"),
        ])
        self.assertEqual(result["same_speaker_pairs_split"],1)
        self.assertEqual(result["different_speaker_pairs_merged"],1)
        self.assertEqual(result["uncertain_lines"],1)
        self.assertEqual(result["excluded_shared_span_lines"],2)

    def test_overlap_fixture_has_simultaneous_voiced_regions(self):
        source = Path(__file__).resolve().parents[1]/"fixtures/studio"
        if not (source/"line-1.wav").is_file():
            self.skipTest("Generate the studio fixtures first: make_fixture.ps1 (Windows speech voices)")
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            make(source,"overlap",out)
            refs = json.loads((out/"overlap.json").read_text(encoding="utf-8"))["lines"]
            for first, second in ((0,1),(2,3)):
                self.assertNotEqual(refs[first]["speaker"],refs[second]["speaker"])
                self.assertAlmostEqual(refs[first]["end"]-refs[second]["start"],.60,places=3)
            self.assertEqual(reference_timing(refs,[],set(),0)["labeled_cross_speaker_overlap_pairs"],2)

    def test_serial_startup_warms_hindi_before_launching_translator(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as services:
            root = Path(folder)
            model = root/"test.gguf"
            model.touch()
            order = []

            @contextmanager
            def service(name, address):
                order.append(f"load {name}")
                yield address

            voice = Mock(palette={"lower": ("Ritvik",)})
            def chunks(*args):
                order.append("warm Hindi")
                yield np.ones(480,dtype="float32")
            voice.chunks.side_effect = chunks
            translator = Mock()
            translator.translate.side_effect = lambda text: order.append("warm translation")
            engine = LiveDub.__new__(LiveDub)
            engine.stop,engine.services,engine.trace = threading.Event(),services,Mock(out=root)
            with patch("maya_voice.maya_server",return_value=service("Maya",8000)), \
                 patch("maya_voice.MayaVoice",return_value=voice), \
                 patch("veena.server",return_value=service("Gemma","http://localhost")), \
                 patch("dub_mt.DubMT",return_value=translator):
                engine.start_gpu_services(model,512,None,64,True)
            self.assertEqual(order,["load Maya","warm Hindi","load Gemma","warm translation"])

    def test_cancelled_startup_never_spawns_backends(self):
        stop = threading.Event()
        stop.set()
        for backend in (maya_server,server):
            with self.subTest(backend=backend.__name__), patch("subprocess.Popen") as spawn:
                with self.assertRaises(InterruptedError), backend(None,stop=stop):
                    pass
                spawn.assert_not_called()

    def test_maya_first_audio_deadline_covers_measured_game_delay(self):
        with patch.dict("os.environ",{},clear=True):
            self.assertGreater(queue_deadline_ms(),3284)
        with patch.dict("os.environ",{"LIVEDUB_MAYA_QUEUE_DEADLINE_MS":"4000"}):
            self.assertEqual(queue_deadline_ms(),4000)
        with patch.dict("os.environ",{"LIVEDUB_MAYA_QUEUE_DEADLINE_MS":"nan"}):
            with self.assertRaises(ValueError):
                queue_deadline_ms()

    def test_preview_does_not_persist_or_reinforce_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "state.sqlite"
            with patch("characters.sherpa_onnx.SpeakerEmbeddingExtractor"):
                people = Characters(db, "fixture", {"lower": ("voice-m",), "higher": ("voice-f",)})
            evidence = (np.array([1, 0], dtype="<f4"), 16000, "higher")
            self.assertEqual(people.assign(evidence, persist=False)[:2], ("1", "voice-f"))
            with closing(sqlite3.connect(db)) as con:
                self.assertEqual(con.execute("SELECT count(*) FROM characters").fetchone(), (0,))
            self.assertEqual(people.assign(evidence)[:2], ("1", "voice-f"))
            people.assign(evidence, persist=False)
            with closing(sqlite3.connect(db)) as con:
                self.assertEqual(con.execute("SELECT count FROM characters").fetchone(), (1,))

    def test_competing_matches_are_uncertain_and_do_not_modify_the_cast(self):
        with tempfile.TemporaryDirectory() as folder, patch("characters.sherpa_onnx.SpeakerEmbeddingExtractor"):
            db = Path(folder)/"state.sqlite"
            people = Characters(db,"fixture",{"lower":("a","b"),"higher":("c",)})
            for i, vector in enumerate(([1,0],[0,1]), start=1):
                self.assertEqual(people.assign((np.array(vector,dtype="<f4"),16000,"lower"))[0],str(i))
            ambiguous = np.full(2,2**-.5,dtype="<f4")
            self.assertEqual(people.assign((ambiguous,16000,"lower"))[0],"uncertain")
            self.assertEqual(people.assign((np.array([1,0],dtype="<f4"),16000,"lower"))[0],"1")
            with closing(sqlite3.connect(db)) as con:
                self.assertEqual(con.execute("SELECT count FROM characters ORDER BY id").fetchall(),[(2,),(1,)])

    def test_maya_reports_clean_end_and_rejects_capacity_cutoff(self):
        pcm = np.array([1000, -2000], dtype="<i2").tobytes()
        for reason in ("aeos_argmax", "cap", None):
            with self.subTest(reason=reason):
                packets = [{"type": "speech.audio.delta", "audio": base64.b64encode(pcm).decode()}]
                if reason:
                    packets.append({"type": "speech.audio.done", "usage": {"reason": reason}})
                response = Mock(status=200, will_close=False)
                response.__iter__ = Mock(return_value=iter(b"data: " + json.dumps(p).encode() for p in packets))
                backend = MayaVoice(8000)
                backend.conn = Mock()
                backend.conn.getresponse.return_value = response
                stream = backend.chunks("नीचे झुको।", backend.palette["higher"][0])
                np.testing.assert_allclose(next(stream), np.frombuffer(pcm, "<i2") / 32768)
                with self.assertRaises(StopIteration if reason == "aeos_argmax" else RuntimeError):
                    next(stream)

    def test_each_voice_engine_preserves_the_same_character_override(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "state.sqlite"
            first = {"lower": ("a1", "a2"), "higher": ("a3",)}
            second = {"lower": ("b1", "b2"), "higher": ("b3",)}
            with patch("characters.sherpa_onnx.SpeakerEmbeddingExtractor"):
                a = Characters(db,"fixture",first)
                b = Characters(db,"fixture",second)
            evidence = (np.array([1,0],dtype="<f4"),16000,"lower")
            self.assertEqual(a.assign(evidence)[:2],("1","a1"))
            set_voice(db,"fixture",1,"a2",a.all_voices)
            self.assertEqual(b.assign(evidence)[:2],("1","b1"))
            set_voice(db,"fixture",1,"b2",b.all_voices)
            self.assertEqual(a.assign(evidence)[:2],("1","a2"))
            self.assertEqual(known_voices(db,"fixture",b.all_voices),[(1,"b2")])

    def test_player_reports_aborted_line_after_drain(self):
        player = Player(sink="clock")
        try:
            utterance = player.open(player.rate)
            utterance.push(np.full(2400, 0.1, dtype="float32"))
            utterance.error = ValueError("generation cut short")
            utterance.close()
            with self.assertRaisesRegex(RuntimeError, "generation cut short"):
                player.wait(utterance, timeout=2)
        finally:
            player.close()

    def test_stereo_callback_writes_both_channels_and_counts_device_underflow(self):
        player = Player.__new__(Player)
        player.current = Utterance(48000,48000,1)
        player.rate = 48000
        player.lock = threading.Lock()
        player.prebuffer_s = .06
        player.current.started = True
        player.current.push(np.linspace(.02,.08,64,dtype=np.float32))
        samples = np.zeros((64,2),dtype=np.float32)
        player._callback(samples,64,SimpleNamespace(outputBufferDacTime=.01,currentTime=0),
                         SimpleNamespace(output_underflow=True))
        np.testing.assert_array_equal(samples[:,0],samples[:,1])
        self.assertEqual(player.current.device_underflows,1)
        self.assertEqual(player.current.underruns,0)
        self.assertGreater(samples[0,0],0)

    def test_clause_benchmark_preserves_voice_and_rejects_an_empty_second_clause(self):
        engine = LiveDub.__new__(LiveDub)
        engine.mode, engine.split_clauses = "gpu", True
        engine.trace = Mock()
        engine.tts = Mock()
        text = "मीरा, सात बजे पुल के पास मिलना। दूसरा रास्ता बंद है।"
        engine.tts.chunks.side_effect = [iter([np.ones(320)]), iter([])]
        with self.assertRaisesRegex(ValueError,"clause 2"):
            list(engine.clause_chunks("line",text,"Ritvik"))
        self.assertEqual([c.args[1] for c in engine.tts.chunks.call_args_list],["Ritvik","Ritvik"])
        self.assertEqual([c.args[0] for c in engine.trace.call_args_list],
                         ["clauses","clause_first_chunk","clause_complete"])
        engine.split_clauses = False
        engine.tts.chunks.reset_mock(side_effect=True)
        engine.tts.chunks.return_value = iter([np.ones(320)])
        self.assertEqual(len(list(engine.clause_chunks("line",text,"Ritvik"))),1)
        engine.tts.chunks.assert_called_once_with(text,"Ritvik")


if __name__ == "__main__":
    unittest.main()
