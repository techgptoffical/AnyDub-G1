"""CPU voice candidates. The streaming interface yields only complete inference chunks."""
from pathlib import Path
import json
import re
import shutil
import subprocess
import numpy as np
import onnxruntime as ort

from fetch_models import ASSETS, VOICES


def cpu_session(path, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Kokoro:
    rate = 24000
    voices = VOICES
    version = "kokoro-int8-1939ad2-hi-1"

    def __init__(self, threads=2):
        root = ASSETS / "kokoro"
        self.espeak = shutil.which("espeak-ng")
        if not self.espeak:
            raise RuntimeError("Install eSpeak NG or add its executable to PATH for Kokoro phonemization.")
        self.session = cpu_session(root / "onnx/model_quantized.onnx", threads)
        self.vocab = json.loads((root / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
        self.styles = {voice: np.fromfile(root / f"voices/{voice}.bin", dtype="<f4").reshape(-1,256) for voice in self.voices}

    def phonemes(self, text):
        # eSpeak omits punctuation in its CLI output. Retain the original phrasing explicitly.
        parts = re.split(r'([,;:.!?…—।॥]+)', text)
        result = []
        for i, part in enumerate(parts):
            if i % 2:
                result.append(part.replace("।", ".").replace("॥", "."))
            elif part.strip():
                raw = subprocess.run([self.espeak, "-q", "-b", "1", "-v", "hi", "--ipa=2", "--tie=^", "--stdin"],
                                     input=part.encode("utf-8"), capture_output=True, check=True, timeout=10,
                                     creationflags=subprocess.CREATE_NO_WINDOW).stdout.decode("utf-8")
                phones = " ".join(raw.split())
                for old, new in (("a^ɪ","I"),("a^ʊ","W"),("d^z","ʣ"),("d^ʒ","ʤ"),("e^ɪ","A"),
                                 ("o^ʊ","O"),("ə^ʊ","Q"),("s^s","S"),("t^s","ʦ"),("t^ʃ","ʧ"),("ɔ^ɪ","Y")):
                    phones = phones.replace(old, new)
                result.append(phones.replace("^", "").replace("-", ""))
        return " ".join(result)

    def chunks(self, text, voice):
        phones = self.phonemes(text)
        ids = [self.vocab[ch] for ch in phones if ch in self.vocab]
        if not ids:
            raise ValueError("Hindi text produced no usable phonemes")
        if len(ids) > 510:
            words = text.split()
            if len(words) < 2:
                raise ValueError("Word exceeds the voice model context")
            cut = len(words) // 2
            for part in (words[:cut], words[cut:]):
                yield from self.chunks(" ".join(part), voice)
            return
        inputs = {"input_ids": np.array([[0, *ids, 0]], dtype="int64"),
                  "style": self.styles[voice][len(ids)-1][None, :],
                  "speed": np.array([1.0], dtype="float32")}
        yield self.session.run(None, inputs)[0].reshape(-1)


class Piper:
    voices = ("priyamvada", "pratham")
    rate = 22050
    version = "piper-hi-5ec43b1"

    def __init__(self, threads=2):
        from piper import PiperVoice
        from piper.config import PiperConfig
        self.models = {}
        for name in self.voices:
            path = ASSETS / f"piper/{name}/hi_IN-{name}-medium.onnx"
            config = PiperConfig.from_dict(json.loads(Path(str(path) + ".json").read_text(encoding="utf-8")))
            self.models[name] = PiperVoice(session=cpu_session(path, threads), config=config)

    def chunks(self, text, voice):
        for chunk in self.models[voice].synthesize(text.replace("।", ".")):
            yield chunk.audio_float_array


def level(audio, rms_target=0.11):
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("Voice returned empty or non-finite samples")
    power = float(np.sqrt(np.mean(audio**2)))
    peak = float(np.max(np.abs(audio)))
    if peak < 0.0001:
        raise ValueError("Voice returned silence")
    return audio * min(rms_target / max(0.0001, power), 0.94 / peak, 4.0)

