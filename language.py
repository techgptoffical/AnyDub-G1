"""Real online English ASR and the offline EN→HI research baseline."""
import re
import numpy as np
import sherpa_onnx
from fetch_models import ASSETS


class EnglishASR:
    def __init__(self, threads=1, decoder="greedy_search", model="zipformer"):
        stages = ("encoder","decoder","joiner")
        if model == "nemotron":
            root = ASSETS/"asr-nemotron/sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25"
            paths = {stage:root/f"{stage}.int8.onnx" for stage in stages}
        else:
            root = ASSETS/"asr"
            paths = {stage:next(root.glob(stage+"-*.onnx"),root/f"{stage}.onnx") for stage in stages}
        for file in (*paths.values(), root/"tokens.txt"):
            if not file.is_file():
                raise FileNotFoundError(f"Missing {model} recognition model file: {file}")
        models = {stage:str(path) for stage,path in paths.items()}
        self.model = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(root / "tokens.txt"), **models, num_threads=threads, sample_rate=16000,
            feature_dim=80, decoding_method=decoder, max_active_paths=4, enable_endpoint_detection=False)

    def stream(self):
        return self.model.create_stream()

    def feed(self, stream, samples):
        stream.accept_waveform(16000, samples)
        while self.model.is_ready(stream):
            self.model.decode_stream(stream)
        return self.model.get_result(stream).strip()

    def finish(self, stream):
        # Flush acoustic lookahead. This padding is never included in source duration.
        stream.accept_waveform(16000, np.zeros(6400, dtype=np.float32))
        stream.input_finished()
        while self.model.is_ready(stream):
            self.model.decode_stream(stream)
        return self.model.get_result(stream).strip()


class HindiMT:
    version = "argos-en_hi-1.1-beam4"
    def __init__(self, threads=1):
        import ctranslate2
        import sentencepiece
        root = ASSETS / "mt/en_hi"
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(root / "sentencepiece.model"))
        self.model = ctranslate2.Translator(str(root / "model"), device="cpu", compute_type="int8",
                                           inter_threads=1, intra_threads=threads)

    def translate(self, english):
        text = english.strip().capitalize() if english.isupper() else english.strip()
        # Do not silently discard a long line at the model's input or output length limit.
        pieces = self.tokenizer.encode(text, out_type=str)
        if not pieces or len(pieces) > 400:
            raise ValueError("Translation input empty or exceeds the tested context")
        cap = min(512, max(72, 3*len(pieces)+16))
        result = self.model.translate_batch([pieces], beam_size=4, replace_unknowns=True, max_input_length=0,
                                            max_decoding_length=cap, length_penalty=0.2)[0].hypotheses[0]
        if len(result) >= cap:
            raise ValueError("Translation reached output length limit")
        hindi = self.tokenizer.decode(result).strip()
        if not re.search("[\u0900-\u097f]", hindi):
            raise ValueError("Translation returned no Hindi text")
        return hindi

