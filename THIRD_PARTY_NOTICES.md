# Third-party notices

AnyDub G-1's own code is Apache-2.0 (see LICENSE). No model weights are included in this repository: the scripts download
them from their publishers, and each keeps its own licence. Check each licence before redistributing a build that bundles them.

## Models (downloaded at setup, not bundled)

| Component | Use | Licence |
|---|---|---|
| Maya 2 Native (maya-research/maya2-native) | Hindi voice | Apache-2.0 |
| Kyutai Mimi codec | Maya audio codec | CC-BY-4.0 |
| SpeechBrain ECAPA (spkrec-ecapa-voxceleb) | Maya speaker conditioning | Apache-2.0 |
| Gemma 4 E4B-it (GGUF via unsloth) | Translation | Apache-2.0 (per model card) |
| NVIDIA Parakeet TDT 0.6B v3 (ONNX export by istupakov) | Optional second-pass English ASR | CC-BY-4.0 |
| sherpa-onnx streaming zipformer (en, 2023-06-26) | Streaming English ASR | Apache-2.0 |
| 3D-Speaker CAM++ (VoxCeleb) | Speaker identity | Apache-2.0 |
| Silero VAD | Speech detection | MIT |
| Kokoro-82M (ONNX) | CPU preview voice | Apache-2.0 |
| Piper Hindi voices | CPU preview voice (optional) | see each voice's MODEL_CARD |
| Argos Translate en→hi | CPU preview translation | MIT / CC-BY (see package) |
| faster-whisper large-v3-turbo | Test-only voice intelligibility check | MIT |
| Optional research models (Veena, svara-TTS, HY-MT1.5, Hy-MT2) | Benchmarks only | see each publisher's licence; HY-MT1.5 has territorial restrictions |

## Software

| Component | Licence |
|---|---|
| llama.cpp | MIT |
| onnxruntime / onnxruntime-gpu | MIT |
| onnx-asr | MIT |
| sherpa-onnx | Apache-2.0 |
| PyTorch, Triton | BSD-3-Clause / MIT |
| Maya 2 Native inference engine (patched: `patches/maya2-native-anydub.patch`) | Apache-2.0 |
| faster-whisper, CTranslate2 | MIT |
| NumPy, soundfile, soxr, sounddevice, psutil, pycaw | BSD / MIT (see each package) |

## Test data

- Benchmarks used Blender Foundation's *Sintel* (2010) soundtrack and English captions, © Blender Foundation,
  CC-BY 3.0 (https://durian.blender.org). The audio is not included here.
- The synthetic fixtures are generated locally with Windows speech voices (`make_fixture.ps1`) and aren't included.
- No game audio or game dialogue is distributed in this repository.
