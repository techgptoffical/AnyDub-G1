# AnyDub G-1 — LiveDub Engine

**Any Game. Your Language.** · Developer: **TECH GPT**

AnyDub G-1 is an open-source Windows app that dubs English PC game dialogue into natural, conversational Hindi
**live, while you play**. It needs no subtitles. It listens to the game's own audio, recognises who is speaking, translates
each line into dubbing-style Hindi, gives each character a persistent Hindi voice, and plays it through your speakers
while briefly lowering the game's volume. Everything runs locally on your own PC: no paid APIs, no subscriptions and no
per-minute charges.

> **Status: early preview (beta).** It works end to end in real gameplay (tested on GTA V Enhanced), but it is not yet
> release quality. See [Current performance](#current-performance) and [Known limitations](#known-limitations).

## How it works

```
game process audio ──► speech detection ──► English ASR ──► speaker identity ──► Hindi translation ──► Hindi voice ──► speakers
 (WASAPI per-process)   (Silero VAD)         (zipformer +      (CAM++ voiceprint,   (Gemma 4 E4B,         (Maya 2 Native,    (persistent
                                              optional          per-game memory)      dubbing-style          streaming,          low-latency
                                              Parakeet pass)                          prompt, context)       19 Hindi voices)    output, ducking)
```

| Stage | Technology | Runs on |
|---|---|---|
| Game audio capture | WASAPI process-loopback helper (`capture/`, .NET 10). Captures only the chosen game | CPU |
| Speech detection | Silero VAD, adaptive end-of-line | CPU |
| Recognition | sherpa-onnx streaming zipformer; optional second pass with NVIDIA Parakeet TDT 0.6B v3 | CPU / GPU |
| Speaker identity | 3D-Speaker CAM++ embeddings, per-game character memory | CPU |
| Translation | Gemma 4 E4B (llama.cpp) with a dubbing-script prompt, dialogue context and speaker gender | GPU |
| Hindi voice | Maya 2 Native (streaming, int8 backbone kernels, patched for 16 GB Windows PCs) | GPU |
| Playback | Persistent WASAPI stream, ordered lines, catch-up tempo (WSOLA), game ducking | CPU |

## Requirements

- Windows 11, 64-bit
- NVIDIA GPU with **16 GB VRAM** (developed on an RTX 5060 Ti 16 GB) and 16 GB RAM with a growable pagefile
- Python 3.11, the .NET 10 runtime (for the capture helper) and Git
- About 25 GB of disk space for models (downloaded separately; weights are not in this repository)

The cinematic GPU setup is still developer-oriented. See [INSTALL.md](INSTALL.md) for the Windows preview installer, the
CPU preview mode and the GPU configuration.

## Quick start (developers)

```powershell
git clone https://github.com/techgptoffical/AnyDub-G1
cd AnyDub-G1
py -3.11 -m venv .venv
.\.venv\Scripts\pip install -r requirements-windows.txt
.\.venv\Scripts\python fetch_models.py engine kokoro    # pinned, checksummed downloads
.\.venv\Scripts\python -m unittest discover -s tests
```

Live dubbing of a running game (GPU mode; see INSTALL.md for the GPU runtime):

```powershell
.\.venv\Scripts\python live_run.py --pid <GAME_PID> --game my-game --mode gpu --seconds 600
```

Regenerate the synthetic English test fixtures (Windows speech voices) with `make_fixture.ps1`, then
`benchmark.py fixture fixtures\studio <scenario>`.

## Current performance

All numbers were measured on the developer PC (RTX 5060 Ti 16 GB, Core i3-10105F, 16 GB RAM). Full evidence and
method are in [HANDOVER.md](HANDOVER.md) and [TECH_REGISTRY.md](TECH_REGISTRY.md).

| Measure | Result |
|---|---|
| Synthetic test suite, 26 lines | 26/26 dubbed, 0 audio gaps, Hindi starts **0.64 s** median after the English line ends |
| Live GTA V session, 20 min | 68 of 70 spoken lines dubbed, 0 audio gaps, **3.0 s** median delay (grows in long nonstop dialogue) |
| Hindi voice first audio | ~30 ms (Maya, int8), real-time factor 0.25 |
| English recognition, film dialogue under music | 27.4 % → **8.3 %** word error with the Parakeet second pass |
| GPU memory for dubbing | ~8–10 GB, leaving room for a 1080p game |
| Two-hour stability (CPU pipeline) | 2,100/2,100 lines, 0 failures, 0 gaps |

## Known limitations

- In long, nonstop conversations the dub can fall several seconds behind (catch-up tempo helps but doesn't fully fix it).
- Character separation and voice gender are unreliable under game music; some male characters may get female voices.
- The GPU stack loads in ~5–7 minutes and needs careful memory budgeting beside a game.
- Only English → Hindi so far. Only tested on GTA V Enhanced.
- Hindi voice quality hasn't been approved by native listeners yet.

## Responsible use

- Game audio is captured only on your PC for live dubbing; nothing is uploaded. Recordings you make of games may be
  subject to the publisher's copyright. Don't distribute game audio or dialogue transcripts.
- The built-in voices are licensed model voices. Don't use the engine to clone a real person's voice without consent.
- AI dubbing can mistranslate. Don't rely on it for safety-critical information.

## Project documents

- [HANDOVER.md](HANDOVER.md): development log, architecture decisions, every experiment and measurement
- [TECH_REGISTRY.md](TECH_REGISTRY.md): every technology evaluated, with licence, results and verdict
- [SPECIFICATION.md](SPECIFICATION.md): product requirements
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md): licences of the models and libraries used
- `patches/maya2-native-anydub.patch`: low-RAM loader and int8 backbone for Maya 2 Native (Apache-2.0)

## Licence

Copyright 2026 TECH GPT. Licensed under the [Apache License 2.0](LICENSE). Third-party models and libraries keep their own
licences; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
