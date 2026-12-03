# AnyDub G-1 — Technology Evaluation Registry

One row per technology. Status: **ACTIVE** (in the shipping path), **CANDIDATE** (worth more work),
**FALLBACK**, **REJECTED** (do not re-test without new evidence, and record that evidence here).
All numbers were measured on the target PC (RTX 5060 Ti 16 GB, i3-10105F, 16 GB RAM, Windows 11) unless marked.
"Game load" = GTA V Enhanced running at the same time.

## Speech recognition (English)

| Technology | Licence / cost | Accuracy (fixtures) | Latency / cost | Game load | Status | Evidence / reason |
|---|---|---|---|---|---|---|
| sherpa-onnx streaming zipformer 2023-06-26 int8 (CPU) | Apache-2.0, free | WER 2–4 %, UPPERCASE, no punctuation | RTF 0.06, flush ~25 ms | Garbled and merged under music ("SHE STOLE LIKE MYSELF…") | **ACTIVE** (to be replaced) | `evidence/asr-compare-1.json`, `gta5-live-2/3` |
| NVIDIA Nemotron speech streaming 0.6B int8 (sherpa-onnx, CPU) | NVIDIA open model licence, free | 0% WER on clean/effects references. On one film excerpt, 15.38% vs Zipformer's 20.51%. | 28.20 s vs 2.04 s analysis time on the film excerpt | Not tested. CPU analysis only. | **CANDIDATE on GPU** | `evidence/asr-compare-1.json`, `evidence/sintel-asr-ab-20261201` |
| Same, sherpa-onnx CUDA build | free | — | — | — | Testing (Windows CUDA wheels exist only for 1.12.x; Nemotron support unverified) | — |

| Sherpa-onnx CUDA 1.12.21 (only Windows CUDA wheel) + Nemotron streaming | free | Garbled ("Wa me by the brid") | RTF 5.3 on CUDA | — | REJECTED | `HANDOVER.md` §27 |
| **Parakeet TDT 0.6B v3 fp32 ONNX** (onnx-asr + onnxruntime-gpu 1.23, second pass on finished lines) | CC-BY-4.0, free | **Sintel 2.6 % / 9.5 % WER** (zipformer 25.6 / 29.8 %), cased + punctuated | 106 ms per line (GPU) | 3.1 GB VRAM | Untested live | **CANDIDATE** (needs VRAM budget) | `evidence/asr-refine-20261202` |
| Parakeet v3 fp16 (onnxruntime converter, norms/softmax kept fp32) | same | 7.7 % / 13.1 % | 200 ms | 1.5 GB | Untested live | CANDIDATE (low-VRAM profile) | same |
| Parakeet v3 int8 on CUDA | same | equal to fp32 | ~430 ms (int8 ops fall back to CPU) | — | — | REJECTED on CUDA | same |
| Parakeet v2 fp16 (sherpa build) on sherpa CUDA 1.12.21 | same | 100 % (empty output) | — | 2.3 GB | — | REJECTED | same |
| Parakeet v2 on CPU | same | 5.1 % / 10.7 % | 478–674 ms CPU | 0 | CPU-bound on the i3 | REJECTED for live use | same |

## Speech detection / segmentation

| Technology | Status | Evidence / reason |
|---|---|---|
| WebRTC VAD | REJECTED for game audio | Merged 6 lines into 1 on the effects fixture (`evidence/effects-silero-codex`) |
| Silero VAD (pinned) | **ACTIVE** | 7 spans on the effects fixture; still merged ~11 s under GTA V music |
| Adaptive end-of-line (360/220/120 ms by span length) | **ACTIVE**, unverified live | `HANDOVER.md` §12c |
| Early finalize at 200 ms (`--speculation early`) | **ACTIVE** | Suite p50 656 ms, p95 1085 ms, 0 underruns (`evidence/suite-early200-1`) |
| Shadow recognizer speculation | REJECTED on this CPU | 29 underruns, p95 1337 ms (`evidence/suite-shadow-asr-1`) |
| Early finalize at 120 ms | REJECTED | Cut "bridge" → "brid" (`evidence/suite-early-final-1`) |

## Translation (EN → spoken Hindi)

| Technology | Licence | Quality (24-line set) | Latency | VRAM | Game load | Status | Evidence |
|---|---|---|---|---|---|---|---|
| Argos / CTranslate2 en→hi | MIT, free | Unacceptable, formal ("द्वारा प्रतीक्षा") | 58–161 ms CPU | 0 | — | REJECTED | `evidence/mt-hymt-1` |
| HY-MT1.5 1.8B | Tencent community | Translates context lines (8/24) | 176 ms | 1.25 GB | — | REJECTED | `evidence/mt-eval-hymt15` |
| Hy-MT2 1.8B | Apache-2.0 | Unstable, number errors | 175 ms | 1.4 GB | — | REJECTED | `evidence/mt-eval-hymt2-18*` |
| **Gemma 4 E4B Q4_K_M** (llama.cpp b12722, PLE on CPU) | Apache-2.0 | ~22/24 dub-like, sarcasm kept | 205 ms alone; 34 tok/s with capped GTA, 7.4 tok/s uncapped | 3.2 GB (+~2.8 GB RAM) | Works at 34 tok/s with a 60 FPS cap | **ACTIVE** | `evidence/mt-eval-gemma4-e4b-asr`, `gta5-live-3` |
| Gemma 4 E2B | Apache-2.0 | Reversed the door instruction, lost sarcasm | 128 ms | 1.65 GB | — | FALLBACK only | `evidence/mt-eval-codex-e2b*` |
| Hy-MT2 7B Q4 | Apache-2.0 | not evaluated | — | ~4.4 GB | — | Untested (on G:) | — |
| Sarvam-Translate | GPL-3.0 weights | not tested | — | — | — | Low priority (redistribution) | — |

## Hindi voice

| Technology | Licence | Voices | First audio / RTF (alone) | VRAM | Game load | Status | Evidence |
|---|---|---|---|---|---|---|---|
| Kokoro-82M int8 CPU | Apache-2.0 | 4 hi | 2–4 s, not streaming | 0 | — | REJECTED (quality, latency) | `evidence/audition`, `kokoro-scenes-1` |
| Piper hi_IN | MIT | 2 | — | 0 | — | REJECTED (quality) | `evidence/audition` |
| Veena Q4 + SNAC (llama.cpp) | open | 4 | 711 ms / RTF 0.83, max 1.08 | 2.56 GB | — | FALLBACK | `evidence/veena-scenes-1` |
| svara-TTS v1 Q4 | Apache-2.0 | 2 hi | 611 ms / 0.73 | 2.42 GB | — | REJECTED (truncations) | `evidence/svara-scenes-1c` (model parked on C:) |
| **Maya 2 Native** (local, AnyDub low-RAM patch) | Apache-2.0 | 19 Hindi-capable | **~30 ms / RTF 0.29** | 5.7 GB allocated, 6.9 GB reserved | Uncapped GTA: 503 on every line; capped: **3.2 s** for 118 chars | **ACTIVE** | `evidence/maya-scenes-1`, `gta5-live-2/3` |
| Chatterbox Multilingual (local) | MIT | cloning | not run locally | — | — | CANDIDATE (untested locally) | demo rejected anonymous jobs |
| Indic Parler-TTS | Apache-2.0 | emotion by description | not run | — | — | CANDIDATE (untested) | — |

### Maya execution optimizations (2026-12-02)

| Optimization | VRAM effect | Speed effect | Quality check | Status | Evidence |
|---|---|---|---|---|---|
| Lazy per-tensor loader (`MAYA3_LOW_RAM`, no staged GPU state dict) | −1.13 GiB (allocator fragmentation gone) | load 107 → 91 s | Bit-identical audio (all durations equal) | **ACTIVE** | `evidence/maya-int8-lazy-scenes-20261202` |
| int8 weight-only backbone projections (Triton GEMV + tiled prefill GEMM, `int8_linear.py`, `MAYA3_INT8`) | with lazy loader: Maya 7,906 → **4,995 MiB** | RTF 0.289 → 0.247; first audio p50 29 → 30 ms | Whisper large-v3-turbo round trip CER bf16 8.4 % vs int8 8.6 % (equivalent); **human listening pending** | **ACTIVE by default** (`--maya-precision int8`; bf16 selectable) | `evidence/maya-int8-gemm-scenes-20261202`, `evidence/voice-intelligibility-turbo-bf16-vs-int8-20261202.json`, `evidence/panel-int8-20261202` |
| Keep-warm pings (1 frame / 0.5 s) | none | Only moves eviction stalls to Gemma (6.3 s MT) | — | REJECTED as a fix; off by default | `evidence/vram-pressure-20261202b` |
| Raising the queue deadline (2 → 8 s) | none | Prevents rejection, not latency | — | Kept (safety), not a fix | HANDOVER §14 |
| FP8 projections (Codex) | ~half weight bytes | slower in 5/6 shapes | — | REJECTED | `evidence/maya-fp8-projections-20261127.json` |
| Remaining candidates | text embedding to CPU (−0.59 GiB), Mimi encoder unload (−0.14 GiB), depth decoder int8 (−0.53 GiB),  | | | TODO | `HANDOVER.md` §26 |

## Cloud / hosted voice (sustained free use)

| Provider | Free terms found | Sufficient for continuous gameplay? | Status |
|---|---|---|---|
| Google Gemini TTS | keys leaked / project suspended | — | REJECTED (do not retry) |
| Resemble (public HF demo) | anonymous demo, quota-limited | No | REJECTED as a service (model is local-capable) |
| Kalpa Labs | 1,000 generated minutes, valid 3 months, one-time | No (one-time trial) | REJECTED as default; optional experiment |
| Sarvam Bulbul v3 | ₹1,000 one-time credit | No | REJECTED as default |
| Edge read-aloud | unofficial endpoint | Not permitted | REJECTED |
| Cartesia Sonic | 20,000 recurring credits/month on Free. Hindi and emotion control documented. Commercial use starts on Pro. [Pricing](https://www.cartesia.ai/pricing), [Sonic](https://www.cartesia.ai/sonic) | Personal auditions within the quota | CANDIDATE for an authorized blind audition. Hindi acting and network latency unmeasured. |
| Inworld Realtime TTS-2 | Up to 70 minutes of introductory on-demand TTS. Full TTS-2 supports delivery instructions over WebSocket. [Pricing](https://inworld.ai/pricing), [WebSocket](https://docs.inworld.ai/tts/synthesize-speech-websocket), [Models](https://docs.inworld.ai/tts/tts-models) | Free recurring capacity unconfirmed | CANDIDATE for an authorized audition with verified zero-charge limits. |
| Azure Speech F0 | 500,000 Neural TTS characters/month. Swara supports three styles. Microsoft lists expressive Hindi MAI-Voice separately and F0 coverage for those voices is unverified. [Pricing](https://azure.microsoft.com/en-us/pricing/details/speech/), [Voice support](https://learn.microsoft.com/en-us/azure/ai-services/Speech-Service/language-support) | Depends on available F0 voices and actual dialogue volume | RESEARCH candidate. Verify exact expressive voice IDs against F0 before any usage. |
| ElevenLabs | 10,000 free credits per cycle. Hindi model quality and Free API access for a specific model need verification. [Pricing](https://elevenlabs.io/pricing) | Limited audition capacity | RESEARCH candidate. |
| Smallest AI Lightning v3.1 | Hindi catalog, streaming and a pay-as-you-go API. The introductory free offer does not establish a recurring free API allowance. [Model card](https://docs.smallest.ai/model-cards/text-to-speech/lightning-v-3-1), [Pricing](https://smallest.ai/pricing/models) | Recurring free capacity unconfirmed | MONITOR. |

Provider terms checked 2026-12-01. Candidate status reflects published documentation. No provider audio, end-to-end timings, acting scores, or sustained free usage were measured in this pass.

## Audio I/O

| Component | Status | Evidence |
|---|---|---|
| WASAPI process-loopback capture (`capture/Program.cs`) | **ACTIVE** | 106.95 dB isolation; capture is **post session-volume** (`evidence/duck-check-3`) |
| Game dataset recorder (`record_game.py`) | **ACTIVE**, fresh game dataset pending | Preserves gaps and records PCM levels and process identity. Synthetic 440 Hz Windows capture passed. Muted-session control measured 0.479 PCM RMS. `evidence/recorder-verification-20261201/result.json` |
| Persistent WASAPI player (`player.py`) | **ACTIVE** | 11–41 ms push → audio |
| Session ducking + exact capture compensation (`ducker.py`) | **ACTIVE**, unverified live | `evidence/duck-verify-1` (game −9.12 dB, capture −0.0008 dB) |
| PresentMon (FrameView copy) for FPS | Blocked | Needs elevation or "Performance Log Users" membership |
