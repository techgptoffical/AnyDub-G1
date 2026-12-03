# AnyDub G-1 / LiveDub Engine — Development Handover

Developer: TECH GPT · Tagline: *Any Game. Your Language.*
Single source of truth for whoever continues (human, Claude, GPT-6.2 Extra). Every number below comes from a
file under `evidence/`. A number without an evidence path is not a measurement.

Last updated: 2026-11-27. Section 10 records current results. Earlier sections preserve the prior baselines.

---

## 0. Status in one paragraph

The GPU pipeline runs end to end on English replay fixtures, with E4B translation and Maya 2 Native
streaming Hindi. The clean E4B replay produced first Hindi audio **1.03 s** after English speech ended
at p50. The faster E2B profile reached **0.77 s** p50, but its translations lost important meaning in
the audition set. Shared GPU memory and Windows commit headroom are the main engineering blockers.
The Silero dialogue detector repaired a segmentation failure on the effects fixture. The
film-quality listening verdict, gameplay benchmarks and sustained fresh-synthesis test are pending.
Current evidence and replay commands are in §10.

## 1. Workspace layout

`G:\AnyDub G1\GameDubAI2`, git repo (created this session). Commits: `f2bdbb5` = GPT-6.2 Extra's untouched state.

| Path | Purpose |
|---|---|
| `capture/Program.cs` | .NET 10 helper: WASAPI process-loopback capture of one PID, 16 kHz mono int16, 16-byte header (n, flags, QPC) |
| `audio_io.py` | Game-process discovery, live capture reader, paced WAV replay, legacy per-line `play()` |
| `player.py` | **New.** Persistent WASAPI shared-mode output stream; streamed, strictly ordered, non-overlapping dub lines |
| `engine.py` | `LiveDub` pipeline; now streams TTS chunks into `player.Player` |
| `language.py` | `EnglishASR` (sherpa-onnx streaming zipformer 2023, CPU) and `HindiMT` (Argos, CPU) |
| `characters.py` | CAM++ speaker embeddings, per-game SQLite identity memory, voice by pitch band |
| `voices.py` | Kokoro-82M int8 (CPU) and Piper |
| `veena.py` | llama.cpp server manager + Orpheus/SNAC decoder: `Veena`, **new** `Svara` |
| `dub_mt.py` | **New.** Dubbing-register translator over llama.cpp (`DubMT` chat few-shot, `NativeMT` publisher template) |
| `text_norm.py` | **New.** ASR uppercase → sentence case; spelled numbers → digits |
| `mt_eval.py` | **New.** 24-line context + speaker-gender translation comparison with human-register references |
| `scenes.py` | **New.** 8 shared emotional Hindi audition scenes |
| `orpheus_audition.py`, `maya_audition.py` | **New.** TTS auditions on `scenes.py` (first-chunk latency, RTF, VRAM) |
| `panel.py` | **New.** Blinded A/B/... listening panel builder (+ Kokoro baseline generator) |
| `benchmark.py` | Fixture generation and run audit |
| `game_bench.py` | PresentMon + nvidia-smi frame-time measurement for a game PID |
| `desktop.py` | Tkinter preview UI (not premium; deliberately not prioritised) |
| `context_mt.py`, `mt_benchmark.py` | Superseded HY-MT1.5 path, kept for reproducibility |
| `tools/llama-b12722/` | **New.** Pinned official llama.cpp b12722, CUDA 13.5 (git-ignored) |
| `research/maya2-native/` | Maya engine source at `c6b37686`, with AnyDub low-RAM patch (git-ignored; patch saved in `evidence/maya2-anydub-lowram.patch`) |
| `assets/` | Weights (git-ignored). New: `mt-llm/` (Hy-MT2 1.8B/7B, Gemma 4 E4B), `svara/`, `asr-nemotron/`, `hf/` (Maya, Mimi, ECAPA HF cache) |

Environments: `.venv` (Python 3.11, CPU stack). `.venv-gpu` (**new**, Python 3.11, torch 2.8.0+cu128,
triton-windows 3.4, transformers 5.6.2, maya3 editable). Run Maya with
`MAYA3_LOW_RAM=1 HF_HOME=<repo>/assets/hf HF_HUB_OFFLINE=1 .venv-gpu\Scripts\python.exe maya_audition.py <out>`.

## 2. Verification of GPT-6.2 Extra's reported progress

| Claim | Verdict | Evidence |
|---|---|---|
| Process-specific capture, 107 dB separation | **Confirmed** (two synthetic tone renderers; not yet a game) | `evidence/capture-verified/result.json` (106.95 dB, 0 discontinuities, packet lag p99 1.5 ms) |
| Timestamped packets | Confirmed (QPC ticks per packet) | `capture/Program.cs`, `audio_io.live_frames` |
| Streaming English ASR | Works on SAPI-voice fixtures, WER 2.2 %; output is UPPERCASE, unpunctuated | `evidence/clean-device/summary.json` |
| Speaker matching | 2/2 SAPI voices separated on the clean fixture; never tested on game audio | same |
| Translation + ordered playback | Works, but translation quality unacceptable (Argos) and per-line device open cost 0.6–1.0 s | `evidence/clean-device/trace.jsonl` |
| Two local Hindi voices + 4-scene blind panel | Kokoro + Piper panel exists; user picked Kokoro `hf_alpha` for one scene only | `evidence/audition/` |
| **Two-hour stability test** | **Did not complete.** Process gone; trace stops after 709 s (≈12 min of 2 h), 200 lines, 199 completed, 0 failures, **192 of 200 were cache hits**, so it mostly exercised the cache path. Must be repeated with non-cached synthesis | `evidence/soak-2h/trace.jsonl` |
| Veena GPU candidate | Original run failed (cudaMalloc OOM). Root cause found this session (§6). Retried successfully | `evidence/veena/`, `evidence/veena-retry-1/` |
| Cloud voices (Google) | Key rejected / project suspended. Not retried, per instruction | `evidence/cloud/cloud.json` |

## 3. Architecture decisions this session

1. **Persistent output stream** (`player.py`). One WASAPI shared stream for the session at the device rate
   (48 kHz), TTS audio resampled with soxr, lines queued in order, never overlapped. Playback can begin on the
   first synthesized chunk (120 ms prebuffer). Measured push→first voiced DAC **11–41 ms** (was 600–1000 ms).
2. **Pinned upstream llama.cpp** (`tools/llama-b12722`, CUDA 13.5) instead of LM Studio's CUDA 12 backend.
   LM Studio's build failed a cuBLAS launch on Gemma 4. `LIVEDUB_LLAMA_SERVER` still overrides;
   `LIVEDUB_LLAMA_ARGS` passes extra server args; `LIVEDUB_SERVER_TIMEOUT` (default 400 s) covers slow HDD loads.
3. **Translator = local LLM in a dubbing register**, not a dedicated MT model. Dedicated MT models (HY-MT1.5,
   Hy-MT2-1.8B in native template mode) translate the context lines along with the current line, or produce
   formal Hindi. `dub_mt.DubMT` = system prompt (spoken Hindustani, तुम/तू/आप rules, gender agreement, keep
   emotion and length) + 5 few-shot pairs + context lines + `Speaker: Name (gender)`. Output is validated
   (Devanagari, no stray English, not a repeated context line).
4. **Speaker gender goes to the translator.** Hindi first-person verbs are gendered; without it models chose
   feminine forms for male characters. The engine must pass the gender of the assigned voice.
5. **Numbers become digits before MT** (`text_norm.py`). Spelled "seventy" became 27 (सत्ताईस) in Hy-MT2;
   with digits the number survives and the TTS normaliser speaks it.

## 4. Technologies evaluated (all measured on this PC: RTX 5060 Ti 16 GB, i3-10105F, 16 GB RAM)

### 4.1 Translation (24 lines, ASR-style input, `mt_eval.py`)

| Model (licence) | p50 latency | VRAM | Verdict | Evidence |
|---|---:|---:|---|---|
| Argos en→hi (CPU) | 58–161 ms | 0 | Unacceptable: "मेरे लिए पुल द्वारा प्रतीक्षा करें" | `evidence/mt-hymt-1` |
| HY-MT1.5-1.8B Q4 | 176 ms | 1.25 GB | Fails: translates context lines (8/24), wrong words (keys→keyboard) | `evidence/mt-eval-hymt15`, `evidence/mt-hymt-1` |
| Hy-MT2-1.8B Q4 (Apache-2.0), native template | 177 ms | 1.4 GB | Fails: style preferences leak into output | `evidence/mt-eval-hymt2-18` |
| Hy-MT2-1.8B Q4, chat few-shot | 173–185 ms | 1.4 GB | Not good enough: unstable run-to-run, grammar errors (रोकना नहीं करते), "आदमा" | `evidence/mt-eval-hymt2-18-asr*` |
| **Gemma 4 E4B-it Q4_K_M (Apache-2.0)**, chat few-shot, PLE on CPU | **205 ms** (max 518) | **3.2 GB** (+~2.8 GB RAM) | **Best so far.** ~22/24 lines read like a dub script; sarcasm kept ("वाह, क्या किस्मत है"); one meaning drift (Ravi line) | `evidence/mt-eval-gemma4-e4b-asr` |
| Hy-MT2-7B Q4 | — | ~4.4 GB | Downloaded (`assets/mt-llm`), **not yet evaluated** | — |
| Sarvam-Translate (GPL-3.0 weights) | — | — | Not tested; GPL weights complicate redistribution | — |

Run Gemma: `LIVEDUB_LLAMA_ARGS="-ot per_layer_token_embd=CPU" python mt_eval.py OUT --asr-style --model gemma4-e4b-chat=assets/mt-llm/gemma-4-E4B-it-Q4_K_M.gguf`.
Cold load is ~82 s from the G: drive, so preload at app start.

### 4.2 Voice (8 shared scenes, `scenes.py`; latency = request → first audio chunk, warm, takes 2–3)

| Engine (licence) | First chunk p50 / max | RTF p50 / max | VRAM | Notes | Evidence |
|---|---:|---:|---:|---|---|
| Kokoro-82M int8 CPU (Apache-2.0) | ≈2.0–4.0 s (no streaming) | 0.6–1.0 | 0 | User preferred hf_alpha in 1 scene; not film quality | `evidence/audition`, `evidence/kokoro-scenes-1` |
| Veena Q4_K_M + SNAC (CPU decode) | 711 / 980 ms | 0.83 / **1.08** | 2.56 GB | 4 voices; RTF > 1 means it can fall behind | `evidence/veena-scenes-1` |
| svara-TTS v1 Q4_K_M (Apache-2.0) | 611 / 631 ms | 0.73 / 0.84 | 2.42 GB | **Unreliable**: truncated lines (1.0 s for a 3 s line), stray control tokens; only 2 Hindi voices | `evidence/svara-scenes-1c` |
| **Maya 2 Native** (Apache-2.0, 2.5 B, streaming, 19 Hindi-capable voices, zero-shot cloning) | **≈30 / 40 ms** | **0.29 / 0.36** | **8.05 GB** (1 seat, capacity 1024) | Measured 2026-11-26 after the user enlarged the pagefile. All 8 lines stopped cleanly with plausible durations. Load 202 s. **Fastest by far; VRAM is now the problem** (with Gemma ≈11.3 GB before the game). Human rating pending (`evidence/panel-2`) | `evidence/maya-scenes-1` |
| Chatterbox Multilingual (MIT) | — | — | — | Public demo rejected anonymous job; can run locally, not yet tried | `evidence/chatterbox-warning` |
| Indic Parler-TTS (Apache-2.0) | — | — | — | Emotion-description control; not yet tried | — |

### 4.3 Cloud / hosted voice providers (sustained free use)

| Provider | Finding |
|---|---|
| Google Gemini TTS | Keys leaked / project suspended. Not retried |
| Resemble AI (Chatterbox) | Public HF Space demo only, quota-limited; no free production API found. The model itself is MIT, so run it locally |
| Kalpa Labs | Hosted beta TTS (via Bolna); no public free API, licence or weights found |
| Sarvam Bulbul v3 | One-time ₹1,000 credit, then ₹30 / 10k chars. **Not sustainable free** |
| Edge read-aloud | Unofficial consumer endpoint; not a permitted API. Rejected |

Conclusion so far: no legitimate free cloud API sustains real-time gameplay dubbing. Premium voices must run
locally on the GPU.

### 4.4 ASR

`evidence/asr-compare-1.json` (fixture lines, 160 ms chunks, CPU int8):

| Model | WER clean / effects / rapid | Final flush | RTF on i3-10105F | Output |
|---|---|---:|---:|---|
| zipformer 2023 (current) | 4.3 / 2.2 / 4.3 % | ~25 ms | 0.06 | UPPERCASE, no punctuation, "OPENED THE DOOR" |
| Nemotron speech streaming 0.6B int8 | **0 / 0 / 0 %** | ~340 ms | **0.75–0.86** | Cased, sentence punctuation |

Nemotron is far more accurate, but too CPU-heavy for a 4-core i3 while gaming (measured while Maya was loading,
so the RTF may be pessimistic). Next: try the sherpa-onnx CUDA provider, or zipformer for endpointing with a
Nemotron re-decode. Fixtures are SAPI voices, so real game audio is still untested.

## 5. End-to-end latency (clean fixture, device sink, Kokoro CPU, Argos)

Stage breakdown, `evidence/clean-device/trace.jsonl`: endpoint→final ASR 0.42–0.58 s · MT 0.2–3.2 s (CPU
contention) · Kokoro whole-line synthesis 1.7–5.6 s · per-line device open 0.6–1.0 s.

| Run | English end → Hindi first audio p50 / p95 | Evidence |
|---|---:|---|
| GPT-6.2 Extra baseline | 4.48 s / 8.72 s | `evidence/clean-device` |
| + persistent streaming player | 4.34 s / 6.01 s | `evidence/clean-device-persistent` |

Projected (not measured) with GPU components: endpoint ~0.4 s + Gemma ~0.2 s + streaming TTS first chunk
(Veena ~0.7 s; Maya claims ~0.1 s on server GPUs) + playback ~0.03 s ≈ 0.7–1.3 s after the English line ends.

## 6. Critical platform finding — Windows commit limit

On this PC every CUDA allocation is also charged to Windows commit (RAM + pagefile) about 1:1. Measured in
`.venv-gpu`: commit free 5.87 GB → 4.50 GB after CUDA init → 2.99 GB after a 1.5 GB GPU allocation. The commit
limit is 41.9 GB (16 GB RAM + 8 GB C: + 18 GB D: pagefile). With normal desktop apps, ~37 GB was committed.
This explains the cudaMalloc "out of memory" failures (Veena first run, Gemma) even with 13 GB of free VRAM,
and blocks Maya (needs ~8–9 GB commit). A running game will commit much more.
**Fix needs the user:** a larger pagefile (system setting) and/or closing heavy background apps.
Maya-side mitigations are already in the patch (GPU-direct streaming loader, bf16 GPU construction).

## 7. Successful and failed experiments (this session)

Successful: persistent player (11–41 ms), Gemma 4 dubbing MT, digit normalisation, gender-aware prompt,
Veena retry, root-causing the OOMs, pinned llama.cpp.
Failed: HY-MT1.5 and Hy-MT2-1.8B quality; svara-TTS reliability; Maya load (commit limit); LM Studio CUDA 12
backend with Gemma 4.

## 8. Earlier open issues (historical)

1. Measure Maya 2 Native once commit headroom exists; add it to the blind panel; get user ratings.
2. Voice quality has no human-confirmed winner. User must rate `evidence/panel-1/listen.html`.
3. Engine still uses CPU Kokoro + Argos. Wire `DubMT` (Gemma) + a GPU streaming TTS into `engine.py`, passing
   speaker gender and the last 2 lines as context; apply `text_norm.asr_to_sentence` to ASR finals.
4. Measure the VRAM and commit budget alongside GTA V Enhanced, the only fully installed game (111 GB).
   Spider-Man Remastered (142 MB), RDR2 (496 MB) and Cyberpunk (0 B) are incomplete installs.
5. Repeat the 2-hour soak with cache disabled.
6. ASR: benchmark Nemotron streaming (punctuation, case, accuracy under music and effects).
7. English dialogue reduction: process capture cannot remove English without muting the game session
   and re-playing a separated instrumental (adds latency to all game audio). Not started.
8. Scheduling: backlog policy for rapid dialogue (time-stretch ≤1.15× or drop stale lines). Not started.

## 9. Earlier priorities (historical)

0. Done 2026-11-26: user enlarged the pagefile (commit limit now 33.9 GB, growable to ~54 GB); Maya measured;
   `evidence/panel-2/listen.html` = blind Maya / Veena / Kokoro panel, 8 scenes. Awaiting ratings.
1. **VRAM budget**: Maya 8.05 GB + Gemma 3.2 GB will not fit beside a 1080p game on 16 GB. Options to test:
   Maya capacity 512, fp8/int8 backbone, CPU/GPU split for MT, a smaller MT (Gemma 4 E2B).
2. Integrate Gemma DubMT + chosen GPU TTS into the engine; re-measure the clean, effects and rapid fixtures.
3. GTA V Enhanced live test with subtitles off; `game_bench.py` for FPS / 1 % lows with and without dubbing.
4. Evaluate Hy-MT2-7B, Chatterbox (local) and Indic Parler-TTS only if Maya fails the listening test.

## 10. Codex continuation, 2026-11-27

Saved the inherited GPU pipeline as checkpoint `a45ecf4`. The checkpoint replay completed all 7 detected
utterances on the clean synthetic English fixture, with zero pipeline failures and zero reported underruns.
The two labeled speakers were assigned Ritvik and Ishwari and the trace shows four early translations reused.
After English speech ended, first Hindi audio arrived at p50 **1.03 s** and p95 **1.72 s**. From English
onset, p50 was **2.65 s**. In this run the annotation matcher covered 5 of the 6 reference lines because a
reference line was split into two recognized utterances. Evidence: `evidence/clean-gpu-codex-e4b`.
The GPU sampler reached 14,408 MiB global during setup, 13,421 MiB above the first reading. The trace and
audio establish fixture performance. The game and the film-quality listening gate are still open.

The revised engine keeps uncertain speaker matches out of the persistent database until the source line
ends. Maya now streams its end-of-speech status along with audio, so a cut-off line becomes a traceable
failure even if some audio played. Use `--no-cache` for sustained runs. The replay helper writes timestamped
VRAM readings next to the session evidence and accepts an alternate Gemma model and Maya capacity.

G: had 1.95 GiB free. The incomplete E2B model was copied to D:, resumed from the pinned upstream
revision and verified with publisher SHA-256
`740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8`.
The verified copy is `D:\AnyDub-G1-models\gemma-4-E2B-it-Q4_K_M.gguf`.
The original partial file and all user game files were left intact.

The 24-line ASR-style E2B translation run used 1,650 MiB above the initial GPU reading and took 128 ms
at p50. Its output kept both exit numbers in the number contrast test. It reversed when a door must stay
closed in the Ravi line, dropped part of a repeated warning and flattened the sarcasm in the trap
scene. These are quality regressions against the E4B reference run. The smaller model remains experimental.
See `evidence/mt-eval-codex-e2b` and `evidence/mt-eval-gemma4-e4b-asr` for all rows.

The revised E2B / Maya 512-token clean replay synthesized all 7 lines without cache reads or writes.
Maya returned its normal end marker on all 7 lines, and the player reported zero underruns.
The post-end p50 and p95 were **0.77 s** and **0.86 s**. Global GPU usage was 10,175 MiB median after
startup, about 9,162 MiB above the first sample. Peak above the first sample was 12,071 MiB.
Changing the translator, loading method and voice context together improved fixture latency.
This run cannot isolate the individual contributors. Evidence: `evidence/clean-gpu-codex-e2b-512`.

Run the fixture suite from the project folder with a fresh output path:

```powershell
$env:LIVEDUB_LLAMA_ARGS = '--load-mode none --gpu-layers 10'
.\replay_gpu.ps1 -Fixture suite -Output evidence\gpu-suite-new -Capacity 512 -InlineRows 64
```

The suite warms models once, then replays clean, effects, rapid changes and overlapping speech. Its
summary reports per-scenario recognition word error and playback timing. The low-context profile
reports a capacity or generation guard stop as a failure. Use `-Sink clock` for explicitly simulated
playback and `-Repeat` for sustained replay with fresh synthesis. A soak with the default clean fixture
requires at least 297 repeats to exceed two hours of paced fixture audio.

The E4B suite with ten GPU layers, Maya 512 and 64 inline rows drained all 22 detected spans with normal
Maya stop markers and zero reported underruns. The fixture contained 24 labeled lines. Its effects
section merged six source lines into one span. Speaker attribution also merged in the harder cases.
The median post-end delay grew to **13.10 s** (p95 18.69 s) and the queue reached five. GPU usage
rose about **8.14 GiB** above its first reading during steady operation and **11.28 GiB** at peak.
This configuration misses both gameplay requirements. See `evidence/suite-gpu-codex-e4b-compact`.

On the original E2B test set, a stronger prompt corrected the door instruction's order. The repeated
warning and trap sarcasm still failed the comparison. E4B remains the translation baseline.
See `evidence/mt-eval-codex-e2b-meaning` for the experimental prompt's full outputs.

A synthetic Blackwell FP8 projection trial used the Maya backbone's matrix shapes but generated no
speech. FP8 weight storage was roughly half. This implementation was slower in five of six tested
shapes and has no evidence of preserved acting quality. It remains an isolated experiment.
See `evidence/maya-fp8-projections-20261127.json`.

The pinned Silero detector is available as `--vad silero`.
It separated the previously merged effects fixture into seven spans in the detector-only comparison.
That is consistent with a six-line fixture in which the line with a long pause can split in two.
Temporal coverage and speaker identification still require separate evaluation. See
`evidence/vad-endpoint-comparison-20261127.json`. The replay helper accepts `-Vad silero`.
[Silero source](https://github.com/snakers4/silero-vad)
Through the engine with the local baseline and virtual playback clock, WebRTC completed one merged
span while Silero completed seven. Silero's recognized text had 4.35% WER and five of six references
matched a single detected span. These runs evaluate the endpoint change independently of the GPU voice.
See `evidence/effects-silero-codex` (WebRTC in the trace) and
`evidence/effects-codex-silero-device-clock` (Silero in the trace).

The Maya, Mimi and ECAPA snapshots were copied to `D:\AnyDub-G1-models\maya-hf` and checked
against the existing files with SHA-256. Offline snapshot resolution succeeded for all three.
Set `LIVEDUB_MAYA_HF_HOME` to that directory to use the SSD copy. The G: cache is still present.
See `evidence/maya-ssd-cache-verification.json` for the copied file totals.

The parallel full-GPU E4B and Silero replay ended during Maya startup. The model server log stopped
after the listening socket opened and the pipeline captured no utterances. Evidence:
`evidence/suite-gpu-codex-e4b-silero`. Error reporting now includes the child process exit code.
`-SerialGpuLoad` warms Maya and releases idle reserved CUDA memory before llama.cpp begins loading.

Character embeddings remain shared within a game. Manual voice assignments now persist independently
for each voice engine, so switching models preserves the same character and its earlier preset.
An automated regression test covers the round trip.

Kalpa offers a first-organization allowance of 1,000 generated minutes, valid for three months.
Its anonymous browser demo generated original Hindi text in both the
Arjun and Kiara stock voices. The timing in `evidence/kalpa-public-20261127.json` measures observation in
the UI. API first-audio latency, human-rated delivery and sustained free provision remain open.
[Kalpa quickstart](https://docs.kalpalabs.ai/quickstart) · [Streaming API](https://docs.kalpalabs.ai/)

The Hindi-specific Chatterbox demo rejected one anonymous audition and supplied no audio.
See `evidence/chatterbox-hindi-codex`. [Chatterbox demo](https://huggingface.co/spaces/ResembleAI/Chatterbox-Multilingual-TTS-hi)

### Candidate test thresholds

Use the same labeled dialogue with repeatable playback conditions for comparisons. The clean baseline
of 1.03 s p50 and 1.72 s p95 makes 1.2 s p50 and 2.0 s p95 after speech end a provisional target
for ordinary dialogue, while reporting onset latency separately. Audit at least 95% dialogue coverage
against source annotations and count every truncated, duplicated, missed or wrong-voice line separately.
Measure cold-start peak and warmed GPU usage against the 6–7 GiB budget, then compare the game's
1080p frame times and 1% lows in matched runs. A provisional performance target is within 5% of the
baseline 1% lows. The release evaluation also needs two hours of fresh synthesis, demonstrated
English-dialogue reduction without major damage to effects or music, and blind Hindi listening
scores for naturalness, pronunciation, emotional fit and character consistency.

## 11. Claude continuation after Codex, 2026-11-27 (evening)

**Codex's last run had succeeded but was not reported** before its usage ran out:
`evidence/suite-codex-e4b-maya-warm-first` (E4B, Maya capacity 512, inline rows 64, Silero, `-SerialGpuLoad`)
completed 28/28 spans, 0 failures, 0 underruns, post-end p50 **0.82 s**, p95 1.07 s, peak GPU 11,744 MiB global
(10,429 above the first sample). Speculation reused only 3 of 33 attempts.

**Why speculation was wasted:** the streaming zipformer withholds its last word(s) until the lookahead flush,
so a partial at 120 ms of silence ("WAIT FOR ME BY THE") never equals the final ("... BRIDGE").

**Overlap fixture caveat:** the regenerated overlap fixture differs from the one in Codex's run (true
simultaneous speech). In all runs below, the two overlapped Zira lines are swallowed and one merged span is
attributed to speaker 2. This explains WER 8.2 % and the single "wrong" speaker. It is a fixture difficulty,
not a regression. Compare the runs below with each other, not with Codex's overlap numbers.

All on the same suite fixture, E4B + Maya 512 + inline rows 64 + Silero + serial load:

| `--speculation` | post-end p50 / p95 | clean / effects / rapid / overlap p50 (ms) | underruns | reused | WER | evidence |
|---|---|---|---:|---:|---:|---|
| off | 984 / 1233 ms | 983 / 914 / 913 / 995 | 0 | 0/0 | 8.2 % | `suite-nospec-1` |
| shadow (2nd recognizer re-decodes the line) | 825 / 1337 ms | 1003 / 805 / 663 / 825 | **29** | 23/26 | 8.2 % | `suite-shadow-asr-1` |
| early, 120 ms | 648 / 1219 ms | 868 / 618 / 575 / 648 | 0 | 26/26 | 9.8 % ("BRID" ×3) | `suite-early-final-1` |
| **early, 200 ms (new default)** | **656 / 1085 ms** | 982 / 582 / 614 / 687 | **0** | **26/26** | 8.7 % ("BRID" ×1) | `suite-early200-1` |

- **early**: the main recognizer is finalized 200 ms into the silence (the 360 ms endpoint still decides line
  boundaries); identity and Gemma translation start immediately. If speech resumes, `reopen_asr()` rebuilds the
  recognizer from the buffered line audio (bounded at 20 s), so no audio is dropped. It is the default for `--mode gpu`.
- **shadow**: CPU-starved on the i3-10105F (shadow decode p50 214 ms, max 451 ms; ingest lag up to 766 ms).
  The CPU, not the GPU, is the limiting resource on this PC; extra parallel CPU work makes latency worse.
- The remaining "BRID" truncation happens once, on the noisy effects scene. Offline re-decoding of the same span
  (200 ms tail, 0.4–0.8 s padding) always yields "BRIDGE", so the cause is still unknown. Gemma still produced the
  correct Hindi (पुल के पास मेरा इंतज़ार करना।).
- Translation flaw seen: the ASR error "OPENED THE DOOR…" once became "दरवाज़ा खोल दूँगा" (speaker opens), wrong in
  meaning. Better ASR (Nemotron, needs the GPU because the CPU is saturated) is the real fix.
- Maya server log: CUDA allocated 5,673 MiB, reserved 6,892 MiB, peak reserved 10,364 MiB during load.

**Blockers unchanged:** (1) dubbing still needs ~10.4 GiB above idle, far over the 6–7 GiB budget beside a
1080p game; (2) G: is full (1.9 GB free; Codex put new model copies on `D:\AnyDub-G1-models`);
(3) no human listening verdict (`evidence/panel-2`); (4) no real-game run yet.

Rejected model moved off G: during the disk-full incident: `C:\Users\MSI\AnyDub-parked-models\svara\model.gguf`
(verified intact, svara is not used by the engine).

**Next:** measure GTA V Enhanced's own VRAM/commit at the user's settings (user launches it through Steam),
then choose: lower the game's texture setting, Gemma partial offload that the CPU can sustain, or Veena (2.6 GB)
as the voice. Then run the live game test with `game_bench.py`.

## 12. First real-game run: GTA V Enhanced, 2026-11-27 22:20–22:47

Setup: user launched GTA V Enhanced normally through Steam (PID 24956), subtitles off, user's own graphics
settings. `live_run.py` (new) runs `engine.py --pid` for a fixed window after the engine is ready, samples GPU/CPU
every 2 s, and shuts every service down cleanly. Config: `--mode gpu --maya-capacity 512 --maya-inline-rows 64
--vad silero --serial-gpu-load --no-cache --speculation early`.

- **Game alone** (`evidence/gta5-baseline-1`): ~5.6–5.9 GB VRAM (global 6.9–7.1 GB), game CPU 218–380 %
  (8-thread i3), working set 2.1–2.5 GB. **FPS was not measured:** PresentMon (FrameView copy) exits 1 without
  administrator rights or "Performance Log Users" membership; this session is not elevated.
- Attempt 1 (`evidence/gta5-live-1`): Maya server crashed during load with exit 0xc0000005, commit free 4.6 GB at the
  time. A direct reload with faulthandler (no crash) succeeded beside the game in 203 s, global VRAM peak 15.5 GB.
- **Attempt 2 (`evidence/gta5-live-2`)**: startup 435 s (7.3 min). Capture worked: 11 speech spans detected, 6 empty
  (non-speech sounds), 5 recognized and translated, e.g. "MADE IT IN THE END" → "आखिरकार पहुँच गए।".
  **No Hindi audio was produced:** Maya rejected all 5 lines with HTTP 503 "no audio within the queue deadline of 2000 ms".
  - GPU memory 14.9–15.5 GB of 16.3 GB for the whole window (saturated). GPU utilisation median 51 %, max 95 %.
  - System CPU median 89 %, max 98.6 %; game CPU median 464 % (of 800 %).
  - Gemma generation fell to **7.4 tok/s** (23–45 tok/s without the game).
  - Maya warm-up first chunk was 217 ms (30 ms without the game).
  - ASR on real game audio was poor: "SHE STOLE LIKE MYSELF VERY MUCH DOC THAT WAS YOU", "YOU MIGHT HAVE", "IS IT".
  - Speaker ids 1–4 were created for what may be fewer characters (not verifiable without a reference).

**Verdict:** on this PC (i3-10105F, 16 GB RAM, RTX 5060 Ti 16 GB), GTA V at the user's settings + Gemma 4 E4B + Maya 2
cannot run together. CPU and VRAM are both saturated. This is a measured result, not a tuning detail.

Options to evaluate next (in order of cost):
1. User caps GTA V's frame rate (in-game limiter, e.g. 60 or 30 FPS) and lowers texture quality. This frees both CPU
   and VRAM. Re-run `live_run.py` and compare.
2. Raise Maya's `--queue-deadline-ms` so lines are measured instead of rejected (gives the real latency under load).
3. A smaller resident footprint: Gemma 4 E2B (quality regressions noted in §10) or Veena (2.6 GB; RTF near 1 even unloaded).
4. Hardware: the i3-10105F is the first bottleneck. The same LGA1200 socket takes 6–8-core CPUs; 32 GB RAM would
   ease commit pressure. Report this to the user as information, never as a requirement.
5. Better game-audio ASR (Nemotron on GPU), plus a speech/music classifier to drop the empty spans.

### 12b. Rerun with the user's frame cap and lower textures (GTA V PID 12412), 23:08–23:17

- A stale earlier GTA V instance (PID 24956) had held 13.0 GB of commit (0.8 GB free). It exited on its own before
  it had to be ended; afterwards commit free was 13.5 GB.
- Game alone at the new settings (`evidence/gta5-baseline-capped-samples.json`): game CPU median 261 %, system 58 %.
- `LIVEDUB_MAYA_QUEUE_DEADLINE_MS` (new; passed to `maya_host.py --queue-deadline-ms`) was set to 10000, so slow
  lines are measured instead of rejected.
- **`evidence/gta5-live-3`: first Hindi dub audio played during real gameplay.** Startup 294 s.
  1 line completed with 0 underruns; 7 detections were non-speech (empty ASR).
  - Post-end **5.98 s**: Maya first chunk took **3,220 ms** for a 118-character line under game load (121 ms for the
    7-character warm-up; 30 ms without the game). Gemma generation ran at 34 tok/s.
  - VRAM 12.1 GB median of 16.3 (fits). System CPU median 56 %, max 93 %. Game CPU median 176 % with the cap.
  - ASR merged ~11 s of dialogue into one garbled span: "EIGHTEEN THREE WHAT'S GOING ON YE UP ANY THANK GOIN TO HANG …".
    Speaker identity was "uncertain".
  - **Bug found and fixed:** `text_norm` summed "EIGHTEEN THREE" into 21. It is now grammar-aware ("twenty three" → 23,
    "eighteen three" → 18 3); `tests/test_text_norm.py` covers it.

Next problems, in order: (1) Maya first-audio under game load (3.2 s); try `--maya-depth-dtype`, a shorter
first sentence (split long lines at punctuation so the first clause starts sooner), and GPU priority.
(2) Game-audio ASR: endpointing merges lines under music, and the zipformer is weak; Nemotron on GPU, plus a stricter
end-of-line rule. (3) FPS: PresentMon needs elevation; ask the user to run one elevated measurement.

### 12c. Clause-split voicing and adaptive end-of-line (2026-11-27, after the GTA reruns)

- `text_norm.tts_clauses()`: Hindi lines longer than 45 characters are voiced clause by clause. Splits come at
  sentence ends (।?!…), and a long first sentence also splits at its first comma (≥14 chars). Short pieces
  are merged, so no text is lost. Each clause must still reach Maya's end-of-speech marker. Goal: under game load,
  Maya's first-audio time grew with line length (3.2 s for 118 chars), so the first short clause should start sooner.
- `LiveDub.endpoint_s()`: a span ends after 360 ms of silence normally, 220 ms once it is ≥ 5 s long and 120 ms once it
  is ≥ 10 s. This targets the 11 s merged GTA V span.
- Regression on the fixture suite (`evidence/suite-clauses-1`): 26/26, 0 underruns, post-end p50 663 ms, p95 1026 ms
  (was 656 / 1085). WER and speakers are unchanged. **Clause splitting did not trigger** (all fixture lines are short);
  its benefit is unmeasured until the next live game run.
- Tests: `tests/test_text_norm.py` (numbers + clauses), 12 tests passing.

## 13. Codex continuation, 2026-12-01

### Recorded gameplay and current limits

- The recorder preserves positive clock gaps after WASAPI discontinuities as bounded silence. Its
  sidecar records actual executable name and start time, captured and inserted sample counts, gaps,
  peak and RMS levels, and whether capture finished or failed. A near-silent recording produces a
  warning. Existing WAVs and sidecars are protected from overwrites.
- A separate PowerShell renderer played a 440 Hz fixture after process loopback was ready. The recorder
  wrote 54,400 frames at 16 kHz, recovered a 440.0 Hz peak at 396.23 PCM RMS, and matched the WAV and
  sidecar sample counts. A Python renderer muted in the Windows mixer yielded 0.479 PCM RMS. Full
  synthetic recordings and the independent isolation retest are in
  `D:\AnyDub-G1-data\capture-diagnostics-20261201`.
  [Recorder results](evidence/recorder-verification-20261201/result.json)
- The discontinuity and capture-failure regressions pass in
  `.\.venv\Scripts\python.exe -m unittest discover -s tests` (14 tests total). The successful Windows
  tone run had zero discontinuities. The discontinuity injection was a unit test.
- The latest suite is still 663 ms p50 and 1,026 ms p95 after English dialogue ends. The latest GTA V
  proof still has one Hindi line at 5.98 s, a 3.22 s wait for first voice audio, and unresolved ASR and
  speaker problems. No new live-game latency, FPS, or full two-hour soak was measured here.
- No GTA process or annotated gameplay replay clip was available. Windows had 4.46 GiB of commit
  headroom before the planned load test. Prior Maya runs needed about 8–9 GB of commit and recorded
  a 10,364 MiB peak GPU reservation during load. The Maya-plus-load experiment remains pending.
  The existing untracked `load_sim.py` and `voice_load_bench.py` drafts are retained. Confirm that the
  simulator has allocated its buffers and remains alive before attributing any results to loaded GPU timing.

### Development tools and provider checks

- Installed and verified CodeGraph 1.6.7, Context Mode 2.2.4, RTK 1.3.0, Context7 4.9.2, and CCUsage
  20.1.2 on Windows. Verified all three new stdio MCP tool lists. CodeGraph resolved recorder and
  capture symbols. Context7 found public sounddevice documentation. Context Mode summarized the GTA
  trace as 183 rows and 20 stages from 28,536 bytes with a 39-byte JSON result. The original trace
  remains available. CodeGraph telemetry is disabled.
- `config.toml.anydub-20261201-160009.bak` in the Codex user directory is the original verified backup.
  Comparison after setup confirmed both old MCP entries and all non-MCP settings were preserved.
  Hooks and global filters were left disabled. The new MCP entries are available to newly started
  Codex sessions.
- One verbose Git status response shrank from 417 bytes to 93 with RTK. In a nearby check plain
  `git status --short` produced 84 bytes. RTK preserved the diagnostic and exit code 128 for a bad ref.
  `ccusage codex daily --timezone Asia/Kolkata --offline --json` read local usage. Estimated API cost
  and command output size do not measure actual Codex subscription allowance. There is no measured
  before/after credit saving from this setup.
- The latest cloud documentation review identified Cartesia for a limited free audition and Azure F0
  for an exact-voice eligibility check. Inworld's offer is introductory. The registry has the links,
  limits, and candidates. No new account, credential, billing relationship or provider API call was used.
  [Technology registry](TECH_REGISTRY.md)
- The full original directive is in [SPECIFICATION.md](SPECIFICATION.md) and operating instructions
  are in [AGENTS.md](AGENTS.md).

### Next benchmark

Record and annotate a real mission scene with consecutive voices, an overlap, and dialogue under music.
Run the recorder while GTA V is rendering audio. Check the sidecar for audible levels and capture gaps
before annotating the transcript, speaker IDs, and source end times.

```powershell
.\.venv\Scripts\python.exe record_game.py --name GTA5_Enhanced.exe --seconds 180 --label mission-dialogue-1 --split validation
```

Replay that same clip to compare current ASR and candidate segmentation rules. Once memory headroom
permits a Maya run, measure long-line first-audio with and without clause splitting under confirmed
load, then validate against real gameplay. Keep the native Hindi listening panel, character consistency,
frame-time measurement, and full soak as separate acceptance checks.

## 14. Reusable gameplay scoring and speaker assignment, 2026-12-01

- The available GTA V smoke clip is 3.78 s long with a peak of 1 PCM count, 0.479 PCM RMS, zero
  Silero-positive frames and no English transcript. The annotation command rejected it. No GTA V
  process was running. The installed titles with substantial English dialogue are resource-intensive,
  and the host had only 6.11–6.34 GiB of Windows commit headroom. Kept the heavy Maya and gameplay
  experiments pending. No fresh in-game latency result.
- The new `analysis` mode uses the live VAD, online ASR, endpointing and speaker assignment, without
  translation, voice or playback. It defaults to isolated cast state. Fast replay is for accuracy and
  offline throughput. Use paced replay for timing. Reported analysis spans are distinct from played
  dubs. The benchmark validates an annotated recording against its WAV fingerprint and counts
  detections outside labeled dialogue. Speaker metrics separate ambiguous IDs, split identities,
  fused identities and cases where multiple references share a recognized span.
  The standalone effects fixture passed initialization, fingerprint validation and scoring with
  six reference lines, seven recognized spans, and isolated state. All 18 unit tests passed.
- On the existing synthetic suite, greedy/full, four-path beam/full and greedy/voiced had identical
  word error rates, 8.15% overall and 2.17% on the effects scenario. The speaker ambiguity guard still
  assigned all 18 independently matched lines after the change, with zero incorrect merges or
  splits across those assignments. Two references shared one ASR span, and four did not have an
  independent timing match. This fixture does not resolve real music and voice overlap. Greedy
  decoding and full-span speaker evidence remain the defaults.
  [Accuracy evidence](evidence/asr-speaker-20261201)
- Near-tied character matches now return uncertain without changing the stored cast. A pitch
  microbenchmark over six studio clips and an eight-second effects slice agreed with the previous
  classifications on all seven inputs. The first trial measured 160.38 ms to 108.42 ms median per
  seven-input batch. This measures the pitch calculation only. Without speculation, the engine no
  longer retains a second whole-span ASR buffer; without cache or export it streams TTS without
  retaining and concatenating all generated chunks. The local, no-cache clock playback smoke
  completed one line with zero underruns.
- Whole-line and clause-split GPU replay can now be compared with `-WholeLineVoice` and the default
  split setting. Each clause records first-chunk and total time. Empty output from a clause fails
  the line. Keep the same voice and reference, and judge pauses and acting as well as timing.
  The old GTA V trace separates the 5.98 s wait into about 380 ms to ASR final, 637 ms to speaker
  assignment, 1,660 ms to translation, 3,284 ms to first engine TTS chunk and 17 ms to playback.
  Compare the same stages once a new loaded run is possible.
- Cartesia's public Hinglish preview entered playback state for an original warning with the Dev and
  Siya voices without sign-in. The browser control check did not score acting or time a streaming
  API. Azure publishes a 20-request-per-minute limit for F0 standard synthesis. Hindi Dhruv and
  Kavya MAI voices are documented with expressive styles, but their F0 coverage is unverified.
  No Cartesia or Azure Speech API configuration was available in this session.
  [Cartesia public preview](https://www.cartesia.ai/voices/hinglish-voice)
  [Azure quotas](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/speech-services-quotas-and-limits)
  [Azure voice catalog](https://learn.microsoft.com/en-us/azure/ai-services/Speech-Service/language-support)

### Replay a real, labeled clip

Use the recorder above with a dialogue-bearing scene. Fill in `lines` in the generated reference
with `speaker`, `text`, `start` and `end` for each audible English line, ordered by start time in
seconds. Keep naturally overlapping dialogue as separate entries with their original time ranges.
Preserve a separate validation capture for final comparisons.

```powershell
$wav = 'D:\AnyDub-G1-data\game-audio\validation\mission-dialogue-1.wav'
$ref = [IO.Path]::ChangeExtension($wav, '.reference.json')
.\.venv\Scripts\python.exe benchmark.py init-reference $wav
# Fill in the annotation before running the commands below.
.\.venv\Scripts\python.exe benchmark.py check-reference $wav
.\.venv\Scripts\python.exe engine.py --wav $wav --game gta5-enhanced --mode analysis --vad silero --fast-replay --output evidence\gta-analysis-1
.\.venv\Scripts\python.exe benchmark.py report evidence\gta-analysis-1 --reference $ref
# On a host with enough commit and VRAM, run matched GPU trials with fresh output paths.
.\replay_gpu.ps1 -Recording $wav -Output evidence\gta-clause-split-1 -Capacity 512 -InlineRows 64 -SerialGpuLoad -Vad silero
.\replay_gpu.ps1 -Recording $wav -Output evidence\gta-whole-line-1 -Capacity 512 -InlineRows 64 -SerialGpuLoad -Vad silero -WholeLineVoice
```

For a synthetic reproduction, run `benchmark.py suite fixtures <new-fixture-dir>`, then use its
`suite.wav` and `suite.json` in the analysis and reports. Use matched variants with
`--asr-decoder modified_beam_search` or `--speaker-evidence voiced`.

## 15. Overnight continuity and desktop integration, 2026-12-01

- At the start, Windows reported 5.75 GiB available RAM, 5.82 GiB commit headroom and 13,738 MiB free
  on the RTX 5060 Ti. The project drive had 57.4 GiB free. No leftover high-memory AnyDub backend
  was identified. GPU startup and a new heavy game launch remain deferred at this memory level.
- Started the uncached CPU soak in `evidence/overnight-local-no-cache-20261201` with 300 paced passes
  of the 24.28 s synthetic fixture, 7,284 seconds of input, clock playback, and fresh cast state.
  It started from checkpoint `360cf1b`. It measures controlled no-cache stability and does not use
  the cinematic stack, Windows audio output, or an active game. Final evidence is pending.
- The Windows app now starts the existing Maya and Gemma pipeline with Silero, serial GPU startup,
  512 Maya capacity and 64 inline rows. Diagnostics list missing local prerequisites and Windows
  memory. The UI shows both onset and post-end latency, preserves the character palette for each
  engine, and offers game-mix reduction at startup. CPU voice is explicitly a preview.
  A Tk smoke with an injected engine trace verified the GPU settings and latency display.
- The recorder now captures a read-only Windows mixer snapshot for the selected process tree.
  The live engine reports when matching sessions are muted or near zero. This addresses a
  reproducible cause of silent recordings. The old GTA sample did not log mixer state, so its
  original cause remains unverified. The app still requires a real unmuted game recording.
- Reviewed the two handoff integrations. Neither CLI or handoff skill was found in the checked
  installation paths. The small cross-agent checkpoint skill is Windows-compatible, while
  SessionFlow can index broader local session history. Existing Git and this handover are the
  working continuity path. No new hooks or whole-history indexing were enabled.
  [Cross-agent handoff](https://github.com/kristianrolando/cross-agent-handoff)
  [SessionFlow](https://github.com/HarryHeYu/sessionFlow)

## 16. Windows installation preview, 2026-12-01

- Added pinned CPU runtime dependencies, local setup and launch scripts, an installer recipe,
  a portable zip builder, and [installation instructions](INSTALL.md). NSIS 3.13 was used from the
  official portable archive after checking the published SHA-256. The Inno compiler on this PC is
  restricted to non-commercial use, so its trial was not used as the build path.
- Built the native capture helper without warnings and compiled the NSIS installer with warnings
  treated as errors. Verified per-user installation under an isolated ID and path containing spaces.
  A fresh installed environment downloaded and hash-checked the CPU models and played a single
  synthetic line with zero underruns. The uninstaller removed its own files and registry entry while
  preserving a test data marker. User sessions are stored separately from installed code.
- An automatic policy review blocked running the official The Dark Mod bootstrap in an isolated
  test directory. No gameplay capture from that title was made. The current confirmed game
  evidence remains the prior GTA V run.
- The Windows build is a development preview. It does not provision the GPU environment yet.
  Continue with cinematic provisioning, capture isolation evidence, new annotated gameplay,
  and performance plus native Hindi listening gates before release.

## 17. Stereo benchmark capture, 2026-12-01

- `record_game.py --stereo` captures two channels with the same WASAPI process isolation and QPC
  timing. Capture sample counts are per channel. Stereo WAVs can be fingerprinted and annotated
  just like mono ones. `engine.py --replay-channel left|right|mix` enables comparisons against the
  exact same annotation. The default live and replay paths still use mono.
- The native helper built with no warnings. A controlled Windows renderer sent 440 Hz left and
  990 Hz right. Capture preserved 38,720 frames per channel with no discontinuity. Channel
  separation was 68.7 dB and 72.8 dB. This demonstrates channel preservation on the test device.
  [Stereo capture evidence](evidence/stereo-loopback-20261201/result.json)
- A targeted search for GTA V and other supported titles found no identifiable existing OBS
  recording. Audio from a real game must be captured separately. Start with the next
  dialogue-bearing GTA scene at a known audible Windows session level, then compare the
  downmix and both channels against its signed annotation.

## 18. Loaded voice benchmark safeguards, 2026-12-01

- Added safeguards to the existing `load_sim.py` and `voice_load_bench.py` drafts. Whole-line and
  split trials alternate order at each repeat, with the same text and voice. A loaded sample is
  accepted only when the simulator is alive and reporting reserved VRAM and rendered frames before
  and after synthesis. Partial results are persisted after each accepted row. Simulator CPU workers
  get a clean stop request. Synthetic contention remains distinct from GTA V frame-time evidence.
- A Windows preflight measured 4.12 GiB system commit and 13.65 GiB free CUDA VRAM. The check
  declined startup below the observed 9 GiB commit budget, created no Maya process and recorded
  zero synthesis trials. The fresh, stale, and exited simulator cases were verified with a
  mock process. [Preflight evidence](evidence/maya-load-preflight-20261201/result.json)
- `checkpoint.py` can report exact HEAD, working-tree status and a running trace's stage counts
  without copying dialogue or raw logs. Use it to check the CPU soak or hand off a running job.

```powershell
.\.venv\Scripts\python.exe checkpoint.py --trace evidence\overnight-local-no-cache-20261201\trace.jsonl
.\.venv\Scripts\python.exe voice_load_bench.py evidence\maya-loaded-new --load --preflight-only
# When the host can also reserve the simulated load after Maya warms, use a fresh output:
.\.venv\Scripts\python.exe voice_load_bench.py evidence\maya-loaded-run-new --load
```

## 19. Audio reliability and stereo stress test, 2026-12-01

- Added an experimental center-focused replay filter and a reproducible stereo stress fixture.
  Six labeled lines were tested at −4 dB speech-to-background ratio in the stereo downmix.
  Downmix, left, right and center-focus WER were 4.35%, 4.35%, 10.87% and 13.04% respectively.
  Center focus removed one false detection and aligned one more independent speaker span,
  but raised recognition errors. The default mix remains unchanged. Results are synthetic,
  with no claim of live isolation quality.
  [Stereo stress evidence](evidence/stereo-voice-stress-20261201)
- Maya's first-audio admission deadline now defaults to 8 seconds, against the 3.284 s first
  chunk observed under capped GTA V load. This changes the rejection deadline. It neither adds
  waiting to a successful request nor demonstrates faster generation. Override
  `LIVEDUB_MAYA_QUEUE_DEADLINE_MS` for a matched experiment. Invalid values fail before launching
  the backends. The live setting remains unmeasured at the current commit headroom.
- The Windows playback callback writes into the device's stereo buffer directly and counts
  PortAudio underflows separately from producer gaps. A 200 ms controlled tone completed on
  the WASAPI callback with zero counts in either category. The Python mixer's mute was on,
  so this verified device scheduling rather than audibility. Ducking errors and unsuccessful
  restoration now appear explicitly in the session trace.
- The installed app can reuse this machine's existing cinematic assets and runtime. Verified
  the actual installed app resolved Maya, Gemma and llama.cpp without re-downloading them or
  starting GPU inference. [Setup instructions](INSTALL.md)
- All 22 tests passed. The updated installer and portable zip were built in
  `runs/windows-preview-20261201-cinematic-link`.

Reproduce the stereo experiment with `benchmark.py stereo-stress fixtures\clean.wav <new.wav> --snr-db -4`,
then run the analysis command from §14 with `--replay-channel mix|left|right|center` and a fresh
output directory for each variant.

## 20. Desktop session preferences, 2026-12-01

- The desktop remembers the selected game executable across processes and application restarts,
  plus operating mode, performance profile, Hindi volume and ducking preference. It never
  remembers a PID. The app verifies that a selected PID still resolves to the selected executable
  before starting capture. Previously selected non-library games can be detected again.
- Verified Tk preference restoration, preferred game selection and stale PID rejection with a
  simulated process. Verified the native Windows guard refuses a second desktop for the same
  data profile and permits separate data profiles. The desktop cannot open a duplicate model
  stack for the same profile through a second launcher. Clean capture cancellation no longer
  reports pipe truncation if the stop signal arrived during a partial packet.

## 21. Real human dialogue under a film mix, 2026-12-01

- Created a signed stereo reference for 105–270 s of *Sintel* (2010), © Blender Foundation,
  CC BY 3.0. The English SRT supplies 17 dialogue reference cues. Speaker names were assigned
  from the published transcript. The audio and SRT are in `D:\AnyDub-G1-data\licensed-film\sintel`.
  [Source audio and captions](https://media.xiph.org/sintel/)
  [Speaker transcript](https://en.wikisource.org/wiki/Sintel)
  [License](https://creativecommons.org/licenses/by/3.0/)
- Silero and Zipformer reached 27.38% WER by the published subtitles on the unfiltered mix
  and 26.19% with center focus (one word difference). Only seven cues yielded independently
  matched timed spans. The unfiltered mix split one known same-speaker pair among six assigned
  lines. Center focus split two pairs among seven assigned lines. These estimates are exploratory
  because subtitle display durations differ from acoustic starts and ends. No film mode was
  selected as a production default. This is recorded human dialogue under a real soundtrack
  and effects, not raw gameplay or live latency evidence.
- Outside the caption ranges, the separate published music and effects stem correlated 0.926
  with the finished mix. A fixed-gain subtraction left 37.7% of the mix's RMS there. It is not a
  sample-exact dialog stem and must not be treated as ground truth for source separation.
- `benchmark.py subtitle-reference` now takes an SRT and source offset to build a signed replay
  reference. Labels are optional for subtitles. The scorer omits speaker metrics when none are
  available. Timestamp-based results from SRT need acoustic verification before release.

## 22. Recognition alternative and Windows resource evidence, 2026-12-01

- Added Nemotron to analysis mode for repeatable comparisons without a voice backend. On the same
  29.9 s *Sintel* clip and seven subtitle cues, Zipformer measured 20.51% WER, 2.04 s analysis
  time and 235.4 MiB peak process RSS. Nemotron measured 15.38%, 28.20 s and 860.1 MiB. Analysis
  time begins at replay and includes VAD, ASR and speaker work. This is a two-word gain over
  39 reference words, with much higher CPU time. The production recognizer stays Zipformer.
  [Matched ASR comparison](evidence/sintel-asr-ab-20261201)
- `game_bench.py` and `live_run.py` can now record Windows system commit, per-process private
  memory, and dedicated/shared GPU counters. Engine-tree measurements can include local model
  subprocesses. Resource-only mode generates real resource rows even without ETW permissions
  and reports no frame-time result. Live capture expiry is independent of the sampler.
  [Resource sampler smoke](evidence/overnight-resource-counter-smoke-20261201/performance.json)
- Resource-only verification targeted the ongoing CPU fixture process, not a game. The final
  sample showed 1,756.85 MiB private memory, 496.34 MiB working set and 3.94 GiB system commit
  headroom. Separate Windows PDH checks found both dedicated and shared counter instances.
  A GPU recognizer, real gameplay frame times, and cinematic acceptance remain unverified.

## 23. Overnight resume point

- The account's five-hour Codex window reached 99% used. The last checked stability trace had
  43.78 minutes, 753 completed lines, zero failures and zero underruns, with no final drain event.
  This is a partial observation. The existing process was left running with its report command.
- Check `evidence/overnight-local-no-cache-20261201/summary.json` for a terminal result. If absent,
  use `checkpoint.py --trace evidence/overnight-local-no-cache-20261201/trace.jsonl`. A trace
  without `drained` does not pass the two-hour gate. Preserve the partial trace if the process
  has exited, then restart the command from §15 using a fresh evidence and state path.
- The current Windows development preview is staged in `runs/windows-preview-20261201-current`.
  The earlier isolated installer test verified installation, offline CPU playback, and
  uninstall with data preserved. For the current build, compile and archive checks were
  repeated. GPU synthesis and live gameplay are still pending.
- Start the next session with the stereo GTA capture from §17. Maya load needs verified available
  Windows commit. Use §18 to check it before loading the model, then compare whole-line and split
  playback. The film benchmark in §21 supplements this work. It cannot certify in-game accuracy,
  speaker consistency, FPS or the Hindi listening gate.

## 24. Claude session, 2026-12-02

- **Two-hour stability gate passed** for the local CPU pipeline (`evidence/overnight-local-no-cache-20261201`):
  2,100/2,100 lines, 0 failures, 0 underruns, 0 cache hits, drained, 7,300 s, peak RSS 646 MiB, backlog peak 2.
  Post-end p50 4.58 s (CPU voice). The GPU pipeline (Gemma + Maya) still needs its own long run.
- Development tooling (user request): Serena upgraded 1.7.0 → 2.1.0 (uv tool) and registered for Claude Code
  at user scope (`~/.claude.json` mcpServers, `--context claude-code --project-from-cwd`). Its Python language
  server needed `uv.exe` in `%USERPROFILE%\.local\bin` (hard link to the WinGet uv 0.12.13). Verified
  symbol overview, find_symbol and find_referencing_symbols on this repo. Dashboard auto-open disabled.
  ccusage 20.1.2 was already installed and verified. Context Mode 2.2.4 is registered for Claude Code as
  **MCP only** (ctx_execute/ctx_batch/ctx_index/ctx_search…), deliberately without its PreToolUse hooks. Those
  hooks deny full Reads > 16 KB, `cat`/`tail` dumps and stdout curl, which would add denied round trips to
  this project's workflows. Codex keeps its own older Context Mode entry (untouched). Backups are in
  `%USERPROFILE%\.claude\backups\pre-optimization-20261202`. New `CLAUDE.md` (imports AGENTS.md) and a global
  `~/.claude/CLAUDE.md`. SPECIFICATION.md §21–22 record the accelerated-development and efficiency directives.
- Parallel agents (desktop, QA, character) launched 2026-11-29 stopped at once on the weekly usage limit and
  produced no work. Codex later covered QA instrumentation, the installer preview and benchmark safeguards (§13–23).
- Blocked on hardware sharing: the user was running another game (6.8 GB VRAM), so the loaded voice benchmark
  (`voice_load_bench.py --load`, needs ~6 GB for the simulator plus ~8.5 GB for Maya) could not run. No GTA V
  recording exists yet for the real-game dataset (`record_game.py`, data on `D:\AnyDub-G1-data\game-audio`).

## 25. Root cause of in-game voice stalls: VRAM oversubscription (2026-12-02)

`vram_pressure_bench.py` (new) adds components one at a time, waits 3 s before each line, and reads per-process
dedicated/shared GPU memory from PDH (`evidence/vram-pressure-20261202b`):

| Stage | Maya resident | Maya first audio (short / medium / long) | Gemma MT | Simulator |
|---|---|---|---|---|
| A Maya only | 6.92 GiB | 33 / 32 / 35 ms | — | — |
| B + Gemma E4B | 6.92 GiB | 32 / 32 / 35 ms | 186 ms | — |
| C + 5 GiB game sim | **5.49 GiB** | **1,900** / 54 / 51 ms | 268 ms | fps min 2.6, GPU stalls up to 370 ms |
| D + Maya keep-warm (1 frame / 0.5 s) | 6.74 GiB | 55 / 56 / 55 ms | **6,276 ms** | fps min 3.0, stalls up to 321 ms |

- Once game + Maya + Gemma exceed dedicated VRAM, Windows evicts the idle process. The first Maya line after Gemma
  runs stalls ~1.9 s (the GTA V line: 3.28 s). Keep-warm (`MayaVoice.keep_warm`, off by default) only moves the
  stall to Gemma, and the game stutters either way. **The fix is a VRAM budget, not a timeout or a warmer.**
- Earlier `voice_load_bench` runs (5 GiB sim, no Gemma; `evidence/voice-load-20261202c`): first audio 36–51 ms,
  RTF 0.31–0.38, whole vs clause split equal. So GPU compute contention and 2.6 CPU threads alone don't cause stalls.
- Budget today: Maya 6.9 + Gemma 3.25 + desktop ~1.3 = ~11.5 GiB, leaving ~4.8 GiB for the game on 16.3 GiB.
  Next: int8 weight-only Maya backbone (target ~1.5 GiB saving, possibly faster at batch 1), measured for quality.
- `voice_load_bench.py --allow-pagefile-growth` and `windows_metrics.growable_commit_headroom()` (current 11.5 GiB,
  growable 31.5 GiB) let benchmarks count growable pagefile capacity.

## 26. VRAM budget fixed: lazy loader + int8 Maya backbone (2026-12-02)

- **Lazy loader** (`patches/maya2-native-anydub.patch`, `tts/model/load_s3.py`): under `MAYA3_LOW_RAM`, tensors stream
  from disk straight into the GPU-built model, so no 5.8 GB GPU state dict is staged. Removes ~1.13 GiB of unreleasable
  allocator fragmentation; audio bit-identical; load 107 → 91 s.
- **int8 backbone** (`int8_linear.py` Triton GEMV + `serve/fast_backbone.py`, `MAYA3_INT8=1`): q/k/v, gate/up, o, down
  projections as int8 rows + per-row scales (HF modules are views of the fused tensors). Cache-honest 28-layer CUDA-graph
  microbench: 1.95× faster, 2.62 → 1.31 GiB. In Maya: RTF 0.289 → 0.255, first audio 29 → 59 ms (prefill rows > 8
  dequantize on the fly; an int8 prefill kernel is the fix). Whisper-small round trip CER bf16 17.1 % vs int8 19.5 %
  (ASR noise; no content word lost). **Human A/B pending: `evidence/panel-int8-20261202/listen.html`.**
- Engine: `--maya-precision int8|bf16` (default int8). `maya_server(precision=)` sets `MAYA3_INT8` and PYTHONPATH.
  `MayaVoice` version includes the precision (cache isolation). `int8_linear.py` is added to `build_windows.py` FILES.
- **Pressure test** (`evidence/vram-pressure-int8-lazy-20261202`; Maya + Gemma + 5 GiB game sim, 3 s idle before each
  line): Maya stays resident at 5.08 GiB; first audio 86–102 ms (was 1,900); Gemma 213 ms; sim fps min 59.97 and GPU
  stalls ≤ 2.3 ms (was 2.6 fps and 370 ms). Keep-warm no longer needed.
- **Full GPU suite** (`evidence/suite-int8-lazy-20261202`): 26/26, 0 underruns, WER 8.7 % (unchanged), post-end p50/p95/p99
  636/871/977 ms (was 656/1085/1748), dubbing VRAM ready 9.79 GiB global (was 11.53).
- New tools: `vram_pressure_bench.py` (stage A/B/C/D eviction test, `MAYA3_PRECISION` env), `voice_intelligibility.py`
  (faster-whisper Hindi round-trip CER gate; weights in `D:\AnyDub-G1-models\whisper`).
- Re-apply the Maya patch on a fresh clone: `git -C research/maya2-native apply ../../patches/maya2-native-anydub.patch`
  (base commit c6b37686).
- Next VRAM candidates (not done): text embedding to CPU (−0.59 GiB), unload Mimi encoder (−0.14), depth decoder int8 (−0.53).
- **Next action:** real GTA V verification of this fix (the user launches the game; `live_run.py --pid` with defaults),
  plus the int8 listening verdict. Independent work meanwhile: int8 prefill kernel, game-audio dataset (needs the game).
- **Update (same day): int8 prefill GEMM** (`_int8_gemm`, M > 8). Replaces the dequantize fallback (3–18× faster per call,
  same 0.9 % error). Maya int8 now: **4,995 MiB** (bf16 7,906), first audio p50 **30 ms** (bf16 29), RTF **0.247** (bf16 0.289),
  all `aeos_argmax` stops (`evidence/maya-int8-gemm-scenes-20261202`). Whisper large-v3-turbo round trip: bf16 8.4 % vs int8
  8.6 % CER, equivalent (`evidence/voice-intelligibility-turbo-bf16-vs-int8-20261202.json`). `panel-int8-20261202` was rebuilt
  with these clips. `voice_intelligibility.py` now defaults to large-v3-turbo (weights in `D:\AnyDub-G1-models\whisper`).

## 27. Second-pass recognition study (2026-12-02)

`asr_refine_eval.py` cuts reference-timed Sintel segments (short-dialogue-v2: 7 lines; film-mix: 17 lines, 165 s) and
decodes each with zipformer and Parakeet. GPU runtime: `D:\AnyDub-G1-venvs\asr-gpu` (onnxruntime-gpu 1.23.2, onnx-asr, CUDA 12 /
cuDNN 9 from nvidia-* wheels; also sherpa-onnx 1.12.21+cuda). Models on D: (`D:\AnyDub-G1-models\hf`, `parakeet-tdt-0.6b-v3-fp32`,
`-fp16`). Evidence: `evidence/asr-refine-20261202`.
- Parakeet v3 fp32 on CUDA: **WER 2.6 % / 9.5 %** vs zipformer 25.6 % / 29.8 %, 106 ms per line, 3.1 GB VRAM. Cased + punctuated.
- Parakeet v3 fp16 (onnxruntime converter; onnxconverter-common broke Add/Cast types): 7.7 % / 13.1 %, 200 ms, 1.5 GB.
- Rejected: sherpa-onnx CUDA 1.12.21 (garbles Nemotron; Parakeet v2 fp16 returns empty), Parakeet int8 on CUDA (~430 ms),
  Parakeet on CPU (0.5–0.7 s per line on the i3).
- Design: run the second pass at the existing 200 ms early-finalize point, so its result arrives close to the 360 ms endpoint
  and adds little or no delay. Profile choice (fp32 vs fp16 vs off) depends on the live game's VRAM.

## 28. GPU second pass integrated; startup eviction fixed (2026-12-02)

- `asr_refiner.py`: Parakeet v3 server in `D:\AnyDub-G1-venvs\asr-gpu` (stdin/stdout framing, ready line, 5 s
  timeout that kills a stuck server) + thread-safe client. Engine `--asr-refine off|parakeet-fp32|parakeet-fp16`
  (default **off**); `replay_gpu.ps1 -AsrRefine`. The pass starts at the 200 ms early-final point; finish/speculation
  reuse it; the refined text replaces the streaming text (`recognized.streaming` keeps the zipformer text).
- **Filler guard**: when the streaming text is empty, refined text needs ≥2 non-filler words. Parakeet invents
  "Mm-hmm./Yeah./Um/No" on breaths and music; without the guard those would be dubbed. `tests/test_asr_refine.py`.
- Engine analysis on Sintel (`evidence/sintel-refine-20261202`, `*-filtered`): WER zipformer → +fp16 refine:
  short 20.5 % → **2.6 %**, film mix 27.4 % → **8.3 %**. fp32 = fp16 accuracy in-engine, so fp16 (1.5 GB) is preferred.
  (An earlier "filtered" run hid a NameError: `engine.py` lacked `import re`. Fixed and re-run; the numbers above are the valid ones.)
- GPU suite with refine fp16 (`suite-refine-fp16-20261202`): 26/26, 0 underruns, WER 8.7 → 6.0 %, post-end p50/p95
  836/1104 ms (+200 ms vs no refine), dubbing VRAM 11.6 GiB. A 120 ms trigger improved p50 (739) but blew up the tail
  (p95 3.0 s; `-early2`), so it was reverted to 200 ms (`REFINE_AFTER_S`).
- **Startup eviction found and fixed**: Gemma's load briefly overcommits VRAM and evicts the idle, already-warmed Maya,
  so the first real line took 7.8 s inside Maya (`suite-refine-fp16-warm-20261202/voice.log`). `LiveDub.rewarm()` now touches
  Maya, refiner and Gemma once after everything has loaded (trace `rewarmed`). Verified: rewarm voice 4.5 s (the
  evicted pages coming back), first real line 293 ms (`suite-refine-fp16-rewarm-20261202`).
  That run happened while the user was playing an Unreal Engine game (`Maine-Win64-Shipping`, ~3–4 GB VRAM). With
  game + Maya + Gemma + Parakeet at 14.9 GiB it still completed 26/26 with 0 underruns (p50/p95 1314/1865 ms). Real
  contention, not comparable with the other suites.
- Next: rerun the refine and no-refine suites with no game for a clean comparison; then the live GTA V test
  (`live_run.py --pid <PID> --asr-refine parakeet-fp16`) to settle the default; int8 listening verdict pending.

## 29. Live GTA V demo sessions (2026-12-02, user recorded with OBS)

- The Python audio session had been muted in the Windows mixer; the user unmuted it (verified via `own_output_state`).
- Test (`evidence/gta5-live-demo-test-20261202`, refine fp16): 29/32 dubbed, 0 underruns, accurate ASR, Maya first chunk
  34–133 ms (eviction fixed), but post-end p50 5 s / max 18 s from queue build-up in continuous dialogue
  (Hindi 137 s vs English 132 s in a 178 s scene) and wrong-gender voices (characters 5–12, 5 of 8 female).
- Fixes: `tempo.py` WSOLA catch-up (1.12× / 1.25×, Hindi words intact by Whisper check), stale > 8 s logged as
  `dropped_stale`; female pitch threshold 162 → 185 Hz and unclear → male palette; rewarm retries on Maya 503.
- Startup failures `b`/`c`: "bad allocation" loading small CPU models after Gemma (system commit exhausted while
  GTA V held 7.9 GB). Committing and releasing 12 GB beforehand forced pagefile growth (free commit 7.7 → 13.1 GB);
  then `d` started.
- **Recording session** (`evidence/gta5-live-demo-recording-20261202d`, 20 min): 92 spans, 68 dubbed, 22 non-speech
  filtered by the filler guard, **2 failures `IndexError('list assignment index out of range')` (bug, not yet found)**,
  0 underruns; post-end p50 3.0 s, p90 11.7 s, max 13.8 s; tempo used 15× (1.12/1.25); 29 lines "uncertain" speaker
  (default Ritvik); VRAM ~14.2 GB, CPU median 52 %.
- User feedback: 3 s delay unacceptable, some male characters got female voices. Proposed plan (awaiting approval):
  duration-fitted Hindi, earlier/smoother catch-up, clause-early start for long lines, faster endpointing, overlapped
  stages; voiceprint gender classifier, evidence-based voice locking, better character separation, manual override;
  record English game audio during the next session for repeatable testing.
