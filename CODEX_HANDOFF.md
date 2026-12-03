# AnyDub G-1 / LiveDub Engine — Full Report and Handoff to Codex

Written 2026-11-27 by Claude Opus 5.5 at the end of its work session. Project: `G:\AnyDub G1\GameDubAI2`.
Companion document: `HANDOVER.md` (architecture, evidence tables). This file is the complete narrative plus
the exact state at the moment work stopped, and a ready-to-paste prompt for Codex (section 9).

---

> **Update 2026-11-27 evening (Claude):** Codex continued from this file. Codex's own and Claude's later results are in `HANDOVER.md` §10 and §11. Current defaults: `--mode gpu --speculation early` (post-end p50 0.66 s, p95 1.09 s, 0 underruns on the 4-fixture suite). VRAM (~10.4 GiB above idle) and the full G: drive are the open blockers. Sections 2 to 7 below describe the state at the time of the first handoff.

## 1. Where things stand in one paragraph

The full GPU pipeline now works end to end on a replayed fixture. It runs English capture/replay → streaming
ASR → speaker identity → Gemma 4 dubbing translation → Maya 2 Native streaming Hindi voice → persistent
low-latency playback. On the clean fixture all 7 lines completed with 0 failures and 0 underruns. Median delay from
the end of English speech to the first Hindi audio is **1.19 s** (p95 1.44 s); GPT-6.2 Extra's baseline was 4.48 s / 8.72 s.
Two blockers remain. (1) Dubbing used **~13.7 GB of VRAM**, which cannot fit beside a game on the 16 GB RTX 5060 Ti.
(2) **The G: drive is full** (2 GB free). Voice quality still has no human verdict (blind panel ready, unrated).
No real game has been dubbed. **Not releasable.**

## 2. Exact state at the moment work stopped (read this first)

| Item | State |
|---|---|
| Last git commit | `03cfa74` (Maya measured, panel-2, Nemotron comparison) |
| **Uncommitted, on disk** | `engine.py` (GPU mode, speculation, 60 ms prebuffer), `characters.py` (per-engine palette, pitch fix), `veena.py` (`server(extra=())`), new `maya_voice.py`, evidence `clean-gpu-1`, `clean-gpu-2` (empty, killed while loading), `gpu-clean-vram.txt`, `gpu-clean-2-vram.txt` |
| Verified | `clean-gpu-1` run: before the pitch fix and before speculation |
| **Not verified** | pitch-band fix (female voice), speculative identity + translation, 60 ms prebuffer. Run 2 was stopped during model loading |
| Processes | All LiveDub processes stopped (engine, llama-server, maya3.server). Nothing of ours is running |
| **Disk** | **G: has 2.0 GB free of 235 GB.** Something outside this project filled it |
| Interrupted file move | `assets/svara/` was moved to `C:\Users\MSI\AnyDub-parked-models\svara\model.gguf` (verified intact, 2,092,568,768 bytes). svara was rejected, so nothing in the engine needs it. `assets/mt-llm/Hy-MT2-1.8B-Q4_K_M.gguf` was **not** moved (still on G:) |
| Partial download | `assets/mt-llm/gemma-4-E2B-it-Q4_K_M.gguf` is **incomplete** (2.05 of 2.96 GiB; curl exit 23 = disk full). Resume with `curl -C -` once there is space |
| Other workloads on this PC | A separate project `<another local project>` (AnyDub C-1, `anydub.orchestrator` / `anydub.server`) uses the GPU and RAM. Do not touch it, but expect it to compete for VRAM and commit memory |

## 3. What was done, in order

1. **Inspected** GPT-6.2 Extra's workspace (24 files, ~2,085 lines). Found it was not a git repo.
2. **Checkpointed**: `git init`; commit `f2bdbb5` = untouched handover state.
3. **Verified previous claims** (details in `HANDOVER.md` §2):
   - Capture isolation is real: 106.95 dB, tone test only.
   - **The 2-hour soak never finished.** It ran 709 s; 192 of its 200 lines were cache hits.
   - The Veena OOM was environmental.
4. **Translation research and harness**:
   - `dub_mt.py`: dubbing-register prompt, तुम/तू/आप rules, speaker-gender agreement, context lines, output validation.
   - `mt_eval.py`: 24 lines with human references and an ASR-style input mode.
   - `text_norm.py`: uppercase→sentence case; spelled numbers→digits.
   - Results:
     - Argos is unacceptable.
     - HY-MT1.5 leaks context lines.
     - Hy-MT2-1.8B is unstable.
     - **Gemma 4 E4B is best**: p50 205 ms alone, 3.2 GB VRAM. "Wait for me by the bridge" → पुल के पास मेरा इंतज़ार करना। Sarcasm is kept.
5. **Playback**:
   - `player.py`: one persistent WASAPI stream, ordered, never overlapping, streams chunks as they arrive.
   - First audio is 11–41 ms after push (was 0.6–1.0 s).
6. **Pinned llama.cpp**: `tools/llama-b12722` (official b12722, CUDA 13.5). LM Studio's CUDA 12 backend failed on Gemma 4.
7. **Root-caused the "CUDA out of memory" errors**:
   - On this Windows setup every GPU allocation is also charged to system *commit* (RAM + pagefile), about 1:1.
   - Measured: CUDA init −1.4 GB commit; a 1.5 GB GPU allocation −1.5 GB commit.
   - The user enlarged the pagefile (commit limit 33.9 GB, growable to ~54 GB).
8. **Voices** (8 shared emotional scenes, `scenes.py`):
   - Kokoro baseline: CPU, not streaming.
   - Veena: 711 ms first chunk, RTF up to 1.08.
   - svara: rejected; truncated lines, 2 voices.
   - **Maya 2 Native** (Apache-2.0):
     - Needed an AnyDub low-RAM loader patch, saved as `evidence/maya2-anydub-lowram.patch`.
     - Measured ~30 ms first chunk, RTF 0.29, 8.05 GB VRAM, all lines stopped cleanly.
   - Blind panel `evidence/panel-2/listen.html` (Maya/Veena/Kokoro) is **unrated by the user**.
9. **ASR comparison** (`evidence/asr-compare-1.json`):
   - Nemotron streaming 0.6B int8: 0 % WER on the fixtures, with case and punctuation.
   - But it is too CPU-heavy on the i3 (RTF ~0.8). Zipformer (current) is 2–4 % WER, uppercase, RTF 0.06.
10. **Engine integration** (`--mode gpu`, uncommitted):
    - `maya_voice.py` launches `maya3.server` from `.venv-gpu` and streams raw PCM over persistent HTTP.
    - Gemma runs through `veena.server(..., extra=("-ot","per_layer_token_embd=CPU"))`. Both load in parallel threads.
    - `Characters` gets the engine's male/female palette, so voices persist per character and gender.
    - The translator receives `Character N (male|female)` plus the last 2 lines.
    - The cache key includes the engine versions.
11. **First GPU run** (`evidence/clean-gpu-1`):
    - 7/7 lines, post-end p50 1.19 s.
    - Stage medians: final ASR 0.43 s, identity 0.18 s, MT 0.48 s, Maya first chunk 0.04 s, to DAC 0.04 s.
    - VRAM peaked at 15,058 MiB total (1,330 before start).
    - Bugs found: (a) the female speaker got a male voice (pitch band "uncertain"); (b) Gemma ran at only 23–45 tok/s with its PLE table on the CPU while Maya also ran.
12. **Fixes written, NOT verified**:
    - Pitch band: male < 150 Hz, female > 162 Hz. The fixture female median is 174–201 Hz.
    - Speculative identity + translation start 120 ms into the end-of-line silence. They are reused only if the final text, speaker label and dialogue history are identical.
    - Maya prebuffer is 60 ms.

## 4. Key measurements (all on this PC)

| What | Value | Evidence |
|---|---|---|
| Capture isolation (tones) | 106.95 dB | `evidence/capture-verified` |
| Player push → first audio | 11–41 ms | `player.py` test, `HANDOVER.md` §3 |
| Gemma 4 E4B translation (alone) | p50 205 ms, max 518, 3.2 GB VRAM | `evidence/mt-eval-gemma4-e4b-asr` |
| Gemma inside full pipeline | 0.37–0.60 s | `evidence/clean-gpu-1/trace.jsonl`, `translator.log` |
| Maya 2 first chunk / RTF / VRAM | ~30 ms / 0.29 / 8.05 GB; load 202–264 s | `evidence/maya-scenes-1` |
| End-to-end post-end (CPU Kokoro) | p50 4.34 s | `evidence/clean-device-persistent` |
| **End-to-end post-end (GPU mode)** | **p50 1.19 s, p95 1.44 s** | `evidence/clean-gpu-1/summary.json` |
| VRAM, dubbing only | ~13.7 GB | `evidence/gpu-clean-vram.txt` |

## 5. Environment facts Codex must know

- Hardware:
  - RTX 5060 Ti 16 GB (Blackwell sm_120), driver 621.40.
  - i3-10105F (4 cores), 16 GB RAM, Windows 11.
- `.venv` (Python 3.11): CPU stack and the engine. `.venv-gpu` (Python 3.11): torch 2.8.0+cu128, triton-windows 3.4, transformers 5.6.2, `maya3` editable from `research/maya2-native` (commit `c6b37686`, **locally patched**).
- Maya env vars: `MAYA3_LOW_RAM=1 HF_HOME=G:\AnyDub G1\GameDubAI2\assets\hf HF_HUB_OFFLINE=1`.
  Without the patch and `MAYA3_LOW_RAM`, loading fails with "paging file is too small" (os error 1455).
- llama.cpp:
  - `tools/llama-b12722/llama-server.exe` is picked automatically by `veena.server_binary()`.
  - Env overrides: `LIVEDUB_LLAMA_SERVER`, `LIVEDUB_LLAMA_ARGS`, `LIVEDUB_SERVER_TIMEOUT` (default 400 s; HDD loads are slow).
- Gemma 4 E-models: pass `-ot per_layer_token_embd=CPU`, or a ~2.9 GB single allocation fails.
- Shell gotcha: Python patches sent through bash heredocs mangled `"\n"` twice. Write patch scripts to files.
- Git identity used: `-c user.name="TECH GPT" -c user.email="techgpt@localhost"`. Commits end with a co-author line.
- Installed games: **only GTA V Enhanced is complete (111 GB, G:\SteamLibrary)**. Spider-Man Remastered (142 MB), RDR2 (496 MB) and Cyberpunk (0 B) are incomplete. Use normal Steam launch only. No loader or anti-cheat modification.

## 6. Known problems, ordered

1. **G: drive full** (2 GB free). Must be resolved before downloads, long traces or soak runs.
2. **VRAM**: Maya 8.05 GB + Gemma 3.2 GB + CUDA contexts ≈ 13.7 GB. A 1080p game needs roughly 6–9 GB. Need ≤ ~6–7 GB for dubbing.
3. **Unverified fixes** (gender pitch band, speculation, prebuffer). Re-run the clean fixture first.
4. **Gemma throughput in the pipeline** (23–45 tok/s). CPU contention on the 4-core i3; PLE on CPU via mmap. llama.cpp suggests `--load-mode none` with CPU tensor overrides.
5. **Voice quality not human-rated**. `evidence/panel-2/listen.html` + `ballot.csv` (key in `key.json`).
6. ASR is uppercase and unpunctuated (zipformer). Nemotron is accurate but CPU-heavy.
7. **English dialogue still audible**. No ducking or separation yet.
8. No backlog policy for rapid dialogue (time-stretch ≤ 1.15× or drop stale lines).
9. The 2-hour soak must be redone with the cache disabled.
10. The UI (`desktop.py`) is a Tkinter preview, not premium. Packaging not started.

## 7. Next plan (what Claude was about to do)

1. Free space on G: (ask the user; do not delete user data). Then resume the Gemma E2B download.
2. Re-run `engine.py --wav fixtures/clean.wav --mode gpu --state runs/gpu-state-3 --output evidence/clean-gpu-3 --save-audio`. Verify:
   - The Zira lines get a **female** Maya voice (palette `FEMALE` in `maya_voice.py`).
   - `speculation reused=True` events appear in the trace.
   - Post-end p50 drops below ~1.0 s.
   Then run `effects` and `rapid` fixtures.
3. VRAM budget experiments, each measured with nvidia-smi sampling and translation quality via `mt_eval.py`:
   - Gemma 4 E2B in place of E4B.
   - Maya `--capacity 512`.
   - Maya depth fp16 vs bf16.
   - fp8/int8 weight-only quantisation of the Maya backbone. The engine uses Triton fused kernels in `research/maya2-native/serve/`, so this is real work.
   - Fallback: Veena (2.6 GB) if Maya cannot shrink.
4. GTA V Enhanced live test with subtitles off:
   - Use `audio_io.game_processes()` to find the PID, run `engine.py --pid <PID> --mode gpu`.
   - Run `game_bench.py <PID>` for FPS and 1 % lows, with and without dubbing.
5. English dialogue reduction:
   - Session ducking via pycaw (already installed) while a dub line plays.
   - Research low-latency vocal separation only afterwards.
6. Soak test 2 h with cache disabled. Then UI, then packaging.

## 8. Rules the user set (non-negotiable)

- Professional film/anime-dub Hindi quality; no pitch-shifted fake character variety; no robotic voices accepted for speed.
- Everything free. No paid APIs, no billing activation, no abuse of free tiers, and never call a limited quota "unlimited".
  The Google keys are dead. Do not retry them.
- Never fake progress or measurements. Never present hardcoded or prerecorded dialogue as live translation.
  Unit tests alone don't prove the app works.
- Don't claim GTA VI compatibility until it is actually tested.
- Keep `HANDOVER.md` updated with features, decisions, files, technologies, benchmarks, failures, problems and next steps.
- Ask the user only when necessary. Destructive actions (deleting data, system settings) need their explicit OK.

---

## 9. Prompt for Codex (copy everything in the box)

```text
You are continuing development of AnyDub G-1 ("Any Game. Your Language.", developer TECH GPT), powered by
the LiveDub Engine: a Windows app that live-dubs English PC game dialogue into natural, film-quality Hindi
with a distinct, persistent voice per character, at very low latency, with zero paid services.

Project: G:\AnyDub G1\GameDubAI2 (git repo). Before doing anything, read in full:
  1. CODEX_HANDOFF.md  (exact state when the previous agent stopped, and why)
  2. HANDOVER.md       (architecture, evidence tables, measurements)
Do not restart from scratch. Preserve working components. Every number you report must come from a file you
write under evidence/ (never edit old evidence directories; create new ones).

Hardware: RTX 5060 Ti 16 GB (Blackwell), i3-10105F 4-core, 16 GB RAM, Windows 11. The game shares the GPU.

Current state (verify with git status):
- Last commit 03cfa74. Uncommitted, on disk, NOT yet verified: engine.py --mode gpu (Gemma 4 E4B translator
  via llama.cpp + Maya 2 Native voice via maya_voice.py), characters.py per-engine voice palette and pitch fix
  (<150 Hz male, >162 Hz female), speculative identity+translation during end-of-line silence, 60 ms prebuffer.
- First verified GPU run (evidence/clean-gpu-1): 7/7 lines, end-of-English to first-Hindi p50 1.19 s, but the
  female speaker got a male voice (fixed, unverified) and dubbing used ~13.7 GB VRAM.
- G: drive is FULL (~2 GB free). assets/svara was moved to C:\Users\MSI\AnyDub-parked-models\svara (rejected
  model; not needed). assets/mt-llm/gemma-4-E2B-it-Q4_K_M.gguf is a PARTIAL download (resume with curl -C -).

Step 1 - Safety. Run `git status`, then commit the uncommitted work as a checkpoint (message: "Unverified GPU
mode integration checkpoint"). Check free space on G:. If under ~10 GB, stop and ask the user what may be
moved or deleted; never delete user data or game files yourself.

Step 2 - Verify the integration on fixtures. Use .venv for the engine. Maya runs from .venv-gpu automatically
via maya_voice.py; it requires MAYA3_LOW_RAM=1 and the local patch already in research/maya2-native.
  .venv\Scripts\python.exe engine.py --wav fixtures/clean.wav --game clean-gpu --mode gpu --sink device
      --state runs/gpu-state-3 --output evidence/clean-gpu-3 --save-audio
  .venv\Scripts\python.exe benchmark.py report evidence/clean-gpu-3 --reference fixtures/clean.json
Startup takes ~4-5 min (Maya ~200-260 s). Run long commands in the background and sample nvidia-smi every 3 s
into a file in the same evidence dir. Confirm: the Microsoft Zira lines get a FEMALE voice from maya_voice.FEMALE;
trace has "speculation" events with reused=true; no failures or underruns; report the post_end_ms p50/p95 and
a per-stage breakdown (recognized -> identified -> translated -> first_tts_chunk -> completed). Then run the
effects and rapid fixtures the same way. Fix any bug you find, re-run, and commit with the evidence.

Step 3 - VRAM budget (the main blocker). Target: total dubbing footprint <= 6-7 GB so a 1080p game still fits.
Measure each option separately (VRAM via nvidia-smi, latency, and for MT the quality on mt_eval.py):
  a) Gemma 4 E2B instead of E4B (finish the download first). Use
     LIVEDUB_LLAMA_ARGS="-ot per_layer_token_embd=CPU" and try --load-mode none. Compare translations line by
     line with evidence/mt-eval-gemma4-e4b-asr and the human references in mt_eval.py. Do not accept a quality drop silently.
  b) Maya --capacity 512 and depth dtype options (maya3.server flags).
  c) Weight-only fp8/int8 quantisation of the Maya backbone (careful: serve/fast_backbone.py uses Triton
     fused kernels and CUDA graphs). Verify audio stays correct by listening artefacts + duration sanity + ASR
     round-trip, not just "it runs".
  d) If Maya cannot fit, keep Veena (2.6 GB, veena.py) as the fallback voice and say so plainly.
Important Windows fact: every CUDA allocation also consumes system commit (RAM + pagefile) about 1:1; check
commit headroom (Win32_OperatingSystem FreeVirtualMemory) when you see cudaMalloc "out of memory".

Step 4 - Real game test. Only GTA V Enhanced is fully installed (G:\SteamLibrary). Ask the user to launch it
normally through Steam with subtitles OFF (no loader or anti-cheat changes, no downloads). Then:
  find the PID with audio_io.game_processes(), run engine.py --pid <PID> --mode gpu, and run
  game_bench.py <PID> evidence/<dir> --seconds 120 with and without dubbing. Report mean FPS, 1% lows, p99
  frame time, VRAM, end-to-end latency, missed or duplicated lines, wrong-voice assignments. Never claim
  GTA VI compatibility.

Step 5 - Then, in order: English dialogue reduction (start with per-session ducking via pycaw while a dub line
plays; research low-latency vocal separation separately), backlog policy for rapid dialogue (time-stretch
<= 1.15x without pitch change, or drop stale lines with a trace event), a 2-hour soak with cache disabled,
then the premium Windows UI, then packaging. Do not prioritise UI over the engine.

Rules (non-negotiable): professional Hindi dub quality, no pitch-shift fake voices; everything free (no paid
APIs, no billing, never call a limited quota unlimited; the Google keys are dead, do not retry); appropriately
licensed models only; never fabricate measurements or present prerecorded/hardcoded dialogue as live; unit
tests alone do not prove the app works; ask the user before destructive actions or system-setting changes;
do not touch the user's other project in <another local project> or its running processes.

Keep HANDOVER.md current after every milestone (features, decisions, files changed, technologies tried,
real benchmark results, successes and failures, remaining problems, next priorities) and commit with evidence.
The user wants concise progress updates and honest status.
```
