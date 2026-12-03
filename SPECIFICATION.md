# MASTER DEVELOPMENT DIRECTIVE
# GAME DUB AI 2.0 — UNIVERSAL REAL-TIME HINDI DUBBING ENGINE

## 1. Your role and mission

You are the lead AI architect, senior software engineer, audio processing specialist, machine learning researcher, and performance engineer responsible for developing GAME DUB AI 2.0.

You have permission to research, experiment, develop, benchmark, debug, redesign, and optimize the entire application.

This is not an ordinary AI coding demonstration. We are building a genuinely usable, production-quality Windows application that could change how Indian gamers experience English-language video games.

Our ultimate mission is to make any supported English-language PC game sound as though it has received an official, professionally produced Hindi dub.

The application must be completely free to use in its supported free operating modes.

Do not simply build another subtitle translator, basic text-to-speech application, or experimental UI.

We already attempted that approach, and it failed to meet our expectations.

This time, we need a fundamentally better technology.

## 2. The final user experience

Imagine the following scenario:

1. The user launches GAME DUB AI.
2. The user launches any supported PC game.
3. The application automatically detects the game.
4. The user clicks Start Live Dubbing.
5. The game begins speaking Hindi through our dubbing engine.
6. Every character has their own distinct, natural, consistent Hindi voice.
7. Background music, gunfire, environmental sounds, footsteps, vehicles, and other game audio remain audible.
8. English dialogue is reduced or removed wherever technically possible.
9. The entire experience feels like an official Hindi localization.

No mandatory subtitle activation.

No manually selecting every character's voice.

No repeatedly clicking buttons.

No manually translating dialogue.

No mandatory modifications to the game's files.

No complicated technical setup for the average user.

The system should do everything automatically wherever possible.

## 3. Non-negotiable requirements

The application must prioritize:

- Continuous real-time English-to-Hindi speech translation.
- Automatic game audio capture.
- Automatic dialogue detection without subtitles.
- Persistent speaker identification.
- Unique and distinguishable character voices.
- Appropriate masculine and feminine voice assignment.
- Automatic detection of previously unknown speakers.
- Professional cinematic speech quality.
- Emotional and context-aware delivery.
- Modern conversational Hindi.
- Extremely low perceived latency.
- Continuous dialogue playback without arbitrary interruptions.
- Minimal gaming performance impact.
- Free operation without mandatory paid APIs or subscriptions.
- A polished, production-ready Windows application.

Do not sacrifice voice quality merely to claim faster performance.

Do not sacrifice complete translation merely to report lower latency.

Do not pretend that a feature works when it only succeeds in a controlled demonstration.

## 4. Professional Hindi dubbing quality — highest priority

This is one of the most important requirements of the entire project.

The generated voices must resemble professionally dubbed Hindi movies, television series, animated films, and anime.

They must NOT sound like:

- Google Translate's ordinary reading voice.
- An emotionless robotic assistant.
- A generic AI narrator.
- A monotonous text-to-speech engine.
- Multiple characters using the same voice with slightly modified pitch.
- A person mechanically reading translated subtitles.
- An artificial voice with unnatural pauses between words.

Every character must feel alive.

The system should reproduce natural breathing, conversational rhythm, sentence emphasis, appropriate pauses, vocal energy, emotional expression, and variations in delivery wherever supported.

A character who is angry must sound genuinely angry.

A character who is frightened must sound frightened.

A character who is whispering should not suddenly start speaking in a loud narration voice.

A character delivering an emotional scene must not sound like someone reading instructions.

Comedy, sarcasm, tension, excitement, sadness, urgency, aggression, confidence, and ordinary conversation should sound convincing.

The voice should feel performed, not generated.

Investigate expressive speech synthesis, multilingual speech-to-speech translation, prosody transfer, emotion-conditioned synthesis, streaming neural audio generation, and other relevant technologies.

Use professionally sounding synthetic voices with appropriate usage rights. Do not depend on unauthorized cloning of identifiable voice actors.

Do not choose a voice engine solely because it has Hindi support. Conduct real listening comparisons.

If an engine sounds robotic, reject it as the primary solution.

## 5. Dynamic character identity system

Develop a persistent Character Identity Engine.

For example, consider GTA VI:

- Jason receives a distinct, natural male Hindi voice.
- Lucia receives a distinct, natural female Hindi voice.
- An unfamiliar NPC receives a different voice.
- Another unfamiliar character receives another appropriate voice.
- When Jason speaks again, his original assigned Hindi voice is restored automatically.
- When Lucia returns after a long period, her voice remains consistent.

The system should not require prior knowledge of the game's cast.

Research and implement appropriate techniques involving:

- Online speaker diarization.
- Speaker embeddings and acoustic fingerprints.
- Speaker verification.
- Dynamic speaker clustering.
- Persistent identity memory.
- Speaker-change detection.
- Voice similarity matching.
- Confidence-based voice assignment.
- Overlapping speaker detection.
- Optional game-specific character profiles.

Create a sufficiently diverse voice pool so that important characters do not sound identical.

Do not treat pitch shifting as a complete solution to character diversity.

If speaker identity or voice characteristics are uncertain, use a stable fallback instead of constantly switching voices.

Allow users to correct a voice assignment if necessary, but automatic operation must remain the default.

Character assignments should persist across gameplay sessions when confidently identified.

## 6. Translation must sound like modern Indian Hindi

The translation engine must understand the meaning, situation, relationship between characters, and emotional context.

Avoid overly formal, Sanskrit-heavy, textbook Hindi.

Use natural contemporary Hindi with appropriate English words where Indian speakers commonly use them.

Examples:

English: "Get in the car!"

Desired Hindi: "जल्दी गाड़ी में बैठ!"

English: "Trust me, I've got a plan."

Desired Hindi: "भरोसा रख, मेरे पास एक प्लान है।"

English: "What the hell are you doing?"

Desired Hindi: "अबे, ये क्या कर रहा है तू?"

English: "We need to get out of here."

Desired Hindi: "हमें यहाँ से निकलना पड़ेगा।"

English: "I'm not leaving you behind."

Desired Hindi: "मैं तुम्हें यहाँ छोड़कर नहीं जाने वाला।"

These are examples, not fixed translation rules.

Adapt vocabulary, gender agreement, politeness, slang, and sentence structure to each character and situation.

Do not add unnecessary slang, swear words, filler, explanations, or invented information.

Preserve character names, story details, numbers, mission instructions, threats, humor, and other important information.

Translation should feel written by an experienced Hindi dubbing scriptwriter.

## 7. Research before committing to a technology

Do not blindly select the first available speech recognition, translation, or TTS model.

Conduct extensive research into currently available technologies, including:

- Streaming automatic speech recognition.
- Direct speech-to-speech translation.
- Simultaneous machine translation.
- Incremental translation.
- Streaming text-to-speech.
- Expressive multilingual voice synthesis.
- Hindi-specialized speech generation.
- Real-time source separation.
- Speaker diarization and speaker recognition.
- Neural audio codecs.
- GPU-accelerated audio inference.
- Low-latency Windows audio processing.
- Free inference providers and their actual limitations.

Investigate official documentation, research papers, open-source repositories, model cards, licensing terms, benchmarks, and recent technical developments.

Verify that every proposed technology actually exists and supports the required use case.

Compare competing approaches using real Hindi audio samples.

Do not assume that an advertised inference benchmark represents complete end-to-end dubbing latency.

Develop small working experiments before committing to the final architecture.

If existing technology cannot meet the requirements individually, investigate combining or extending technologies.

You are encouraged to invent a better processing architecture, but do not claim to have invented a new model or breakthrough unless the implementation and evidence support it.

## 8. Build a parallel real-time dubbing architecture

The traditional pipeline is:

Record complete sentence → Transcribe → Translate → Generate speech → Play.

This creates unacceptable waiting time.

Research an alternative architecture in which stages operate continuously and overlap whenever possible.

The proposed architecture should investigate:

Game audio capture
→ Streaming dialogue extraction
→ Continuous speech recognition
→ Parallel speaker identification
→ Context-aware incremental translation
→ Streaming expressive voice generation
→ Intelligent playback scheduling
→ Real-time audio mixing

Develop an internal system provisionally named the LiveDub Engine.

The LiveDub Engine should investigate:

- Streaming audio chunks.
- Stable partial transcription.
- Incremental semantic commitments.
- Parallel processing queues.
- Asynchronous model execution.
- Persistent warmed-up model sessions.
- Low-overhead audio buffers.
- Continuous TTS streaming.
- Context-aware dialogue caching.
- Intelligent prediction of phrase boundaries.
- Adaptive playback pacing.

Do not play speculative translations before sufficient context is available to establish their meaning.

Incorrect predictions must never become irreversible spoken misinformation.

The objective is to begin generating Hindi speech as early as safely possible instead of unnecessarily waiting for the entire English sentence.

## 9. Latency — pursue the lowest physically achievable result

Our desired experience is effectively instantaneous dubbing.

The aspirational target is 0–10 milliseconds wherever physically and technically possible.

However, distinguish between audio processing latency, model inference latency, first-audio latency, and full semantic translation latency.

A previously unheard English sentence cannot always be correctly translated within 10 milliseconds because the required information may not have been spoken yet.

Do not hide this limitation.

Instead, optimize aggressively.

Initial engineering targets, subject to benchmarking:

- Audio processing overhead: approximately 10–20 ms where supported.
- Cached dialogue playback: 10–50 ms.
- Short, favorable unseen dialogue: below one second.
- Ordinary unseen dialogue: aim for approximately one to two seconds or better.
- Long and complicated sentences: minimize delay without losing meaning.

These are targets, not permission to fabricate performance results.

Measure:

- Time from source speech onset to first meaningful Hindi speech.
- Time from source speech end to Hindi playback start.
- End-to-end completion delay.
- Median latency.
- P95 and P99 latency.
- Translation queue backlog.
- TTS real-time factor.
- Dropped and interrupted dialogue.
- Audio underruns.
- Gameplay performance impact.

Report actual measurements.

If the system achieves a better result, prove it with timestamped recordings and reproducible tests.

## 10. Audio capture and game compatibility

Target Windows 11 initially.

Investigate Windows WASAPI process loopback capture and other supported Windows audio APIs.

The application should capture the selected game's audio without requiring subtitles.

Prevent the dubbing output from being captured again and recursively translated.

Research separate dialogue channels, multichannel audio, center-channel extraction, source separation, voice isolation, and intelligent audio ducking.

Preserve original:

- Music.
- Gunfire.
- Explosions.
- Footsteps.
- Vehicle sounds.
- Environmental ambience.
- Other gameplay effects.

Where a game exposes separate audio channels or officially supported modding interfaces, use them as optional enhancements.

Where only a mixed audio stream is available, investigate the best practical separation method.

Do not claim perfect English voice removal when the source separation quality cannot support it.

Avoid unauthorized game process injection, anti-cheat bypasses, or modifications that could risk user accounts.

The baseline application should work externally through supported audio interfaces.

## 11. Everything must be free

The application must not depend on mandatory paid inference services.

My preference is to avoid heavy local language and voice models because our previous local implementation suffered from excessive latency and poor quality.

Prioritize research into:

- Legitimate free cloud inference.
- Free streaming speech services.
- Free multilingual translation services.
- Free expressive voice-generation services.
- Open-weight models with suitable licenses.
- Efficient lightweight inference.
- Hybrid processing strategies.

Verify actual free quotas, account requirements, permitted usage, concurrency limits, and whether credit cards are required.

Never abuse free-tier services, rotate accounts to evade limits, or depend on unauthorized API access.

Never automatically purchase credits or activate paid billing.

Cloud providers may have finite free quotas. Do not describe a limited free tier as unlimited.

If genuinely unlimited, completely free, cloud-only inference is unavailable, clearly explain the blocker.

A lightweight local or hybrid alternative may be researched and benchmarked, but must not silently become the default if it produces the same problems as our previous implementation.

The application must clearly distinguish between free cloud operation, any optional local fallback, and cached operation.

## 12. Target hardware

Develop and benchmark for my actual PC configuration:

- GPU: NVIDIA GeForce RTX 5060 Ti 16GB.
- CPU: Intel Core i3-10105F.
- RAM: 16GB.
- Operating system: Windows 11.
- Internet connection: approximately 70 Mbps.
- Gaming resolution: 1920×1080.

Remember that the GPU is also running the game.

Do not design an inference pipeline that consumes all available VRAM and makes the game unplayable.

Investigate efficient CPU/GPU scheduling, quantization, hardware acceleration, adaptive resource limits, memory reuse, model warm-up, and optimized native audio processing.

Benchmark actual FPS, 1% lows, RAM usage, VRAM usage, CPU utilization, and frame-time stability while gaming.

Create an adaptive performance mode that prioritizes smooth gameplay.

## 13. Do not repeat the previous application's failures

Our previous implementation suffered from:

- Dependency on game subtitles.
- Missing words and sentences.
- Excessive translation delays.
- Robotic Hindi speech.
- Incorrect male and female voice assignments.
- Characters sounding identical.
- Dialogue stopping after only one or two words.
- New dialogue interrupting unfinished dialogue.
- Multiple voices getting mixed together.
- Poor real-game reliability.

Treat these failures as explicit regression tests.

Implement reliable dialogue lifecycle management.

Every detected utterance should have a traceable identity, timestamps, assigned speaker, translation state, synthesis state, playback state, and completion status.

New speech must not arbitrarily cancel valid unfinished speech.

Handle overlapping dialogue intelligently rather than endlessly accumulating a delayed queue.

Prevent duplicate playback.

Never silently drop important dialogue to improve latency statistics.

If the system misses, truncates, or misidentifies dialogue, record the failure so that it can be investigated.

## 14. Cinematic audio integration

The generated Hindi dialogue should sound as though it belongs inside the game world.

Research appropriate:

- Loudness normalization.
- Dynamic range.
- Audio positioning.
- Stereo or spatial placement.
- Distance-dependent volume.
- Environmental reverb.
- Radio and telephone effects.
- Dialogue ducking.
- Smooth transitions.
- Anti-clipping protection.

A character speaking through a radio should not necessarily sound like a clean studio narrator.

A character far away should not always sound as though they are speaking directly into the player's ear.

Where environmental characteristics cannot be reliably recovered, prefer clean and convincing audio over incorrect artificial effects.

The overall result should resemble a professionally mixed Hindi dub.

## 15. Application design

Create a premium, clean, intuitive Windows desktop application.

Avoid generic AI-generated UI design, excessive gradients, unnecessary glassmorphism, glowing borders, and complicated dashboards.

The primary interface should include:

- Automatic game detection.
- Selected game name.
- Start/Stop Live Dubbing.
- Target language selection.
- Dubbing quality settings.
- Performance mode.
- Original dialogue volume.
- Hindi dialogue volume.
- Automatic character voice management.
- Live dubbing status.
- Actual measured latency.
- Resource usage.
- Advanced diagnostics.
- Free-provider usage and remaining quotas where available.

The application should be usable by someone with no technical knowledge.

Technical complexity should remain behind the interface.

Build an installer and a portable version when the engine is ready.

## 16. Testing and quality assurance

Unit tests alone are not acceptable evidence of success.

Create an automated audio replay and benchmark harness using lawful test recordings with known transcripts and speaker labels.

Test:

- Male and female conversations.
- Multiple male speakers.
- Multiple female speakers.
- Rapid speaker changes.
- Unknown speakers.
- Long conversations.
- Emotional scenes.
- Whispering and shouting.
- Different English accents.
- Gunfire and explosions.
- Background music.
- Overlapping dialogue.
- Internet interruptions.
- Free-provider quota exhaustion.
- GPU resource contention.
- Long continuous gameplay sessions.

Then conduct real gameplay testing using legally available games.

Candidate test games include GTA V, Red Dead Redemption 2, Cyberpunk 2077, God of War, and other available story-driven titles.

Do not download or purchase games without permission.

If a particular game is unavailable, use an appropriate available alternative.

Conduct blind listening comparisons between candidate Hindi voice engines using human Hindi speakers wherever possible.

Evaluate naturalness, emotional delivery, pronunciation, character consistency, translation accuracy, and perceived delay.

Aim for:

- No arbitrary dialogue cancellation.
- No mandatory subtitles.
- High dialogue detection coverage on labeled test audio.
- Consistent speaker assignments.
- No synthetic demo shortcuts.
- No mandatory paid inference.
- At least two hours of continuous stability testing.
- Acceptable gaming performance.
- Natural, expressive Hindi voices.

Define numerical quality thresholds based on baseline measurements and document any unmet targets.

Do not label the application production-ready until its critical quality gates have genuinely passed.

## 17. Future GTA VI support

GTA VI is a major future use case for this project.

However, the system must not rely on GTA VI-specific files or a prewritten GTA VI dialogue database.

Build a general-purpose dubbing engine that can be adapted to future games.

When the PC version becomes available to us, we should be able to evaluate its compatibility through the same audio capture and dubbing architecture.

Do not claim verified GTA VI PC compatibility before actual testing.

## 18. Development workflow and autonomy

Start by inspecting the current development environment and available tools.

If the previous GAME DUB AI project exists, inspect it to understand its failures and identify reusable components.

Do not blindly continue its flawed architecture.

Preserve the previous version and create a separate workspace or development branch for the new implementation.

Proceed through these phases:

PHASE 1 — Deep technical research and architecture comparison.

PHASE 2 — Experimental speech recognition, translation, and cinematic Hindi voice prototypes.

PHASE 3 — Benchmark competing technologies and select the best architecture.

PHASE 4 — Build the continuous LiveDub Engine.

PHASE 5 — Implement speaker identification and persistent character voices.

PHASE 6 — Implement audio separation, playback scheduling, and cinematic mixing.

PHASE 7 — Optimize latency and gaming resource usage.

PHASE 8 — Develop the production-quality Windows application.

PHASE 9 — Real-game testing, listening tests, regression testing, and failure correction.

PHASE 10 — Package, document, and prepare the application for release.

Use parallel experiments wherever beneficial.

Maintain development documentation, technical decisions, benchmark results, known limitations, and reproducible testing instructions.

Do not stop after producing a research document or project plan.

Perform actual implementation and experiments using the available development tools.

Continue autonomously through reasonable engineering decisions.

Only request user intervention when genuinely necessary, such as credentials, restricted permissions, unavailable hardware, or access to a specific game.

Never overwrite unrelated user files or make destructive system changes without authorization.

## 19. Absolute honesty and evidence requirements

Never fabricate:

- Working features.
- Benchmark numbers.
- Successful tests.
- Supported languages.
- Game compatibility.
- Audio quality.
- Latency measurements.
- Free API availability.
- Production readiness.

Never use prerecorded dialogue disguised as live translation.

Never hardcode a successful demonstration to hide an unreliable general-purpose engine.

Clearly distinguish experimental features from proven features.

When reporting progress, include what was implemented, what was tested, what failed, measured performance, and remaining blockers.

A beautiful interface is not evidence that the dubbing engine works.

A successful automated test is not evidence of professional dubbing quality.

## 20. Begin development immediately

Your first priority is NOT designing the interface.

Your first priority is proving that we can generate genuinely expressive, natural, cinematic Hindi dialogue with distinct character voices while maintaining practical real-time performance and free operation.

Build and test the hardest components first.

Find the best technically achievable combination of voice quality, latency, reliability, and cost.

If the existing approach cannot satisfy the requirements, redesign it.

Our ultimate goal is to let Indian gamers experience English-language stories in Hindi without feeling that they are listening to an artificial translator.

The result should feel like an official Hindi-dubbed game.

Project name: GAME DUB AI 2.0.

Engine name: LiveDub Engine.

Development priority: Professional cinematic quality, real-time performance, reliability, and free accessibility.

Begin now. Research, experiment, implement, benchmark, and improve. Do not merely respond with a theoretical plan.

## 21. Accelerated development directive (user, 2026-11-29)

All earlier requirements stay unchanged. Speed comes from better engineering, never from lower quality.
- Never sacrifice: professional film/anime Hindi dubbing, natural expressive voices, unique persistent character
  voices, modern conversational Hindi, translation accuracy, very low latency, continuous reliable playback,
  smooth gaming, automatic capture without subtitles, free operation, premium UI, production reliability.
- Preserve existing progress (capture, translation, early finalization, playback, regression tests). Replace a
  component only when measurements prove it necessary.
- Workstreams: (1) recognition and dialogue extraction under music, noise, explosions and overlap; (2) cinematic
  Hindi speech (Maya first, alternatives compared, lower first-audio time without quality loss); (3) character
  intelligence (diarization, verification, persistence, emotion, unique voices); (4) performance engineering (GPU
  memory, CPU, scheduling, init, buffers, throughput, gaming performance); (5) desktop app and installer on a
  stable engine interface; (6) QA (regression, real-game replay fixtures, latency instrumentation, resource
  monitoring, release validation). The lead architect integrates. Use separate branches or worktrees. Never run
  several heavy GPU experiments at once on this PC.
- Build a reusable real-game audio dataset once: dialogue-heavy cutscenes, music, multiple characters, rapid
  exchanges, ambience, gunfire, radio, emotional scenes, long sentences, overlap. Keep an unseen validation split.
  Replay never replaces final live gameplay tests.
- Close the gap between fixture latency (~0.66 s) and live GTA V (~6 s, 1 line). Instrument capture, detection,
  recognition, speaker id, translation, voice generation, playback scheduling and contention. Measure from
  speech onset and from speech end. Fix the largest measured bottleneck first.
- Keep the approved voice engine where possible and optimize its execution first: streaming, warm-up, persistent
  sessions, reusable conditioning, cached embeddings, efficient GPU execution, quality-preserving quantization,
  memory reuse, semantic clause segmentation, overlapping translation and synthesis, less CPU overhead, shared
  scheduling. Compare every optimization with the original voice quality and reject robotic speech, unnatural
  pauses, mispronunciation, lost emotion or weaker character consistency.
- Resource budgets, scheduling, backpressure and memory monitoring for the target PC. Check disk before
  downloads. Neither a hardware upgrade nor a paid cloud provider may be the default solution. Do not repeat the
  shadow-recognizer design without solving its CPU cost.
- Maintain TECH_REGISTRY.md (licence and cost, Hindi support, expressiveness, first-audio latency, RTF, VRAM and
  RAM, game-load results, reasons). Don't revisit rejected technologies without new evidence. Time-box
  experiments.
- Develop the app in parallel. Clearly separate mockups and fixtures from working engine integration.
- Keep evaluating legitimate free cloud options (no demos, no unauthorized endpoints, verify quotas cover continuous
  play). Prefer a free cloud option only if it is equivalent in cinematic quality and lighter on local hardware.
  Never enable billing.
- After each significant change: regression tests; compare recognition, translation, speaker consistency,
  latency, gaps and dropped dialogue, CPU/GPU use and voice quality. Never silently discard delayed dialogue.
  Test long conversations and continuous play. Release requires real gameplay, cinematic listening, stability,
  installer and performance verification. Don't shrink scope or move essential features to a later version.
- Work autonomously and keep reports short. Involve the user only for voice approval, game access or essential
  permissions. Keep HANDOVER.md and git checkpoints current. Never promise a date without evidence.

## 22. Credit-efficient development system (user, 2026-12-02)

Efficiency tooling must never reduce reasoning depth, research, code or architecture quality, completeness,
performance, security, reliability, UI quality, features, testing, debugging accuracy or requirements. Serena
handles semantic navigation; Context Mode is opt-in per call for large outputs and never hides errors or
requirements; ccusage monitors usage. Additional optimization extensions (Ponytail, Caveman, Headroom, RTK and
similar) are not installed without evidence of benefit. Every configuration change stays reversible.
