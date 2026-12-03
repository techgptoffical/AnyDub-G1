@AGENTS.md

## Claude Code specifics

- Resume point: the last section of HANDOVER.md ("Overnight resume point" or later), then `git log`. Do not re-run finished experiments; check TECH_REGISTRY.md first.
- Navigation: use Serena (`find_symbol`, `get_symbols_overview`, `find_referencing_symbols`) before reading whole files; read full files whenever the edit needs them.
- Large outputs (benchmark traces, `summary.json`, test logs, research pages): use Context Mode `ctx_execute`/`ctx_batch`/`ctx_search` selectively. Never filter away errors, stack traces or requirements.
- Environments: `.venv` (engine, CPU stack), `.venv-gpu` (torch, Maya), `D:\AnyDub-G1-venvs\asr-gpu` (sherpa-onnx CUDA test). Write patch scripts to files rather than heredocs with `\n`. Use `PYTHONIOENCODING=utf-8` for Devanagari output.
- Disk: G: is nearly full. Put downloads and datasets on `D:\AnyDub-G1-data` and `D:\AnyDub-G1-models`; check free space first.
- Windows facts: CUDA allocations are charged to system commit (check free commit before GPU loads); the user's mixer muted the Python audio session once (the engine warns on `output_muted`); PresentMon needs elevation.
- One GPU experiment at a time on this PC; never run CPU-heavy jobs during latency measurements.
- Long runs: run them in the background and stop every spawned server (Maya, llama-server) on exit.
