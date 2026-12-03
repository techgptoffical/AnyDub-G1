# AnyDub G-1 on Windows

## Development preview

The Windows installer and portable package include the desktop application and the x64 game
audio helper. On first setup the app downloads the pinned offline preview models. Future
preview sessions run locally. Cinematic Maya and Gemma require the separate GPU runtime and
weights. The CPU preview is available to test the workflow and devices while the cinematic
configuration is being validated.

### Prerequisites

- 64-bit Windows 11.
- Python 3.11 for Windows with Tcl/Tk, or uv for a managed Python 3.11 environment.
  [Python downloads](https://www.python.org/downloads/windows/) · [uv installation](https://docs.astral.sh/uv/getting-started/installation/)
- The x64 .NET 10 Runtime for the bundled game audio helper. Building the helper from source
  requires the .NET 10 SDK. [Microsoft .NET 10 downloads](https://dotnet.microsoft.com/en-us/download/dotnet/10.0)
- eSpeak NG on PATH for the offline CPU preview. [eSpeak NG releases](https://github.com/espeak-ng/espeak-ng/releases)

### Install and start

1. Open `AnyDub-G1-Setup.exe` and choose an installation folder, or extract the portable zip
   into a writable folder. The preview installer is unsigned.
2. Run **Set up offline preview** from the installed Start menu folder, or open **Setup AnyDub.cmd**
   in the extracted folder. Wait for the local runtime and model checks to finish.
3. Start a supported game with its English audio enabled. Open **AnyDub G-1**, select the game,
   choose an available mode and click **Start live dubbing**. **Replay a WAV** exercises the same
   pipeline with a recording. **Diagnostics** shows setup and memory status.

The installed Start menu launcher writes character memory and session logs to
`%LOCALAPPDATA%\AnyDub G-1\Data`. A portable launch stores them in its own directory. Setup models
live under `assets` next to the app. These downloads and the local Python environment can be
reused on an update. Uninstall removes the files shipped by the installer and preserves user
session data. Downloaded models and the local environment can remain in the installation folder.

### Cinematic configuration

The current cinematic configuration requires a CUDA-enabled `llama-server.exe`, the Gemma 4 E4B
Q4_K_M model in `assets\mt-llm`, the patched Maya GPU environment in `.venv-gpu`, and the Maya
and Mimi weights in `assets\hf`. An existing AnyDub development installation can launch the
same desktop directly. Diagnostics lists components absent from the chosen installation.

To reuse the existing offline GPU installation on this PC, run this from the extracted or
installed folder after setting up the preview:

```powershell
& '.\Setup AnyDub.cmd' --skip-models --cinematic-from 'G:\AnyDub G1\GameDubAI2'
```

Setup checks the selected installation and records its path in a local configuration file. Moving
the GPU installation requires rerunning that command with its new location. The installer still
requires an existing cinematic GPU environment for this path. Fresh GPU provisioning, loaded
gameplay performance, and native Hindi listening approval remain release work.

### Build from source

```powershell
py -3.11 build_windows.py runs\windows-build-new
```

The default build uses NSIS 3 to produce the per-user installer. `--compiler` accepts a portable
`makensis.exe`. `--portable-only` produces the zip without NSIS. Both builds stage a fresh directory and omit model weights,
credentials, cached dialogue and gameplay recordings. [NSIS download](https://nsis.sourceforge.io/Download)
