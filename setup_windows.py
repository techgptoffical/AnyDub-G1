"""Install or verify the Windows desktop runtime without editing global configuration."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv/Scripts/python.exe"
HELPER = ROOT / "capture/bin/Release/net10.0-windows/LiveDub.Capture.exe"


def run(*args):
    return subprocess.run(args, cwd=ROOT, check=True)


def check_runtime():
    if not PYTHON.is_file():
        raise RuntimeError("Run Setup AnyDub.cmd to prepare the desktop Python environment.")
    run(PYTHON, "-c", "import desktop, tkinter, sounddevice, sherpa_onnx, ctranslate2, sentencepiece")
    if not HELPER.is_file():
        raise RuntimeError("The Windows audio capture helper is missing.")
    dotnet = shutil.which("dotnet")
    if not dotnet:
        raise RuntimeError("Install the x64 .NET 10 Runtime for Windows capture.")
    runtime = subprocess.check_output([dotnet, "--list-runtimes"], text=True)
    if not any(line.startswith("Microsoft.NETCore.App 10.") for line in runtime.splitlines()):
        raise RuntimeError("Install the x64 .NET 10 Runtime for Windows capture.")


def setup(skip_models):
    uv = shutil.which("uv")
    if not PYTHON.is_file():
        if uv:
            run(uv, "venv", "--python", sys.executable, ".venv")
        else:
            run(sys.executable, "-m", "venv", ".venv")
    requirements = ROOT / "requirements-windows.txt"
    if uv:
        run(uv, "pip", "install", "--python", PYTHON, "-r", requirements)
    else:
        run(PYTHON, "-m", "ensurepip", "--upgrade")
        run(PYTHON, "-m", "pip", "install", "--disable-pip-version-check", "-r", requirements)
    if not HELPER.is_file():
        dotnet = shutil.which("dotnet")
        if not dotnet:
            raise RuntimeError("Install the .NET 10 SDK to build the game audio capture helper.")
        run(dotnet, "build", "capture/LiveDub.Capture.csproj", "-c", "Release", "--nologo")
    if not skip_models:
        run(PYTHON, "fetch_models.py", "engine", "vad", "kokoro")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify installation without modifying it")
    parser.add_argument("--skip-models", action="store_true", help="Only prepare and verify the desktop runtime")
    parser.add_argument("--cinematic-from", type=Path, help="Reuse an existing AnyDub cinematic runtime")
    args = parser.parse_args()
    if (os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}
            or sys.maxsize <= 2**32 or sys.version_info[:2] != (3, 11)):
        raise SystemExit("Use 64-bit Windows with Python 3.11. See INSTALL.md.")
    try:
        if not args.check:
            setup(args.skip_models)
        check_runtime()
        if args.cinematic_from:
            source = args.cinematic_from.resolve()
            run(PYTHON, "-c", "import sys; from pathlib import Path; from readiness import missing_cinematic; "
                "root=Path(sys.argv[1]); missing=missing_cinematic(root, root/'.venv-gpu/Scripts/python.exe', "
                "root/'tools/llama-b12722/llama-server.exe'); "
                "print(', '.join(missing) if missing else 'Cinematic files found'); raise SystemExit(bool(missing))", source)
            if not args.check:
                with tempfile.NamedTemporaryFile(dir=ROOT, prefix="cinematic-runtime-", suffix=".tmp",
                                                 mode="w", encoding="utf-8", delete=False) as output:
                    temporary = Path(output.name)
                    json.dump({"root": str(source)},output, indent=2)
                    output.write("\n")
                try:
                    temporary.replace(ROOT/"cinematic-runtime.json")
                finally:
                    temporary.unlink(missing_ok=True)
        if not args.skip_models:
            run(PYTHON, "-c", "from readiness import missing_components; "
                "missing=missing_components('local', live=True); "
                "print(', '.join(missing) if missing else 'Offline CPU preview ready'); "
                "raise SystemExit(bool(missing))")
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Setup could not finish. {error}\nSee INSTALL.md for prerequisites.") from error
    print("Launch with Start AnyDub.cmd.")


if __name__ == "__main__":
    main()
