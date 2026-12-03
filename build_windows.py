"""Build the Windows installer candidate and a relocatable source package."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parent
CAPTURE = Path("capture/bin/Release/net10.0-windows")
FILES = (
    "audio_io.py", "characters.py", "desktop.py", "desktop_settings.py", "dub_mt.py", "ducker.py", "engine.py",
    "fetch_models.py", "int8_linear.py", "language.py", "maya_host.py", "maya_voice.py", "model-hashes.json",
    "player.py", "readiness.py", "setup_windows.py", "speech_activity.py", "stereo_focus.py", "text_norm.py",
    "veena.py", "voices.py", "windows_metrics.py", "requirements-windows.txt", "Setup AnyDub.cmd", "Start AnyDub.cmd",
    "INSTALL.md", "capture/Program.cs", "capture/LiveDub.Capture.csproj",
)
CAPTURE_FILES = (
    "LiveDub.Capture.exe", "LiveDub.Capture.dll", "LiveDub.Capture.deps.json",
    "LiveDub.Capture.runtimeconfig.json",
)


def nsis_compiler():
    command = shutil.which("makensis")
    if command:
        return Path(command)
    for variable, directory in (("LOCALAPPDATA", "Programs/NSIS"),
                                ("ProgramFiles(x86)", "NSIS"), ("ProgramFiles", "NSIS")):
        if os.environ.get(variable):
            candidate = Path(os.environ[variable]) / directory / "makensis.exe"
            if candidate.is_file():
                return candidate
    raise RuntimeError("Install NSIS 3 or pass --compiler with the path to makensis.exe.")


def build(output, *, portable_only, compiler=None, test_install_id=None):
    if output.exists():
        raise FileExistsError("Choose a fresh output directory.")
    compiler = None if portable_only else compiler or nsis_compiler()
    subprocess.run(["dotnet", "build", "capture/LiveDub.Capture.csproj", "-c", "Release", "--nologo"],
                   check=True, cwd=ROOT)
    payload = output/"AnyDub G-1"
    payload.mkdir(parents=True, exist_ok=False)
    staged_paths = (*map(Path,FILES), *(CAPTURE/name for name in CAPTURE_FILES))
    for relative in staged_paths:
        target = payload/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/relative,target)
    portable = shutil.make_archive(str(output/"AnyDub-G1-Portable"), "zip", root_dir=output, base_dir=payload.name)
    print(portable, flush=True)
    if compiler:
        listing = output/"uninstall-files.nsh"
        parents = {parent for relative in staged_paths for parent in relative.parents if parent != Path(".")}
        remove_files = [f'  Delete "$INSTDIR\\{relative}"' for relative in staged_paths]
        remove_dirs = [f'  RMDir "$INSTDIR\\{relative}"'
                       for relative in sorted(parents, key=lambda p: (-len(p.parts), str(p)))]
        listing.write_text("\n".join(remove_files+remove_dirs)+"\n", encoding="utf-8")
        exe = output.resolve()/"AnyDub-G1-Setup.exe"
        args = [compiler, "/V2", "/WX", f"/DPAYLOAD_DIR={payload.resolve()}",
                f"/DOUTPUT_EXE={exe}", f"/DUNINSTALL_FILES={listing.resolve()}"]
        if test_install_id:
            args.append(f"/DINSTALL_ID={test_install_id}")
        subprocess.run([*args, ROOT/"installer/AnyDub.nsi"], check=True, cwd=ROOT)
        print(exe, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--portable-only", action="store_true")
    cli.add_argument("--compiler", type=Path)
    cli.add_argument("--test-install-id", help="Use an isolated per-user installer ID for test installations")
    args = cli.parse_args()
    build(args.output, portable_only=args.portable_only, compiler=args.compiler, test_install_id=args.test_install_id)
