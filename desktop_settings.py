"""Local desktop preferences. The engine's character database stays separate."""
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile


def load(path):
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
        return settings if isinstance(settings,dict) else {}
    except (OSError, ValueError):
        return {}


def gain_percent(value):
    if isinstance(value,(int,float)) and math.isfinite(value) and 0 <= value <= 100:
        return float(value)
    return 85.0


def remembered_executables(values):
    if not isinstance(values,list):
        return []
    return list(dict.fromkeys(os.path.normcase(path) for path in values
                              if isinstance(path,str) and Path(path).is_absolute()))


def save(path, settings):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix="desktop-settings-",suffix=".tmp",
                                     mode="w",encoding="utf-8",delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(settings,stream,indent=2,ensure_ascii=False)
        stream.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def desktop_instance(data_root):
    """Prevent a second desktop from loading another model stack for the same profile."""
    kernel = ctypes.WinDLL("kernel32",use_last_error=True)
    create = kernel.CreateMutexW
    create.argtypes = (ctypes.c_void_p,wintypes.BOOL,wintypes.LPCWSTR)
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    close.restype = wintypes.BOOL
    profile = hashlib.sha256(os.path.normcase(str(data_root.resolve())).encode()).hexdigest()
    handle = create(None,False,f"Local\\AnyDubG1.{profile}")
    status = ctypes.get_last_error()
    if not handle:
        raise ctypes.WinError(status)
    try:
        yield status != 183  # ERROR_ALREADY_EXISTS
    finally:
        close(handle)
