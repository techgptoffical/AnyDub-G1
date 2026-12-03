"""Read inexpensive Windows commit and GPU memory counters without elevation."""
from collections import defaultdict
import ctypes
from ctypes import wintypes
import re


class PerformanceInformation(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        *((name, ctypes.c_size_t) for name in (
            "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
            "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize",
        )),
        *((name, wintypes.DWORD) for name in ("HandleCount", "ProcessCount", "ThreadCount")),
    ]


def available_memory():
    """Return physical and commit availability in GiB using the same system snapshot."""
    info = PerformanceInformation(cb=ctypes.sizeof(PerformanceInformation))
    get_info = ctypes.WinDLL("psapi",use_last_error=True).GetPerformanceInfo
    get_info.argtypes = (ctypes.POINTER(PerformanceInformation),wintypes.DWORD)
    get_info.restype = wintypes.BOOL
    if not get_info(ctypes.byref(info),info.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    factor = info.PageSize / 2**30
    return info.PhysicalAvailable * factor, (info.CommitLimit - info.CommitTotal) * factor


def growable_commit_headroom():
    """Commit headroom in GiB if every pagefile grows to its configured MaximumSize.

    Windows extends a growable pagefile on demand, so the current CommitLimit understates what a large
    model load can obtain (2026-12-02: 10.8 GiB current free vs 32 GiB growable on the target PC).
    Returns (growable_gib, current_free_gib). System-managed pagefiles (MaximumSize 0) count as current.
    """
    import subprocess
    info = PerformanceInformation(cb=ctypes.sizeof(PerformanceInformation))
    get_info = ctypes.WinDLL("psapi",use_last_error=True).GetPerformanceInfo
    get_info.argtypes = (ctypes.POINTER(PerformanceInformation),wintypes.DWORD)
    get_info.restype = wintypes.BOOL
    if not get_info(ctypes.byref(info),info.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    factor = info.PageSize / 2**30
    current = (info.CommitLimit - info.CommitTotal) * factor
    script = ("$s=Get-CimInstance Win32_PageFileSetting; $u=Get-CimInstance Win32_PageFileUsage; "
              "$g=0; foreach($p in $s){ $a=($u|?{$_.Name -ieq $p.Name}).AllocatedBaseSize; "
              "if($p.MaximumSize -gt $a){$g+=$p.MaximumSize-$a} }; $g")
    try:
        grow_mib = float(subprocess.check_output(["powershell","-NoProfile","-Command",script],text=True,timeout=20,
                                                 creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)).strip() or 0)
    except (OSError, subprocess.SubprocessError, ValueError):
        grow_mib = 0.0
    return current + grow_mib/1024, current


class CounterItem(ctypes.Structure):
    # PDH_FMT_COUNTERVALUE_ITEM_W with PDH_FMT_LARGE selects the int64 union member.
    _fields_ = [("name",wintypes.LPWSTR),("status",wintypes.DWORD),("value",ctypes.c_longlong)]


class GpuMemory:
    def __init__(self):
        self.query = wintypes.HANDLE()
        self.counters = {}
        self.pdh = ctypes.WinDLL("pdh")
        self.pdh.PdhOpenQueryW.argtypes = (wintypes.LPCWSTR,ctypes.c_size_t,ctypes.POINTER(wintypes.HANDLE))
        self.pdh.PdhAddEnglishCounterW.argtypes = (wintypes.HANDLE,wintypes.LPCWSTR,
                                                 ctypes.c_size_t,ctypes.POINTER(wintypes.HANDLE))
        self.pdh.PdhCollectQueryData.argtypes = (wintypes.HANDLE,)
        self.pdh.PdhGetFormattedCounterArrayW.argtypes = (wintypes.HANDLE,wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),ctypes.POINTER(wintypes.DWORD),ctypes.c_void_p)
        self.pdh.PdhCloseQuery.argtypes = (wintypes.HANDLE,)
        if self.pdh.PdhOpenQueryW(None,0,ctypes.byref(self.query)) != 0:
            return
        for label,counter in (("dedicated","Dedicated Usage"),("shared","Shared Usage")):
            handle = wintypes.HANDLE()
            path = f"\\GPU Process Memory(*)\\{counter}"
            if self.pdh.PdhAddEnglishCounterW(self.query,path,0,ctypes.byref(handle)) == 0:
                self.counters[label] = handle

    def by_process(self):
        if not self.counters or self.pdh.PdhCollectQueryData(self.query) != 0:
            return {}
        output = {}
        for label,handle in self.counters.items():
            size,count = wintypes.DWORD(),wintypes.DWORD()
            read = self.pdh.PdhGetFormattedCounterArrayW
            status = read(handle,0x400,ctypes.byref(size),ctypes.byref(count),None)
            if status & 0xffffffff != 0x800007D2 or not size.value:
                continue
            buffer = ctypes.create_string_buffer(size.value)
            if read(handle,0x400,ctypes.byref(size),ctypes.byref(count),buffer) != 0:
                continue
            totals = defaultdict(int)
            entries = (CounterItem*count.value).from_buffer(buffer)
            for entry in entries:
                match = re.match(r"^pid_(\d+)_",entry.name or "")
                if match and entry.status in (0,1):
                    totals[int(match[1])] += entry.value
            output[label] = dict(totals)
        return output

    def close(self):
        if self.query:
            self.pdh.PdhCloseQuery(self.query)
            self.query = wintypes.HANDLE()
