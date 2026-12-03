"""Optional, isolated GPU voice experiment. Pinned community GGUF and SNAC export."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import urllib.request
import time
from fetch_models import ASSETS, digest, download

REPO = "https://huggingface.co/Mungert/Veena-GGUF/resolve/3a10a20b3fa95fad626fa327069d9fbcf894f433/Veena-q4_k_m.gguf"
SIZE = 2472626368
SHA = "7a013dde3ea8b2ca5c64f6b6d4758d81bbac7fbcea9597576be3928b53a98f1c"
CODEC = "https://huggingface.co/onnx-community/snac_24khz-ONNX/resolve/f317cdff7efb7b2a63148c9e68bbb0320fe629a1/onnx/decoder_model.onnx"
BLOCK = 32*2**20


def ranged_model(root, url, size, sha):
    root.mkdir(exist_ok=True,parents=True)
    model = root/"model.gguf"
    if not model.exists():
        def piece(start):
            end = min(start+BLOCK,size)-1
            path = root/f"{start}.part"
            if path.exists() and path.stat().st_size == end-start+1:
                return path
            for attempt in range(3):
                req = urllib.request.Request(url+f"?part={start}",headers={"Range":f"bytes={start}-{end}"})
                try:
                    with urllib.request.urlopen(req,timeout=75) as stream:
                        if stream.status != 206 or stream.headers["Content-Range"] != f"bytes {start}-{end}/{size}":
                            raise IOError("Server did not deliver the requested byte range")
                        with path.open("wb") as dest:
                            shutil.copyfileobj(stream,dest,2**20)
                    if path.stat().st_size != end-start+1:
                        raise IOError("Incomplete range")
                    return path
                except OSError:
                    path.unlink(missing_ok=True)
                    if attempt==2:
                        raise
                    time.sleep(1+attempt)
        with ThreadPoolExecutor(4) as pool:
            parts = list(pool.map(piece,range(0,size,BLOCK)))
        temp = root/"model.partial"
        with temp.open("wb") as dest:
            for path in parts:
                with path.open("rb") as src:
                    shutil.copyfileobj(src,dest)
        if digest(temp) != sha:
            raise ValueError("GGUF checksum mismatch")
        temp.replace(model)
        for part in parts:
            part.unlink()
    elif digest(model) != sha:
        raise ValueError("Local model checksum mismatch")

def fetch():
    ranged_model(ASSETS/"veena", REPO, SIZE, SHA)
    _,checksum = download(("veena/snac.onnx",CODEC))
    if checksum != "9e2991fce96c3b49c508304e656052f4f6b860fe8432164fcd976eee195fd4f0":
        raise ValueError("SNAC checksum mismatch")
    print("Verified Veena Q4_K_M and SNAC decoder.")

if __name__ == "__main__":
    fetch()

