"""Optional Tencent HY-MT research weights under the publisher's territorial community license."""
from fetch_veena import ranged_model
from fetch_models import ASSETS

if __name__ == "__main__":
    ranged_model(ASSETS/"hy-mt",
        "https://huggingface.co/tencent/HY-MT1.5-1.8B-GGUF/resolve/265b2e615a7dc9b06c435dc878829ad99a512ba2/HY-MT1.5-1.8B-Q4_K_M.gguf",
        1133080512,"4383ac0c3c8e476de98ff979c2a3f069f8c4fb385e7860cf2d28da896cc477c7")

