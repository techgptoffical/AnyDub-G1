"""Compare dubbing translators on a fixed, context-bearing game-dialogue set.

References are human-written target-register lines used only for reviewer comparison; they are
never shown to the models and are not used by the engine.
"""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import time

from dub_mt import DubMT, NativeMT
from veena import server
import re
from text_norm import asr_to_sentence


def as_asr(text):
    """What the streaming recognizer actually emits: uppercase, no punctuation."""
    return asr_to_sentence(re.sub(r"[^\w\s']", " ", text).upper())

# (context, speaker, english, reference written in the target dubbing register)
SET = [
    ("", "Ally (male)", "Wait for me by the bridge.", "पुल के पास मेरा इंतज़ार करना।"),
    ("A: Where are the others?", "Ally (male)", "There are three people in the car.", "गाड़ी में तीन लोग हैं।"),
    ("A: Where did you leave them?", "Ally (male)", "I left the keys on the table.", "चाबियाँ मैंने टेबल पर छोड़ दीं।"),
    ("A: The guards are close.", "Ally (male)", "Keep your voice down. They can hear us.", "धीरे बोलो। वो हमें सुन सकते हैं।"),
    ("A: The light will flash.", "Ally (male)", "Open the door when I give you the signal.", "जब मैं इशारा करूँ, तब दरवाज़ा खोलना।"),
    ("", "Ally (male)", "We have to leave before the sun comes up.", "सूरज निकलने से पहले हमें निकलना होगा।"),
    ("A: Did she tell you which exit?", "Ally (male)", "Take exit seventeen, not seventy.", "सत्रह नंबर का एग्ज़िट लेना, सत्तर नहीं।"),
    ("A: Meera has the key.", "Ally (male)", "Don't open the door until Ravi calls twice.", "जब तक रवि दो बार फ़ोन न करे, दरवाज़ा मत खोलना।"),
    ("", "Suspect (male)", "I didn't say she stole the money.", "मैंने ये नहीं कहा कि पैसे उसने चुराए।"),
    ("A: You promised it was safe.", "Ally (male)", "Oh, fantastic. Another locked door.", "अरे वाह, कमाल है। एक और बंद दरवाज़ा।"),
    ("", "Ally (male)", "I am not leaving you behind.", "मैं तुम्हें छोड़कर नहीं जाऊँगा।"),
    ("A: Did you see the blue car?", "Ally (male)", "Leave it there. Take the green one.", "उसे वहीं छोड़ो। हरी वाली ले लो।"),
    ("A: Franklin, they're shooting at us!", "Lamar (male)", "Get down! Get down right now!", "नीचे झुको! अभी के अभी नीचे!"),
    ("", "Villain (male)", "You really thought you could run from me?", "तुझे सच में लगा था कि तू मुझसे भाग सकता है?"),
    ("A: I can't do this anymore.", "Friend (female)", "Hey, look at me. You're not alone in this.", "अरे, मेरी तरफ़ देखो। तुम इसमें अकेले नहीं हो।"),
    ("", "Ally (male)", "Shh... someone's coming. Don't move.", "श्श्... कोई आ रहा है। हिलना मत।"),
    ("A: We did it!", "Ally (male)", "Yes! I can't believe that actually worked!", "हाँ! यकीन नहीं होता, ये सच में काम कर गया!"),
    ("A: He's gone, isn't he?", "Ally (male)", "I'm sorry. I couldn't save him.", "मुझे माफ़ करना। मैं उसे बचा नहीं पाया।"),
    ("", "Boss (male)", "You've got five minutes. Not a second more.", "तुम्हारे पास पाँच मिनट हैं। एक सेकंड भी ज़्यादा नहीं।"),
    ("A: Why are you so late?", "Ally (male)", "Traffic was insane, man. Don't even ask.", "भाई, ट्रैफ़िक पागलपन था। पूछो ही मत।"),
    ("", "Shopkeeper (male)", "Excuse me, sir, may I see your ticket?", "माफ़ कीजिए सर, क्या मैं आपका टिकट देख सकता हूँ?"),
    ("A: It's a trap.", "Ally (male)", "Well, that's just perfect.", "वाह, बस यही कमी थी।"),
    ("A: Peter, the bridge is collapsing!", "MJ (female)", "Peter, hurry! Grab my hand!", "पीटर, जल्दी करो! मेरा हाथ पकड़ो!"),
    ("", "Ally (male)", "If we don't stop him tonight, the whole city burns.", "अगर आज रात हमने उसे नहीं रोका, तो पूरा शहर जल जाएगा।"),
]


def gpu_memory():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    return int(out.splitlines()[0])


def run(models, out, asr_style=False, meaning_checks=False):
    out.mkdir(parents=True, exist_ok=False)
    report = {}
    for name, path in models:
        base = gpu_memory()
        t0 = time.perf_counter()
        rows = []
        with server(out / f"{name}.log", Path(path)) as url:
            mt = NativeMT(url,name) if name.endswith("-native") else DubMT(url,name,meaning_checks=meaning_checks)
            load_s = time.perf_counter() - t0
            vram = gpu_memory() - base
            mt.translate("Warm up the cache.")  # Prefix KV warm-up, excluded from timing.
            for context, speaker, english, reference in SET:
                if asr_style:
                    english = as_asr(english)
                    context = "\n".join(l.split(":", 1)[0] + ": " + as_asr(l.split(":", 1)[-1]) for l in context.splitlines())
                t = time.perf_counter()
                row = dict(english=english, context=context, reference=reference)
                try:
                    row["hindi"] = mt.translate(english, context, speaker)
                except Exception as ex:
                    row["failure"] = str(ex)
                row["ms"] = 1000 * (time.perf_counter() - t)
                rows.append(row)
                print(name, round(row["ms"]), english, flush=True)
        times = [r["ms"] for r in rows]
        report[name] = dict(model=str(path), meaning_checks=meaning_checks, load_seconds=load_s, vram_delta_mib=vram,
                            p50_ms=statistics.median(times), max_ms=max(times),
                            failures=sum("failure" in r for r in rows), rows=rows)
        (out / "translations.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--model", action="append", required=True, help="name=path.gguf")
    p.add_argument("--asr-style", action="store_true", help="feed uppercase unpunctuated text through text_norm")
    p.add_argument("--meaning-checks",action="store_true",help="Evaluate additional semantic-preservation instructions")
    a = p.parse_args()
    run([m.split("=", 1) for m in a.model], a.output, a.asr_style,a.meaning_checks)
