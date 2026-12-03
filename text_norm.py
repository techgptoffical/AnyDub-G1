"""Make streaming-ASR output (UPPERCASE, unpunctuated, spelled numbers) safer to translate.

Numbers become digits so the translator copies them exactly instead of re-wording them; the
Hindi TTS normaliser speaks digits correctly. (Hy-MT2-1.8B turned "seventy" into 27 when spelled.)
"""
import re

UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
SCALES = {"hundred": 100, "thousand": 1000, "million": 10**6}
# Small words that are usually not quantities in dialogue ("one of them", "no one").
KEEP_AS_WORD = {"one", "zero"}


def _numbers(words):
    """Grammar-aware: "twenty three" -> [23], but "eighteen three" -> [18, 3] (live GTA V ASR once gave
    "EIGHTEEN THREE", which the old summing parser turned into 21)."""
    nums, total, cur, last = [], 0, 0, None

    def close():
        nonlocal total, cur, last
        nums.append(total + cur)
        total, cur, last = 0, 0, None

    for w in words:
        if w in UNITS:
            v = UNITS[w]
            if last == "tens" and 1 <= v <= 9:
                cur, last = cur + v, "unit"
            elif last in (None, "hundred", "scale"):
                cur, last = cur + v, "unit"
            else:
                close()
                cur, last = v, "unit"
        elif w in TENS:
            if last in (None, "hundred", "scale"):
                cur, last = cur + TENS[w], "tens"
            else:
                close()
                cur, last = TENS[w], "tens"
        elif w == "hundred":
            if last in ("hundred", "tens") or cur >= 100:
                close()
            cur, last = max(1, cur) * 100, "hundred"
        else:
            total += max(1, cur) * SCALES[w]
            cur, last = 0, "scale"
    if last is not None:
        close()
    return nums


def numbers_to_digits(text):
    tokens = re.findall(r"[A-Za-z']+|\d+|[^\sA-Za-z\d]+|\s+", text)
    out, run = [], []

    def flush():
        if not run:
            return
        words = [t.lower() for t in run if t.strip() and t.lower() != "and"]
        if len(words) == 1 and words[0] in KEEP_AS_WORD:
            out.extend(run)
        else:
            out.append(" ".join(str(n) for n in _numbers(words)))
            if run and not run[-1].strip():
                out.append(run[-1])
        run.clear()

    for tok in tokens:
        low = tok.lower()
        if low in UNITS or low in TENS or low in SCALES:
            run.append(tok)
        elif run and (not tok.strip() or (low == "and" and any(t.lower() in SCALES for t in run))):
            run.append(tok)
        else:
            if run and not run[-1].strip():
                trailing = run.pop()
                flush()
                out.append(trailing)
            else:
                flush()
            out.append(tok)
    if run and not run[-1].strip():
        trailing = run.pop()
        flush()
        out.append(trailing)
    else:
        flush()
    return "".join(out)


def asr_to_sentence(text):
    """UPPERCASE ASR text -> sentence case with I/I'm restored. Punctuated mixed-case text is kept."""
    text = " ".join(text.split())
    if not text:
        return text
    if text.isupper():
        text = text.lower()
        text = re.sub(r"\bi\b", "I", text)
        text = re.sub(r"\bi'(m|ll|ve|d)\b", lambda m: "I'" + m.group(1), text)
        text = text[0].upper() + text[1:]
    return numbers_to_digits(text)


_SENTENCE = re.compile(r"(?<=[।?!…])\s+|(?<=\.\.\.)\s+")


def tts_clauses(text, short=45, min_chars=14):
    """Split a long Hindi dub line into clauses so the voice can start speaking the first one sooner.

    Under game load Maya's time to first audio grew with line length (3.2 s for 118 characters in
    evidence/gta5-live-3). Short lines stay whole: every split costs some cross-clause prosody.
    """
    text = " ".join(text.split())
    if len(text) <= short:
        return [text]
    pieces = [p for p in _SENTENCE.split(text) if p.strip()]
    merged = []
    for piece in pieces:
        if merged and len(merged[-1]) < min_chars:
            merged[-1] = merged[-1] + " " + piece
        else:
            merged.append(piece)
    if len(merged) > 1 and len(merged[-1]) < min_chars:
        merged[-2] = merged[-2] + " " + merged.pop()
    first = merged[0]
    if len(first) > short and "," in first:
        # Start with the first comma clause that is long enough to sound like a phrase.
        cut = next((i for i, ch in enumerate(first) if ch == "," and i >= min_chars and len(first) - i > min_chars), None)
        if cut is not None:
            merged[0:1] = [first[:cut + 1].strip(), first[cut + 1:].strip()]
    return merged


if __name__ == "__main__":
    for s in ["TAKE EXIT SEVENTEEN NOT SEVENTY", "ONE OF THEM HAS TWO HUNDRED AND FIFTY DOLLARS",
              "I'LL BE THERE IN FIVE MINUTES", "NO ONE CAME", "Wait for me by the bridge."]:
        print(s, "->", asr_to_sentence(s))
