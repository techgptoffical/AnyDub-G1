"""Context-aware English -> spoken-Hindi dubbing translator over a localhost llama.cpp server.

The model is asked for a dubbing-script line, not a literal translation. Context lines are supplied
as data for disambiguation only; the output is checked so a context line is never spoken instead
of the current line (a failure observed with HY-MT1.5 in evidence/mt-hymt-1).
"""
import json
import re
import urllib.request

DEVANAGARI = re.compile("[ऀ-ॿ]")

SYSTEM = """You are the lead Hindi dubbing-script writer for Indian theatrical and anime dubs.
Convert the CURRENT English game line into the Hindi a professional dubbing artist would actually speak.

Rules:
- Spoken, modern Hindustani as heard in Hindi-dubbed films and anime. Natural word order, contractions of speech, everyday vocabulary.
- Prefer common spoken words (इंतज़ार, ज़रूर, बस, चलो, प्लान, सिग्नल, गाड़ी) over Sanskritised or official words (प्रतीक्षा, कृपया, द्वारा, वाहन, संकेत).
- Default to तुम between companions, तू for rough/angry/intimate speech, आप only for strangers, elders, superiors or formal speech. Stay consistent with the context.
- Commands to a companion use the तुम imperative (रुको, चलो, करना) not the formal -इए / -एं forms unless the scene is formal.
- Keep exact meaning: negation, names, numbers, who-did-what, tense. Never add or drop information.
- Keep the emotion and attitude (sarcasm, fear, anger, whispering, urgency). Keep exclamations and short interjections short.
- Keep similar spoken length to the English so it fits the original timing.
- First-person and second-person verb forms must agree with the speaker's gender given in brackets (male: गया, करूँगा, पाया; female: गई, करूँगी, पाई). If the gender is not given, prefer forms that avoid gendered verbs.
- Character names stay as names, written in Devanagari.
- Context lines are only for understanding. Never translate or repeat them.
- Output only the Hindi line in Devanagari, no quotes, no romanisation, no explanation."""

# Few-shot pairs written to the target register. They teach format and style, not test answers.
EXAMPLES = [
    ("", "Stay here. I'll be right back.", "यहीं रुको। मैं अभी आता हूँ।"),
    ("", "I tried. I really tried.", "मैंने कोशिश की थी। सच में बहुत कोशिश की।"),
    ("A: The cops are everywhere.", "Get in the car, now!", "गाड़ी में बैठो, जल्दी!"),
    ("A: I finished the job early.", "Oh, great. Now we wait for nothing.", "वाह, बहुत बढ़िया। अब बैठकर बेकार इंतज़ार करते हैं।"),
    ("", "Please, sir, could you tell me where the station is?", "माफ़ कीजिए, सर, क्या आप बता सकते हैं स्टेशन कहाँ है?"),
]

MEANING_CHECKS = """Additional meaning checks before replying:
- Keep the order of events in conditional instructions. In a negative command with "until", the ban on the action lasts up to the stated event. Do not move that ban to after the event.
- Keep repetition when it signals emphasis or urgency. Check whether warning commands mean crouch, take cover, or move to a lower place.
- Apply gender agreement to the person the verb or adjective describes. A speaker's gender does not tell you the listener's gender. Use an ungendered construction for someone whose gender is unknown.
- If context makes praise sarcastic, preserve the sarcastic reading with word choice that sounds natural aloud.
"""


def _user(context, english, speaker=None):
    ctx = context.strip() or "(none)"
    who = f"Speaker: {speaker}\n" if speaker else ""
    return f"Previous lines (context only):\n{ctx}\n\n{who}CURRENT line:\n{english}"


class DubMT:
    def __init__(self, url, version, temperature=0.2, max_tokens=160, meaning_checks=False):
        self.url, self.version = url, version
        self.temperature, self.max_tokens = temperature, max_tokens
        system = SYSTEM
        if meaning_checks:
            system = system.replace("First-person and second-person verb forms must agree with the speaker's gender",
                                    "First-person verb forms must agree with the speaker's gender")
            system += "\n\n" + MEANING_CHECKS
        self.prefix = [{"role": "system", "content": system}]
        for ctx, en, hi in EXAMPLES:
            self.prefix += [{"role": "user", "content": _user(ctx, en)}, {"role": "assistant", "content": hi}]

    def messages(self, english, context, speaker):
        return self.prefix + [{"role": "user", "content": _user(context, english, speaker)}]

    def translate(self, english, context="", speaker=None):
        messages = self.messages(english, context, speaker)
        body = {"messages": messages, "max_tokens": self.max_tokens, "temperature": self.temperature,
                "top_p": 0.9, "top_k": 40, "seed": 7, "cache_prompt": True, "stream": False,
                # Gemma 4 / Qwen-style reasoning must stay off for latency.
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=45) as response:
            answer = json.load(response)["choices"][0]
        if answer.get("finish_reason") != "stop":
            raise ValueError("Translator did not reach an end token")
        return self.clean(answer["message"]["content"], english, context)

    @staticmethod
    def clean(text, english, context):
        return clean(text, english, context)


class NativeMT(DubMT):
    """Dedicated translation models (Hy-MT2) follow their publisher's personalization template, not chat few-shot."""
    PREFERENCES = [
        "Write natural spoken Hindi for a Hindi film or anime dub, the way a dubbing artist would say it.",
        "Use everyday Hindustani words (इंतज़ार, गाड़ी, इशारा, ज़रूर) instead of formal or Sanskritised words (प्रतीक्षा, वाहन, संकेत, कृपया).",
        "Between companions use तुम and informal commands (रुको, करना, खोलो), never formal -एं forms, unless the speaker is addressing a stranger or superior.",
        "Keep the exact meaning, names, numbers, negation and emotion. Keep it short enough to speak in the same time as the English.",
    ]

    def messages(self, english, context, speaker):
        tasks = list(self.PREFERENCES)
        if context.strip():
            tasks.insert(0, "Background dialogue, for understanding only and not to be translated: "
                         + " / ".join(l.split(":", 1)[-1].strip() for l in context.splitlines()))
        body = "[Source Text]\n" + english + "\n\n[Translation Tasks]\n"
        body += "\n".join(f"{i}. {t}" for i, t in enumerate(tasks, 1))
        body += f"\n{len(tasks)+1}. Translate the [Source Text] into Hindi. Only output the translated result without any additional explanation."
        return [{"role": "user", "content": body}]


def clean(text, english, context):
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        text = text.strip().strip('"“”\'').strip()
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if not lines:
            raise ValueError("Empty translation")
        text = " ".join(lines)
        if not DEVANAGARI.search(text) or len(text) > max(120, 6 * len(english)):
            raise ValueError(f"Unexpected translation format: {text[:80]}")
        if re.search(r"[A-Za-z]{4,}", text):
            raise ValueError(f"Translation contains untransliterated English: {text[:80]}")
        # Guard against speaking a context line instead of the current one.
        for line in context.splitlines():
            line = line.split(":", 1)[-1].strip()
            if line and DEVANAGARI.search(line) and line == text:
                raise ValueError("Translator repeated a context line")
        return text
