"""Optional local contextual translation using the publisher's HY-MT1.5 GGUF."""
import json
import re
import urllib.request

class ContextMT:
    version="hy-mt1.5-1.8b-q4km-265b2e6-context-v1"
    def __init__(self,url):
        self.url=url

    def translate(self,english,previous=""):
        # Only the final segment is to be translated. Quote context so its boundaries are explicit.
        context=(f"Previous dialogue for context only: {json.dumps(previous,ensure_ascii=False)}\n"
                 if previous else "")
        prompt=(context+"Translate only the following English dialogue into natural conversational Hindi for an Indian game dub. "
                "Keep names, numbers, commands, negation and meaning. Output only the Hindi line.\n\n"+english)
        body={"messages":[{"role":"user","content":prompt}],"max_tokens":385,"temperature":0.1,
              "top_p":0.8,"top_k":20,"seed":12}
        req=urllib.request.Request(self.url+"/v1/chat/completions",data=json.dumps(body).encode(),
                                   headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=45) as response:
            answer=json.load(response)["choices"][0]
        if answer.get("finish_reason")!="stop":
            raise ValueError("Context translator did not reach an end token")
        text=answer["message"]["content"].strip()
        if not re.search("[\u0900-\u097f]",text) or len(text)>max(120,6*len(english)) or len(text.splitlines())>2:
            raise ValueError("Unexpected contextual translation format")
        return text

