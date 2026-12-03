import argparse
import json
from pathlib import Path
import time
from context_mt import ContextMT
from fetch_models import ASSETS
from language import HindiMT
from veena import server

LINES=[
    ("","Wait for me by the bridge."),
    ("Where are the others?","There are three people in the car."),
    ("Where did you leave them?","I left the keys on the table."),
    ("The guards are close.","Keep your voice down. They can hear us."),
    ("The light will flash.","Open the door when I give you the signal."),
    ("","We have to leave before the sun comes up."),
    ("Did she tell you which exit?","Take exit seventeen, not seventy."),
    ("Meera has the key.","Don't open the door until Ravi calls twice."),
    ("","I didn't say she stole the money."),
    ("You promised it was safe.","Oh, fantastic. Another locked door."),
    ("","I am not leaving you behind."),
    ("Did you see the blue car?","Leave it there. Take the green one.")
]
def run(out):
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    try:
        cpu=HindiMT()
        with server(out/"hy-mt.log",ASSETS/"hy-mt/model.gguf") as url:
            gpu=ContextMT(url)
            for previous,english in LINES:
                row={"previous":previous,"english":english}
                for name,call in (("argos",lambda:cpu.translate(english)),("hy_mt",lambda:gpu.translate(english,previous))):
                    t=time.perf_counter()
                    try:
                        row[name]=call()
                    except Exception as ex:
                        row[name+"_failure"]=str(ex)
                    row[name+"_ms"]=1000*(time.perf_counter()-t)
                rows.append(row)
                print(english,flush=True)
    finally:
        (out/"translations.json").write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding="utf-8")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    run(p.parse_args().output)

