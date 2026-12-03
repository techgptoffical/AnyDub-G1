"""Compare endpoint boundaries without loading translation or speech synthesis."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import wave

import webrtcvad

from audio_io import FRAME, RATE
from speech_activity import SileroVad


def compare(root):
    results = {}
    for name in ("clean","effects","rapid","overlap"):
        labels = json.loads((root/f"{name}.json").read_text(encoding="utf-8"))["lines"]
        with wave.open(str(root/f"{name}.wav"),"rb") as f:
            if (f.getnchannels(),f.getsampwidth(),f.getframerate()) != (1,2,RATE):
                raise ValueError(f"Wrong audio format for {name}")
            audio=f.readframes(f.getnframes())
        case = {}
        for detector_name, detector in (("webrtc-2",webrtcvad.Vad(2)),("silero-0.50",SileroVad())):
            spans, pending, onset, last = [], None, None, None
            start = perf_counter()
            for offset in range(0,len(audio)-FRAME*2+1,FRAME*2):
                at=offset/2/RATE
                voiced=detector.is_speech(audio[offset:offset+FRAME*2],RATE)
                if voiced:
                    if onset is None and pending is not None and at-pending<=.16:
                        onset=pending
                    pending=at
                    last=at+FRAME/RATE
                elif onset is not None and at-last>=.36:
                    spans.append((onset,last))
                    onset,pending=None,None
            elapsed=perf_counter()-start
            if onset is not None:
                spans.append((onset,last))
            matched = [
                [i for i,l in enumerate(labels)
                 if min(end,l["end"])-max(begin,l["start"])>=.50*(l["end"]-l["start"])]
                for begin,end in spans
            ]
            case[detector_name]=dict(source_lines=len(labels),span_count=len(spans),
                merged_span_count=sum(len(m)>1 for m in matched),matched_reference_count=len({i for m in matched for i in m}),
                empty_span_count=sum(not m for m in matched),processing_rtf=elapsed/(len(audio)/2/RATE),
                spans=[{"start":a,"end":b,"matched_ref":m} for (a,b),m in zip(spans,matched,strict=True)])
        results[name]=case
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("fixtures",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    data=compare(args.fixtures)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2)
    for name,case in data.items():
        print(name,{k:(v["span_count"],v["merged_span_count"],v["matched_reference_count"]) for k,v in case.items()})
