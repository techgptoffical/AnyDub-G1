"""Labeled replay generation and audit. Empty and failed utterances stay visible in the denominator."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import wave
import numpy as np

RATE=16000


def recording_source(wav):
    with wave.open(str(wav), "rb") as stream:
        channels = stream.getnchannels()
        if (stream.getframerate(), stream.getsampwidth()) != (RATE, 2) or channels not in (1, 2):
            raise ValueError("Use a 16 kHz mono or stereo 16-bit PCM recording")
        frames = stream.getnframes()
        energy = 0.0
        samples_read = 0
        while chunk := stream.readframes(RATE):
            samples = np.frombuffer(chunk, "<i2").astype(np.float64)
            energy += float(samples @ samples)
            samples_read += len(samples)
        if not frames or samples_read != frames*channels or energy < samples_read:
            raise ValueError("Recording is empty, truncated or near digital silence")
    with wav.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return frames / RATE, channels, digest


def init_recording_reference(wav, reference):
    capture = json.loads(wav.with_suffix(".json").read_text(encoding="utf-8-sig"))
    if capture.get("status", "complete") != "complete":
        raise ValueError("Only completed game captures can be annotated")
    duration, channels, digest = recording_source(wav)
    if not abs(capture["duration_s"] - duration) <= 1 / RATE:
        raise ValueError("Capture sidecar duration does not match the WAV")
    if capture.get("channels", channels) != channels:
        raise ValueError("Capture sidecar channel count does not match the WAV")
    reference_data = {
        "origin": "Game process loopback",
        "game": capture["game"],
        "split": capture["split"],
        "duration": duration,
        "channels": channels,
        "audio_sha256": digest,
        "capture_discontinuities": capture.get("discontinuities", 0),
        "lines": [],
    }
    with reference.open("x", encoding="utf-8") as stream:
        json.dump(reference_data, stream, indent=2)
    return reference


def validate_recording_reference(wav, ref):
    duration, channels, digest = recording_source(wav)
    if ref["audio_sha256"] != digest or not abs(ref["duration"] - duration) <= 1 / RATE:
        raise ValueError("Reference belongs to a different recording")
    if ref.get("channels", channels) != channels:
        raise ValueError("Reference channel count does not match the WAV")
    if not ref["lines"]:
        raise ValueError("Annotate at least one line before scoring the recording")
    previous_start = 0
    for i, line in enumerate(ref["lines"], start=1):
        start, end = line["start"], line["end"]
        if not previous_start <= start < end <= duration:
            raise ValueError(f"Reference line {i} needs ordered, in-range start and end times")
        speaker = line["speaker"]
        if speaker is not None or ref.get("annotation_kind") != "subtitles":
            if not isinstance(speaker,str) or not speaker.strip():
                raise ValueError(f"Reference line {i} needs a speaker ID")
        if not isinstance(line["text"],str) or not words(line["text"]):
            raise ValueError(f"Reference line {i} needs an English transcript")
        previous_start = start


SRT_CUE = re.compile(r"(?m)^(\d\d):(\d\d):(\d\d)[,.](\d{3})\s+-->\s+"
                     r"(\d\d):(\d\d):(\d\d)[,.](\d{3})[^\n]*\n(.*)",re.DOTALL)


def subtitle_reference(wav, subtitles, offset):
    """Create a transcript reference from an SRT, leaving speaker identities unassigned."""
    duration,channels,digest = recording_source(wav)
    if not math.isfinite(offset) or offset < 0:
        raise ValueError("The source offset must be finite and nonnegative")
    lines = []
    for cue in re.split(r"\n\s*\n",subtitles.read_text(encoding="utf-8-sig").strip()):
        match = SRT_CUE.search(cue)
        if not match:
            raise ValueError("Expected SRT timestamp cues")
        times = [int(value) for value in match.groups()[:8]]
        start,end = [h*3600+m*60+s+ms/1000-offset for h,m,s,ms in (times[:4],times[4:])]
        if (start < 0 < end) or (start < duration < end):
            raise ValueError("Clip boundaries must fall between subtitle cues")
        if start < 0 or end > duration:
            continue
        text = re.sub(r"<[^>]*>|\[[^\]]*\]", "", match.group(9))
        text = " ".join(text.split())
        if words(text):
            lines.append({"start":start,"end":end,"speaker":None,"text":text})
    ref = {"origin":str(subtitles.name),"annotation_kind":"subtitles","source_offset_s":offset,
           "duration":duration,"channels":channels,"audio_sha256":digest,"lines":lines}
    validate_recording_reference(wav,ref)
    path = wav.with_suffix(".reference.json")
    with path.open("x",encoding="utf-8") as output:
        json.dump(ref,output,indent=2,ensure_ascii=False)
    return path


def speaker_metrics(matched):
    # A merged ASR span cannot supply an independent identity decision for either line.
    span_counts = Counter(span for _, _, span in matched)
    labeled_count = sum(truth is not None for truth, _, _ in matched)
    labels = [(truth, speaker) for truth, speaker, span in matched if truth is not None and span_counts[span] == 1]
    known = [(truth, speaker) for truth, speaker in labels if speaker != "uncertain"]

    def pairs(counts):
        return sum(n * (n - 1) // 2 for n in counts.values())

    same_truth = pairs(Counter(truth for truth, _ in known))
    same_prediction = pairs(Counter(speaker for _, speaker in known))
    same_both = pairs(Counter(known))
    return {
        "independently_matched_lines": len(labels),
        "assigned_lines": len(known),
        "uncertain_lines": len(labels) - len(known),
        "excluded_shared_span_lines": labeled_count - len(labels),
        "same_speaker_pairs": same_truth,
        "same_speaker_pairs_split": same_truth - same_both,
        "predicted_same_speaker_pairs": same_prediction,
        "different_speaker_pairs_merged": same_prediction - same_both,
    }

def make(folder, scenario, output_dir=None):
    source=json.loads((folder/"labels.json").read_text(encoding="utf-8-sig"))
    pos=RATE
    labels=[]
    tracks=[]
    rng=np.random.default_rng(31415)
    for i,row in enumerate(source):
        with wave.open(str(folder/row["file"]),"rb") as f:
            assert (f.getframerate(),f.getnchannels(),f.getsampwidth())==(RATE,1,2)
            y=np.frombuffer(f.readframes(f.getnframes()),"<i2").astype(float)/32768
        voiced=np.flatnonzero(np.abs(y)>.009)
        if not len(voiced):
            raise ValueError(f"Silent reference {row['file']}")
        if scenario=="overlap" and i in (1,3):
            # Align voiced audio, not file boundaries. The clips include leading and trailing silence.
            previous_voice_end=round(labels[-1]["end"]*RATE)
            pos=previous_voice_end-round(.60*RATE)-int(voiced[0])
        tracks.append((pos,y))
        labels.append(dict(speaker=row["speaker"],text=row["text"],start=(pos+voiced[0])/RATE,end=(pos+voiced[-1])/RATE))
        pos+=len(y)+(RATE if scenario!="rapid" else 0)
    audio=np.zeros(pos+RATE)
    for start,y in tracks:
        audio[start:start+len(y)]+=y*.75
    if scenario=="effects":
        clock=np.arange(len(audio))/RATE
        audio+=.025*np.sin(2*np.pi*(110*clock+.15*np.sin(clock)))+.012*rng.standard_normal(len(audio))
        for onset in range(2*RATE,len(audio)-RATE,3*RATE):
            n=RATE//3
            audio[onset:onset+n]+=.26*np.exp(-np.arange(n)/(RATE*.035))*rng.standard_normal(n)
    output_dir=output_dir or folder.parent
    output_dir.mkdir(parents=True,exist_ok=True)
    path=output_dir/f"{scenario}.wav"
    with wave.open(str(path),"wb") as f:
        f.setparams((1,2,RATE,0,"NONE",""))
        f.writeframes((np.clip(audio,-.98,.98)*32767).astype("<i2").tobytes())
    path.with_suffix(".json").write_text(json.dumps({"origin":"Labeled English fixture. Production ASR never reads labels.",
         "duration":len(audio)/RATE,"lines":labels},indent=2),encoding="utf-8")
    print(path,len(audio)/RATE)


def suite(source, out):
    """Concatenate one pass of each fixture so models stay warm between scenarios."""
    out.mkdir(parents=True,exist_ok=False)
    overlap_dir=out/"sources"
    make(source/"studio","overlap",overlap_dir)
    labels, scenarios = [], []
    cursor = 0
    with wave.open(str(out/"suite.wav"),"wb") as writer:
        writer.setparams((1,2,RATE,0,"NONE",""))
        for name in ("clean","effects","rapid","overlap"):
            fixture_dir=overlap_dir if name=="overlap" else source
            ref = json.loads((fixture_dir/f"{name}.json").read_text(encoding="utf-8"))
            with wave.open(str(fixture_dir/f"{name}.wav"),"rb") as reader:
                if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) != (1,2,RATE):
                    raise ValueError(f"Wrong audio format for {name}")
                length=reader.getnframes()
                gap=RATE*3
                writer.writeframes(reader.readframes(length)+b"\0\0"*gap)
            start,end = cursor/RATE,(cursor+length)/RATE
            scenarios.append(dict(name=name,start=start,end=end))
            labels.extend(dict(row,start=row["start"]+start,end=row["end"]+start) for row in ref["lines"])
            cursor += length+gap
    (out/"suite.json").write_text(json.dumps(dict(duration=cursor/RATE,lines=labels,scenarios=scenarios),indent=2),
                                  encoding="utf-8")


def stereo_stress(source, output, snr_db):
    """Mix the labeled fixture with independent left and right musical and transient effects."""
    ref = json.loads(source.with_suffix(".json").read_text(encoding="utf-8-sig"))
    with wave.open(str(source),"rb") as stream:
        if (stream.getframerate(),stream.getnchannels(),stream.getsampwidth()) != (RATE,1,2):
            raise ValueError("Use a labeled 16 kHz mono PCM input")
        speech = np.frombuffer(stream.readframes(stream.getnframes()),"<i2").astype(np.float64)/32768
    time = np.arange(len(speech))/RATE
    note = np.array([110,130.81,146.83,98])[np.floor(time/2).astype(int)%4]
    random = np.random.default_rng(31415)
    tracks = []
    for offset in (0.0,.38):
        phases = np.cumsum(note*(1+offset*.012))/RATE * 2*np.pi
        beat = np.exp(-3*((time+offset)%0.5))
        music = beat*(np.sin(phases+offset)+.28*np.sin(3*phases+.8+offset))
        transients = np.exp(-8*((time+offset)%1.5))
        tracks.append(music+.40*transients*random.standard_normal(len(time)))
    background = np.column_stack(tracks)
    speech_mask = np.zeros(len(speech),dtype=bool)
    for line in ref["lines"]:
        speech_mask[round(line["start"]*RATE):round(line["end"]*RATE)] = True
    if not speech_mask.any() or not math.isfinite(snr_db) or abs(snr_db)>60:
        raise ValueError("Provide labeled speech and an SNR between -60 and 60 dB")
    scale = np.linalg.norm(speech[speech_mask]) / np.linalg.norm(background.mean(axis=1)[speech_mask])
    stereo = speech[:,None]+scale*10**(-snr_db/20)*background
    stereo *= .95/max(.95,np.abs(stereo).max())
    with output.open("xb") as raw, wave.open(raw,"wb") as stream:
        stream.setparams((2,2,RATE,0,"NONE",""))
        stream.writeframes(np.round(stereo*32767).astype("<i2").tobytes())
    duration,channels,digest = recording_source(output)
    ref.update(origin="Labeled synthetic stereo with independent procedural noise and music",
               duration=duration,channels=channels,audio_sha256=digest,downmix_snr_db=snr_db)
    with output.with_suffix(".reference.json").open("x",encoding="utf-8") as file:
        json.dump(ref,file,indent=2)

def edit_distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):
            cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]

def words(text):
    return re.findall(r"[a-z0-9']+",text.lower().replace("’","'"))

def quant(rows,key):
    vals=[r[key] for r in rows if key in r]
    return dict(zip(("p50","p95","p99"),map(float,np.percentile(vals,[50,95,99])))) if vals else None


def reference_timing(refs, recognized, completed_ids, epoch):
    def coverage(lo, hi, intervals):
        covered, cursor = 0, lo
        for begin, end in sorted(intervals):
            if end > cursor:
                covered += end-max(begin,cursor)
                cursor = end
        return covered/(hi-lo)

    recognized_counts = Counter()
    recognized_lines = completed_lines = 0
    overlapping_ids = set()
    for row in refs:
        lo,hi = epoch+row["start"],epoch+row["end"]
        if hi <= lo:
            raise ValueError("Reference end must follow its start")
        heard, played = [], []
        for span in recognized:
            begin,end = max(lo,span["source_start"]),min(hi,span["source_end"])
            if begin >= end:
                continue
            overlapping_ids.add(span["id"])
            if not span["english"]:
                continue
            heard.append((begin,end))
            if span["id"] in completed_ids:
                played.append((begin,end))
            if end-begin >= .50*(hi-lo):
                recognized_counts[span["id"]] += 1
        recognized_lines += coverage(lo,hi,heard) >= .85
        completed_lines += coverage(lo,hi,played) >= .85
    total = len(refs)
    labeled_overlap_pairs = 0
    for i, reference in enumerate(refs):
        for j in range(i+1,total):
            other = refs[j]
            if other["start"] >= reference["end"]:
                break
            if (reference["speaker"] is not None and other["speaker"] is not None
                    and reference["speaker"] != other["speaker"]):
                labeled_overlap_pairs += 1
    return {
        "reference_lines_with_85pct_recognized_time": recognized_lines,
        "reference_lines_with_85pct_completed_time": completed_lines,
        "recognized_timing_coverage": recognized_lines/total if total else None,
        "completed_timing_coverage": completed_lines/total if total else None,
        "spans_covering_at_least_half_of_multiple_references":sum(count>1 for count in recognized_counts.values()),
        "labeled_cross_speaker_overlap_pairs":labeled_overlap_pairs,
        "detections_outside_labeled_dialogue":len({span["id"] for span in recognized} - overlapping_ids),
    }

def report(run,reference=None):
    events=[json.loads(line) for line in (run/"trace.jsonl").read_text(encoding="utf-8").splitlines()]
    by=lambda s:[r for r in events if r["stage"]==s]
    finals=by("completed")
    analyzed=by("analyzed")
    ids=[r["id"] for r in by("detected")]
    terminal=Counter(r["id"] for r in finals+analyzed+by("failed"))
    timeline={}
    for event in events:
        if "id" in event:
            timeline.setdefault(event["id"],{})[event["stage"]]=event
    def stage_delay(start,end,start_field="t",end_field="t"):
        return quant([{"ms":1000*(row[end][end_field]-row[start][start_field])}
                      for row in timeline.values() if start in row and end in row],"ms")
    result=dict(detected=len(ids),completed=len(finals),analyzed=len(analyzed),
                mode=events[0].get("mode"),failures=[(r["id"],r["reason"]) for r in by("failed")],
                missing_terminal=[uid for uid in ids if not terminal[uid]],duplicate_terminal=[k for k,v in terminal.items() if v>1],
                cache_hits=len(by("cache_hit")),capture_discontinuities=len(by("capture_discontinuity")),
                underruns=sum(r["underruns"] for r in finals),sink=events[0].get("sink"),
                elapsed_seconds=events[-1]["t"]-events[0]["t"],drained=bool(by("drained")),
                model_load_ms=next((r["load_ms"] for r in by("ready")),None),
                onset_ms=quant(finals,"onset_ms"),post_end_ms=quant(finals,"post_end_ms"),
                completion_delay_ms=quant(finals,"completion_delay_ms"),tts_rtf=quant(by("synthesized"),"rtf"),
                backlog_peak=max((r["backlog"] for r in by("queued")),default=0),
                peak_rss_mib=max((r["rss_mib"] for r in by("resources")),default=0),
                process_cpu_percent=quant(by("resources"),"cpu_percent"), capture_ingest_lag_ms=quant(by("resources"),"ingest_lag_ms"))
    result["session_errors"]=[r["reason"] for r in by("session_failed")]
    device_counts = [r["device_underflows"] for r in finals if "device_underflows" in r]
    result["device_underflows"] = sum(device_counts) if device_counts else None
    clocks = by("replay_clock")
    if clocks:
        result["paced_replay"] = clocks[0].get("paced", True)
        result["replay_channel"] = clocks[0].get("channel", "mix")
        if result["mode"] == "analysis":
            result["analysis_model"] = events[0].get("asr_model","zipformer")
            result["analysis_decode_and_identity_s"] = events[-1]["t"]-clocks[0]["t"]
        if not result["paced_replay"]:
            result["capture_ingest_lag_ms"] = None
    result["speculation"]={"started":len(by("speculate")),
                           "reused":sum(r["reused"] for r in by("speculation"))}
    result["synthesis_stop_reasons"]=dict(Counter(r["stop_reason"] for r in by("synthesized") if r.get("stop_reason")))
    result["first_tts_chunk_by_clause_ms"] = {
        str(index):quant([r for r in by("clause_first_chunk") if r["clause"] == index],"elapsed_ms")
        for index in sorted({r["clause"] for r in by("clause_first_chunk")})
    }
    result["stage_ms"]={
        "speech_end_to_asr_final": stage_delay("recognized","recognized","source_end") if result.get("paced_replay", True) else None,
        "asr_final_to_identity": stage_delay("recognized","identified"),
        "identity_to_translation": stage_delay("identified","translated"),
        "translation_to_first_tts_chunk": stage_delay("translated","first_tts_chunk"),
        "first_tts_chunk_to_voiced_dac": stage_delay("first_tts_chunk","completed",end_field="first_voiced"),
    }
    gpu_log=run.with_name(run.name+"-vram.csv")
    if gpu_log.is_file():
        with gpu_log.open(encoding="utf-8-sig",newline="") as stream:
            samples=[(datetime.strptime(r[0].strip(),"%Y/%m/%d %H:%M:%S.%f").timestamp(),
                      int(r[1].split()[0]))
                     for r in csv.reader(stream) if len(r)>=3 and r[1].strip().endswith(" MiB")]
        if samples:
            baseline=samples[0][1]
            result["vram_mib"]={"initial_global":baseline,
                                "peak_global":max(used for _,used in samples),
                                "peak_delta_from_first_sample":max(used for _,used in samples)-baseline,
                                "samples":len(samples)}
            loading_epoch=events[0].get("wall_time")
            ready=by("ready")
            if loading_epoch is not None and ready:
                ready_epoch=loading_epoch+ready[0]["load_ms"]/1000
                warm=[used for t,used in samples if t>=ready_epoch]
                if warm:
                    result["vram_mib"]["ready_global_p50"]=float(np.median(warm))
                    result["vram_mib"]["ready_global_peak"]=max(warm)
    if reference and clocks:
        ref=json.loads(reference.read_text(encoding="utf-8-sig"))
        clock=clocks[0]
        if ref.get("audio_sha256"):
            if not clock.get("path"):
                raise ValueError("Replay trace lacks the source path for recording validation")
            validate_recording_reference(Path(clock["path"]), ref)
        refs=[dict(row,start=row["start"]+i*ref["duration"],end=row["end"]+i*ref["duration"])
              for i in range(clock["repeat"]) for row in ref["lines"]]
        rec=by("recognized")
        result["reference_annotation_kind"] = ref.get("annotation_kind","manual_or_fixture")
        reference_words=words(" ".join(r["text"] for r in refs))
        inferred_words=words(" ".join(r["english"] for r in rec))
        result["wer"]=edit_distance(reference_words,inferred_words)/max(1,len(reference_words)) if len(reference_words)<12000 else None
        matched=[]
        people={r["id"]:r["speaker"] for r in by("identified")}
        for row in refs:
            lo,hi=clock["epoch"]+row["start"],clock["epoch"]+row["end"]
            candidates=[(min(hi,r["source_end"])-max(lo,r["source_start"]),r) for r in rec]
            overlap,best=max(candidates,key=lambda x:x[0],default=(0,None))
            if overlap>=.5*(hi-lo) and best and best["english"]:
                matched.append((row["speaker"],people.get(best["id"],"uncertain"),best["id"]))
        labeled_speakers = sorted({r["speaker"] for r in refs if r["speaker"] is not None})
        result.update(reference_lines=len(refs),reference_coverage=len(matched)/len(refs) if refs else None,
                      distinct_matched_spans=len({m[2] for m in matched}),
                      speaker_assignments={speaker:dict(Counter(p for s,p,_ in matched if s==speaker)) for speaker in labeled_speakers})
        result["speaker_pairs"] = speaker_metrics(matched) if labeled_speakers else None
        result["reference_timing"] = reference_timing(refs,rec,{r["id"] for r in finals},clock["epoch"])
        if "scenarios" in ref and clock["repeat"]==1:
            result["scenarios"]={}
            for spec in ref["scenarios"]:
                start,end=clock["epoch"]+spec["start"],clock["epoch"]+spec["end"]
                spans=[row for row in by("detected") if start<=row["source_start"]<end]
                span_ids={r["id"] for r in spans}
                done=[row for row in finals if row["id"] in span_ids]
                source_refs=[row for row in ref["lines"] if spec["start"]<=row["start"]<spec["end"]]
                want=words(" ".join(row["text"] for row in source_refs))
                recognized_spans=[row for row in rec if row["id"] in span_ids]
                got=words(" ".join(row["english"] for row in recognized_spans))
                result["scenarios"][spec["name"]]=dict(reference_lines=len(source_refs),detected=len(spans),
                    completed=len(done),wer=edit_distance(want,got)/max(1,len(want)),post_end_ms=quant(done,"post_end_ms"),
                    reference_timing=reference_timing(source_refs,recognized_spans,{r["id"] for r in done},clock["epoch"]))
    (run/"summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    return result

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cmd=cli.add_subparsers(dest="task",required=True)
    p=cmd.add_parser("fixture")
    p.add_argument("source",type=Path)
    p.add_argument("scenario",choices=("clean","effects","rapid","overlap"))
    p.add_argument("--output-dir",type=Path)
    p=cmd.add_parser("report")
    p.add_argument("run",type=Path)
    p.add_argument("--reference",type=Path)
    p=cmd.add_parser("suite")
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p=cmd.add_parser("stereo-stress",help="Generate repeatable, labeled stereo effects over a fixture")
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--snr-db",type=float,default=-4)
    p=cmd.add_parser("init-reference",help="Create a blank annotation with a fingerprint for a game capture")
    p.add_argument("wav",type=Path)
    p=cmd.add_parser("check-reference",help="Validate an annotated game capture")
    p.add_argument("wav",type=Path)
    p.add_argument("--reference",type=Path)
    p=cmd.add_parser("subtitle-reference",help="Fingerprint a WAV and attach SRT transcript cues")
    p.add_argument("wav",type=Path)
    p.add_argument("subtitles",type=Path)
    p.add_argument("--offset",type=float,default=0,help="Clip start time within the source media in seconds")
    a=cli.parse_args()
    if a.task=="fixture":
        make(a.source,a.scenario,a.output_dir)
    elif a.task=="suite":
        suite(a.source,a.output)
    elif a.task=="stereo-stress":
        stereo_stress(a.source,a.output,a.snr_db)
    elif a.task in ("init-reference","check-reference","subtitle-reference"):
        try:
            if a.task=="init-reference":
                print(init_recording_reference(a.wav,a.wav.with_suffix(".reference.json")))
            elif a.task=="subtitle-reference":
                print(subtitle_reference(a.wav,a.subtitles,a.offset))
            else:
                reference = a.reference or a.wav.with_suffix(".reference.json")
                validate_recording_reference(a.wav,json.loads(reference.read_text(encoding="utf-8-sig")))
                print(reference)
        except (OSError, KeyError, TypeError, ValueError, wave.Error) as error:
            cli.error(str(error))
    else:
        print(json.dumps(report(a.run,a.reference),indent=2))

