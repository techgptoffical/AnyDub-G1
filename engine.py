"""LiveDub bounded online pipeline. A final ASR span owns exactly one playback outcome."""
import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import queue
import re
import sqlite3
import threading
import time
import uuid

import numpy as np
import psutil
import soundfile as sf
import webrtcvad

from audio_io import FRAME, RATE, live_frames, replay_frames
from player import Player
from characters import Characters
from fetch_models import CINEMATIC_ROOT, DATA_ROOT
from language import EnglishASR, HindiMT
from voices import Kokoro, level
from contextlib import ExitStack, closing
from text_norm import asr_to_sentence, tts_clauses
from tempo import catch_up_speed, wsola

DEFAULT_MT_RELATIVE = Path("assets/mt-llm/gemma-4-E4B-it-Q4_K_M.gguf")
DEFAULT_MT_MODEL = CINEMATIC_ROOT/DEFAULT_MT_RELATIVE

class Trace:
    def __init__(self, out):
        self.out = out
        out.mkdir(parents=True, exist_ok=False)
        self.file = (out/"trace.jsonl").open("x", encoding="utf-8", buffering=1)
        self.lock = threading.Lock()

    def __call__(self, stage, uid=None, **fields):
        row = dict(t=time.perf_counter(), stage=stage, **fields)
        if uid is not None:
            row["id"] = uid
        with self.lock:
            self.file.write(json.dumps(row, ensure_ascii=False) + "\n")


@dataclass
class Line:
    uid: str
    start: float
    end: float
    english: str
    previous: str
    identity: object
    tentative: object


class Cache:
    def __init__(self, db):
        self.db = db
        with closing(sqlite3.connect(db)) as con, con:
            con.execute("""CREATE TABLE IF NOT EXISTS audio(key TEXT PRIMARY KEY, hindi TEXT,
                        rate INTEGER, pcm BLOB, used REAL)""")

    def get(self, key):
        with closing(sqlite3.connect(self.db)) as con, con:
            row = con.execute("SELECT hindi,rate,pcm FROM audio WHERE key=?",(key,)).fetchone()
            if row:
                con.execute("UPDATE audio SET used=? WHERE key=?", (time.time(),key))
                return row[0], row[1], np.frombuffer(row[2],"<i2").astype("float32")/32768

    def put(self,key,hindi,rate,y):
        pcm = np.round(np.clip(y,-1,0.99996)*32768).astype("<i2").tobytes()
        with closing(sqlite3.connect(self.db)) as con, con:
            con.execute("INSERT OR REPLACE INTO audio VALUES(?,?,?,?,?)", (key,hindi,rate,pcm,time.time()))
            total = con.execute("SELECT sum(length(pcm)) FROM audio").fetchone()[0]
            if total > 128*2**20:
                for k,size in con.execute("SELECT key,length(pcm) FROM audio ORDER BY used").fetchall():
                    con.execute("DELETE FROM audio WHERE key=?", (k,))
                    total -= size
                    if total < 112*2**20:
                        break


class LiveDub:
    def __init__(self, game, mode, state, trace, stop, services, sink="device", gain=.85,
                 performance="balanced", save_audio=False, no_cache=False, mt_model=None,
                 maya_capacity=1024, maya_depth_dtype=None, maya_inline_rows=None, detector="webrtc",
                 serial_gpu_load=False, speculation="off", asr_decoder="greedy_search", speaker_evidence="full",
                 split_clauses=True, asr_model="zipformer", maya_precision="int8", asr_refine="off"):
        self.game, self.mode, self.trace, self.stop = game,mode,trace,stop
        self.maya_precision = maya_precision
        self.refiner = None
        self.refine_pool = ThreadPoolExecutor(1, thread_name_prefix="asr-refine")
        if asr_refine != "off":
            # Second-pass GPU recognition of finished lines (asr_refiner.py; evidence/asr-refine-20261202).
            from asr_refiner import refiner_server
            self.refiner = services.enter_context(refiner_server(asr_refine,trace.out/"asr-refiner.log"))
            trace("asr_refiner_ready",profile=asr_refine,version=self.refiner.version)
        # "shadow" = shadow-recognizer speculation. Off by default: on a 4-core i3 its CPU cost caused 29
        # playback underruns and a worse p95 (evidence/suite-shadow-asr-1); measure again on faster CPUs.
        # Speculation needs the GPU translator; CPU modes keep their original behaviour.
        self.speculation = speculation if mode == "gpu" else "off"
        self.ducker = None  # set by run_session for live game capture
        self.sink,self.gain,self.save_audio = sink,gain,save_audio
        state.mkdir(parents=True,exist_ok=True)
        self.cache = None if no_cache or mode == "analysis" else Cache(state/"livedub.sqlite")
        self.services = services
        self.history = deque(maxlen=2)
        if mode == "gpu":
            self.mt, self.tts = self.start_gpu_services(mt_model, maya_capacity, maya_depth_dtype, maya_inline_rows,
                                                       serial_gpu_load)
        else:
            self.mt = HindiMT() if mode=="local" else None
            self.tts = Kokoro(threads=2 if performance=="balanced" else 1) if mode=="local" else None
        self.people = Characters(state/"livedub.sqlite",game,getattr(self.tts,"palette",None))
        self.asr = EnglishASR(decoder=asr_decoder,model=asr_model)
        self.asr_decoder = asr_decoder
        self.speaker_evidence = speaker_evidence
        self.split_clauses = split_clauses
        # Second recognizer instance: sherpa streams on one model are not decoded from two threads here.
        self.shadow_asr = EnglishASR(decoder=asr_decoder,model=asr_model) if mode == "gpu" and speculation == "shadow" else None
        if detector == "silero":
            from speech_activity import SileroVad
            self.vad = SileroVad()
        else:
            self.vad = webrtcvad.Vad(2)
        # Kokoro output peaks near 0.5-0.7 FS; a fixed make-up gain replaces whole-line normalisation.
        self.tts_gain = getattr(self.tts,"gain",1.4)
        self.jobs, self.outputs = queue.Queue(10),queue.Queue(4)
        self.slots = threading.BoundedSemaphore(10)
        self.previous = ""
        self.sequence = 0
        self.identity_pool = ThreadPoolExecutor(1, thread_name_prefix="character")
        self.shadow_pool = ThreadPoolExecutor(1, thread_name_prefix="shadow-asr")
        self.mt_pool = ThreadPoolExecutor(1, thread_name_prefix="translate")
        # Partial-line pre-translation only exists for the context-free CPU translator.
        self.allow_precompute = performance == "balanced" and mode == "local"
        self.pending_mt = None
        self.workers = [threading.Thread(target=self.synthesize)]
        self.rec = None
        if mode != "analysis":
            self.workers.append(threading.Thread(target=self.playback))
            # Use a shorter cushion for Maya's streaming output.
            self.player = Player(prebuffer_s=.06 if mode=="gpu" else .12,sink=sink)
            self.services.callback(self.player.close)
        if mode == "gpu":
            self.rewarm()

    def start_gpu_services(self, mt_model, maya_capacity, maya_depth_dtype, maya_inline_rows, serial):
        """Start the translator and streaming voice using the requested startup order."""
        from dub_mt import DubMT
        from maya_voice import MayaVoice, maya_server
        from veena import server
        gemma = mt_model or DEFAULT_MT_MODEL
        if not gemma.is_file():
            raise FileNotFoundError(gemma)
        managers = {"mt": server(self.trace.out/"translator.log",gemma,("-ot","per_layer_token_embd=CPU"),stop=self.stop),
                    "tts": maya_server(self.trace.out/"voice.log",capacity=maya_capacity,depth_dtype=maya_depth_dtype,
                                       inline_rows=maya_inline_rows,stop=self.stop,precision=getattr(self,"maya_precision","int8"))}

        def warm_voice(port):
            if self.stop.is_set():
                raise InterruptedError("Dubbing startup cancelled")
            start = time.perf_counter()
            voice = MayaVoice(port,maya_capacity,maya_depth_dtype,maya_inline_rows,getattr(self,"maya_precision","int8"))
            self.services.callback(voice.close)
            if sum(len(chunk) for chunk in voice.chunks("ठीक है।",voice.palette["lower"][0])) == 0:
                raise RuntimeError("Maya returned no Hindi warm-up audio")
            self.trace("voice_warmed",load_ms=(time.perf_counter()-start)*1000)
            return voice

        if serial:
            tts = warm_voice(self.services.enter_context(managers["tts"]))
            translator_url = self.services.enter_context(managers["mt"])
        else:
            results, errors = {}, {}
            def enter(name, cm):
                try:
                    results[name] = cm.__enter__()
                except Exception as ex:
                    errors[name] = ex
            threads = [threading.Thread(target=enter,args=item) for item in managers.items()]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            for name in results:
                self.services.push(managers[name].__exit__)
            if self.stop.is_set():
                raise InterruptedError("Dubbing startup cancelled")
            if errors:
                raise RuntimeError(f"GPU services failed: {errors}")
            translator_url = results["mt"]
            tts = warm_voice(results["tts"])
        model_info = gemma.stat()
        version = f"{gemma.resolve()}:{model_info.st_size}:{model_info.st_mtime_ns}:dub-v1"
        mt = DubMT(translator_url,version)
        mt.translate("Warm up.")
        return mt, tts

    def label(self, speaker, voice):
        if speaker == "uncertain":
            return "Unknown speaker"
        gender = self.tts.gender(voice) if hasattr(self.tts,"gender") else None
        who = f"Character {speaker}"
        return f"{who} ({gender})" if gender else who

    def translate(self, english, label, history):
        """Pure: the caller decides when the line enters the dialogue history."""
        if hasattr(self.mt,"messages"):
            return self.mt.translate(english,"\n".join(f"{w}: {t}" for w,t in history),label)
        return self.mt.translate(english)

    def speculate(self, identity, text):
        """Runs on the MT thread during the end-of-line silence. Returns what it assumed, so the commit can verify."""
        english = text.result()
        if not english:
            raise ValueError("Shadow recognizer returned no text")
        speaker,voice,_ = self.people.assign(identity.result(),persist=False)
        label,history = self.label(speaker,voice),tuple(self.history)
        return history,label,english,self.translate(asr_to_sentence(english),label,history)

    def synthesize(self):
        while (line := self.jobs.get()) is not None:
            playing = None
            try:
                speaker,voice,score = line.identity.result()
                self.trace("identified",line.uid,speaker=speaker,voice=voice,similarity=score)
                if self.mode == "analysis":
                    self.trace("analyzed",line.uid)
                    continue
                english,label = asr_to_sentence(line.english),self.label(speaker,voice)
                context = tuple(self.history) if self.mode == "gpu" else line.previous
                key = hashlib.sha256(json.dumps([self.game,speaker,voice,self.versions(),context,
                                                 line.english],ensure_ascii=False).encode()).hexdigest()
                cached = self.cache.get(key) if self.cache else None
                if cached:
                    hindi,rate,y = cached
                    self.history.append((label,english))
                    self.trace("cache_hit",line.uid,hindi=hindi)
                    utterance = self.player.open(rate,self.gain)
                    utterance.push(y)
                    utterance.close()
                    self.outputs.put((line,utterance))
                    playing = utterance
                elif self.mode=="cache":
                    self.trace("failed",line.uid,reason="cache_miss")
                    continue
                else:
                    hindi,spec = None,line.tentative
                    if isinstance(spec,dict):
                        try:
                            history,assumed,text,result = spec["translation"].result()
                            if text == line.english and history == tuple(self.history) and assumed == label:
                                hindi = result
                            elif text != line.english:
                                self.trace("speculation_text_mismatch",line.uid,shadow=text)
                        except Exception as ex:
                            self.trace("speculation_failed",line.uid,reason=repr(ex))
                        self.trace("speculation",line.uid,reused=hindi is not None)
                    elif spec and not isinstance(spec,dict) and spec[0] == line.english:
                        hindi = spec[1].result()
                    if hindi is None:
                        hindi = self.mt_pool.submit(self.translate,english,label,tuple(self.history)).result()
                    self.history.append((label,english))
                    self.trace("translated",line.uid,hindi=hindi)
                    t0 = time.perf_counter()
                    chunks = [] if self.cache or self.save_audio else None
                    samples_generated = 0
                    rate = self.tts.rate
                    # Continuous dialogue: a line that must wait behind the one still playing is generated in full
                    # (Maya runs ~4x real time) and compressed (pitch-preserving WSOLA) so the dub catches up; a line
                    # that is hopelessly late is skipped and recorded, never dropped silently.
                    lag = time.perf_counter()-line.end
                    if self.mode == "gpu" and lag > self.STALE_DROP_S:
                        self.trace("dropped_stale",line.uid,english=line.english,lag_ms=1000*lag)
                        continue
                    speed = catch_up_speed(lag) if self.mode == "gpu" and self.player.busy() else 1.0
                    held = [] if speed > 1.0 else None
                    # Streamed lines are levelled per chunk with a fixed gain so loudness cannot pump.
                    utterance = self.player.open(rate,self.gain)
                    try:
                        for chunk in self.clause_chunks(line.uid,hindi,voice):
                            chunk = np.asarray(chunk,dtype=np.float32)
                            if not chunk.size:
                                continue
                            if not np.isfinite(chunk).all():
                                raise ValueError("Voice produced invalid PCM")
                            chunk = np.clip(chunk*self.tts_gain,-.97,.97)
                            if not samples_generated:
                                self.trace("first_tts_chunk",line.uid,elapsed_ms=(time.perf_counter()-t0)*1000)
                            if held is not None:
                                held.append(chunk)
                            else:
                                utterance.push(chunk)
                                if not samples_generated:
                                    self.outputs.put((line,utterance))
                                    playing = utterance
                            samples_generated += len(chunk)
                            if chunks is not None:
                                chunks.append(chunk)
                        if held:
                            fast = wsola(np.concatenate(held),speed,rate)
                            utterance.push(fast)
                            self.outputs.put((line,utterance))
                            playing = utterance
                            self.trace("tempo",line.uid,speed=speed,lag_ms=1000*lag,
                                       seconds=samples_generated/rate,played_seconds=len(fast)/rate)
                    except Exception as ex:
                        utterance.error = ex
                        raise
                    finally:
                        utterance.close()
                    if not samples_generated:
                        raise ValueError("Voice produced no audio")
                    if chunks is not None:
                        y = np.concatenate(chunks)
                    self.trace("synthesized",line.uid,rtf=(time.perf_counter()-t0)/(samples_generated/rate),
                               stop_reason=getattr(self.tts,"stop_reason",None))
                    if self.cache:
                        try:
                            self.cache.put(key,hindi,rate,y)
                        except sqlite3.Error as ex:
                            self.trace("cache_write_error",line.uid,reason=repr(ex))
                if self.save_audio:
                    try:
                        sf.write(self.trace.out/(line.uid+".wav"),y,rate)
                    except (OSError,RuntimeError) as ex:
                        self.trace("audio_export_error",line.uid,reason=repr(ex))
            except Exception as ex:
                if playing is None:
                    self.trace("failed",line.uid,reason=repr(ex))
            finally:
                self.slots.release()
        if self.mode != "analysis":
            self.outputs.put(None)

    def clause_chunks(self, uid, hindi, voice):
        """Long lines are voiced clause by clause so the first clause starts sooner (GPU voice only).
        Each clause must reach the voice's own end-of-speech marker, as for a whole line."""
        clauses = tts_clauses(hindi) if self.mode == "gpu" and self.split_clauses else [hindi]
        if len(clauses) > 1:
            self.trace("clauses",uid,count=len(clauses),lengths=[len(c) for c in clauses])
        if len(clauses) == 1:
            yield from self.tts.chunks(hindi,voice)
            return
        for index, clause in enumerate(clauses, start=1):
            started = time.perf_counter()
            samples = 0
            for chunk in self.tts.chunks(clause,voice):
                if len(chunk) and not samples:
                    self.trace("clause_first_chunk",uid,clause=index,chars=len(clause),
                               elapsed_ms=(time.perf_counter()-started)*1000)
                samples += len(chunk)
                yield chunk
            if not samples:
                raise ValueError(f"Voice produced no audio for clause {index}")
            self.trace("clause_complete",uid,clause=index,samples=samples,
                       total_ms=(time.perf_counter()-started)*1000)

    # Under game music the fixed 360 ms rule merged ~11 s of GTA V dialogue into one span (evidence/gta5-live-3).
    # Long spans end at progressively shorter pauses; ordinary lines keep 360 ms.
    ENDPOINTS = ((10.0,.12),(5.0,.22),(0.0,.36))

    def endpoint_s(self, rec, at):
        duration = at-rec["onset"]
        return next(silence for start,silence in self.ENDPOINTS if duration >= start)

    def versions(self):
        recognizer = EnglishASR.__name__ if self.asr_decoder == "greedy_search" else self.asr_decoder
        versions = [recognizer, getattr(self.mt,"version",HindiMT.version),
                    getattr(self.tts,"version",Kokoro.version), "stream-gain-v1"]
        if self.mode == "gpu" and not self.split_clauses:
            versions.append("whole-line-voice")
        return versions

    def playback(self):
        while (item := self.outputs.get()) is not None:
            line,utterance = item
            try:
                self.trace("playback_submitted",line.uid,sink=self.sink,pending=self.outputs.qsize())
                if self.ducker:
                    self.ducker.duck()
                try:
                    first,end,underruns = self.player.wait(utterance,120)
                finally:
                    if self.ducker:
                        self.ducker.unduck()
                self.trace("completed",line.uid,first_voiced=first,playback_end=end,source_start=line.start,
                           source_end=line.end,onset_ms=(first-line.start)*1000,post_end_ms=(first-line.end)*1000,
                           completion_delay_ms=(end-line.end)*1000,underruns=underruns,sink=self.sink,
                           **({"device_underflows":utterance.device_underflows} if self.sink=="device" else {}))
            except Exception as ex:
                self.trace("failed",line.uid,reason=repr(ex))

    def begin(self, pre):
        self.sequence += 1
        uid = f"line-{self.sequence:06}"
        onset = next(at for _,at,voiced in pre if voiced)
        self.rec = dict(uid=uid,onset=onset,last=onset,stream=self.asr.stream(),buffers=[],partial="",
                        revision=onset,tentative=None,precomputed="",frames=0,specs=0,audio=[],audio_frames=0)
        self.trace("detected",uid,source_start=onset)
        for raw,at,voiced in pre:
            self.advance(raw,at,voiced)

    def advance(self, raw, at, voiced):
        r = self.rec
        samples = raw.astype("float32") / 32768
        if voiced:
            r["last"] = at + len(raw)/RATE
        # Keep bounded speaker evidence while the online recognizer consumes the full line.
        if r["frames"] < 8*RATE and (self.speaker_evidence == "full" or voiced):
            r["buffers"].append(samples)
            r["frames"] += len(samples)
        # Whole-line audio (bounded) for early-final reopen, the shadow recognizer and the GPU second pass.
        if self.speculation != "off" or self.refiner is not None:
            if r["audio_frames"] < self.SHADOW_MAX_S*RATE:
                r["audio"].append(samples)
            r["audio_frames"] += len(samples)
        if r.get("early") is not None and voiced:
            self.reopen_asr(r)
        if r.get("early") is None:
            partial = self.asr.feed(r["stream"],samples)
        else:
            partial = r["partial"]
        if partial != r["partial"]:
            r["partial"],r["revision"] = partial,at
            self.trace("partial",r["uid"],text=partial)
        if (self.mt and self.allow_precompute and not voiced and len(partial.split())>=3
                and at-r["revision"] > .12 and partial != r["precomputed"] and self.jobs.empty()
                and (self.pending_mt is None or self.pending_mt.done())):
            self.pending_mt = self.mt_pool.submit(self.mt.translate,partial)
            r["tentative"] = partial,self.pending_mt
            r["precomputed"] = partial
        if (self.refiner is not None and not voiced and at-r["last"] >= self.REFINE_AFTER_S and r["audio"]
                and r["audio_frames"] < self.SHADOW_MAX_S*RATE
                and (r.get("refine_raw") is None or r["refine_raw"][0] != r["last"])):
            stale = r.get("refine_raw")
            if stale is not None:
                stale[1].cancel()  # never queue stale audio ahead of the request that matters (suite p95 2.7 s)
            r["refine_raw"] = (r["last"],self.refine_pool.submit(self.refiner.recognize,np.concatenate(r["audio"])))
        if (self.speculation=="early" and r.get("early") is None and not voiced and partial
                and at-r["last"] >= self.EARLY_FINAL_AFTER_S and r["specs"] < 3 and r["audio_frames"] < self.SHADOW_MAX_S*RATE):
            # The streaming transducer withholds its last word(s) until the lookahead is flushed. Finalize the main
            # recognizer 200 ms into the silence (the 360 ms endpoint still decides the line boundary); if speech
            # resumes, reopen_asr() rebuilds it from the buffered line audio, so no words are lost.
            t0 = time.perf_counter()
            text = self.asr.finish(r["stream"])
            r["early"] = dict(last=r["last"],text=text)
            r["partial"] = partial = text
            self.trace("early_final",r["uid"],text=text,decode_ms=(time.perf_counter()-t0)*1000)
            if self.refiner is not None:
                # Re-decode the same audio on the GPU now; finish() (160 ms later) and the speculation use it.
                r["early"]["refined"] = self.refine_pool.submit(self.refine_text,r["uid"],np.concatenate(r["audio"]),text,
                                                                self.current_raw(r))
            if (text or self.refiner is not None) and self.jobs.empty() and (self.pending_mt is None or self.pending_mt.done()):
                ready = r["early"].get("refined")
                if ready is None:
                    ready = Future()
                    ready.set_result(text)
                identity = self.identity_pool.submit(self.people.analyze,np.concatenate(r["buffers"]))
                self.pending_mt = self.mt_pool.submit(self.speculate,identity,ready)
                r["tentative"] = dict(last=r["last"],identity=identity,translation=self.pending_mt)
                r["specs"] += 1
                self.trace("speculate",r["uid"],partial=text)
        spec = r["tentative"] if isinstance(r["tentative"],dict) else None
        if (self.speculation=="shadow" and not voiced and partial and at-r["last"] >= self.SPECULATE_AFTER_S
                and r["specs"] < 3 and r["audio_frames"] < self.SHADOW_MAX_S*RATE
                and self.jobs.empty() and (self.pending_mt is None or self.pending_mt.done())
                and (spec is None or spec["last"] != r["last"])):
            # The streaming transducer withholds its last word(s) until its lookahead is flushed, so the live
            # partial never equals the final text. A separate shadow recognizer decodes a copy of the line with
            # the same flush; the main recognizer is untouched, and the commit reuses this only on an exact match.
            text = self.shadow_pool.submit(self.shadow_text,np.concatenate(r["audio"]))
            identity = self.identity_pool.submit(self.people.analyze,np.concatenate(r["buffers"]))
            self.pending_mt = self.mt_pool.submit(self.speculate,identity,text)
            r["tentative"] = dict(last=r["last"],identity=identity,translation=self.pending_mt)
            r["specs"] += 1
            self.trace("speculate",r["uid"],partial=partial)

    SHADOW_MAX_S = 20
    SPECULATE_AFTER_S = .16
    # 120 ms cut the voiced tail of "bridge" (evidence/suite-early-final-1); 200 ms leaves room for soft endings.
    EARLY_FINAL_AFTER_S = .20

    FILLERS = frozenset("mm mmm hmm hm mhm mm-hmm uh-huh uh um umm ah oh eh er yeah yep yes no huh".split())

    # A dub more than 8 s behind its English no longer matches the scene (it would speak over later dialogue).
    STALE_DROP_S = 8.0

    def rewarm(self):
        """Touch every GPU model once after all of them have loaded.

        Loading Gemma after Maya's warm-up briefly needs more VRAM than the card has, so Windows evicts the idle
        Maya; the first real line then took 7.8 s inside Maya (evidence/suite-refine-fp16-warm-20261202, voice.log).
        One more short pass after loading pages everything back in before dialogue starts."""
        timings = {}
        t = time.perf_counter()
        for attempt in range(4):
            # Paging an evicted Maya back in can exceed its 8 s queue deadline (live GTA V, 2026-12-02); the pages
            # keep arriving, so retrying succeeds instead of failing the whole session.
            try:
                if not sum(len(c) for c in self.tts.chunks("मीरा, सात बजे पुल के पास मिलना।",self.tts.palette["lower"][0])):
                    raise RuntimeError("Maya returned no audio after loading")
                break
            except RuntimeError as ex:
                if attempt == 3 or "503" not in str(ex):
                    raise
                self.trace("rewarm_retry",attempt=attempt+1,reason=str(ex)[:120])
        timings["voice_ms"] = 1000*(time.perf_counter()-t)
        if self.refiner is not None:
            t = time.perf_counter()
            self.refiner.recognize(np.zeros(RATE,np.float32))
            timings["refiner_ms"] = 1000*(time.perf_counter()-t)
        t = time.perf_counter()
        self.mt.translate("Ready.")
        timings["translator_ms"] = 1000*(time.perf_counter()-t)
        self.trace("rewarmed",**timings)

    def refine_text(self, uid, audio, fallback, raw=None):
        """GPU second pass for a finished line; the streaming text is kept if the refiner fails or the line is too long.

        raw: an already running `refiner.recognize` future (started REFINE_AFTER_S into the silence).

        When the streaming recognizer heard nothing (breaths, grunts, music), Parakeet tends to invent fillers
        ("Mm-hmm.", "Yeah.", "No") that would be dubbed as fake lines (evidence/sintel-refine-20261202). Such spans
        are accepted only with at least two non-filler words ("Come on!" passes, "Mm-hmm." does not)."""
        if raw is None and len(audio) >= self.SHADOW_MAX_S*RATE:
            return fallback
        try:
            text,ms = raw.result() if raw is not None else self.refiner.recognize(audio)
        except Exception as ex:
            self.trace("asr_refine_failed",uid,reason=repr(ex))
            return fallback
        if not fallback.strip():
            content = [w for w in re.findall(r"[a-z']+",text.lower()) if w not in self.FILLERS]
            if len(content) < 2:
                self.trace("asr_refine_suppressed",uid,text=text,gpu_ms=ms)
                return fallback
        self.trace("asr_refined",uid,text=text,gpu_ms=ms)
        return text or fallback

    # Start the GPU second pass together with early-final (one pass per line). Starting at 120 ms improved p50
    # (836 -> 739 ms) but overlapped Maya on the GPU and blew up the tail (p95 1.1 -> 3.0 s, p99 4.7 s):
    # evidence/suite-refine-fp16-early2-20261202 vs suite-refine-fp16-20261202.
    REFINE_AFTER_S = .20

    @staticmethod
    def current_raw(r):
        raw = r.get("refine_raw")
        return raw[1] if raw is not None and raw[0] == r["last"] else None

    def reopen_asr(self, r):
        """Speech resumed after an early finalize: rebuild the recognizer from the buffered line audio."""
        t0 = time.perf_counter()
        r["stream"] = self.asr.stream()
        r["partial"] = self.asr.feed(r["stream"],np.concatenate(r["audio"][:-1])) if len(r["audio"]) > 1 else ""
        r["early"] = None
        self.trace("asr_reopened",r["uid"],decode_ms=(time.perf_counter()-t0)*1000)

    def shadow_text(self, audio):
        """Final-equivalent transcript of a copy of the line, on its own recognizer instance and thread."""
        t0 = time.perf_counter()
        stream = self.shadow_asr.stream()
        self.shadow_asr.feed(stream,audio)
        text = self.shadow_asr.finish(stream)
        self.trace("shadow_asr",text=text,decode_ms=(time.perf_counter()-t0)*1000,audio_s=len(audio)/RATE)
        return text

    def finish(self):
        r,self.rec = self.rec,None
        if r is None:
            return
        try:
            streaming = r["early"]["text"] if r.get("early") is not None else self.asr.finish(r["stream"])
            final = streaming
            if self.refiner is not None:
                refined = (r.get("early") or {}).get("refined")
                final = refined.result() if refined is not None else self.refine_text(
                    r["uid"],np.concatenate(r["audio"]),streaming,self.current_raw(r))
            self.trace("recognized",r["uid"],english=final,streaming=streaming,source_start=r["onset"],source_end=r["last"])
            if not final:
                self.trace("failed",r["uid"],reason="speech_detected_empty_asr")
                return
            previous,self.previous = self.previous,final
            if not self.slots.acquire(blocking=self.mode == "analysis"):
                self.trace("failed",r["uid"],reason="processing_backlog_limit",backlog=self.jobs.qsize())
                return
            try:
                spec = r["tentative"] if isinstance(r["tentative"],dict) else None
                if spec and spec["last"] == r["last"]:
                    def finalize_identity():
                        return self.people.assign(spec["identity"].result())
                    identity = self.identity_pool.submit(finalize_identity)
                else:
                    identity = self.identity_pool.submit(self.people.identify,np.concatenate(r["buffers"]))
                line = Line(r["uid"],r["onset"],r["last"],final,previous,identity,r["tentative"])
                self.jobs.put_nowait(line)
            except Exception:
                self.slots.release()
                raise
            self.trace("queued",r["uid"],backlog=self.jobs.qsize())
        except Exception as ex:
            self.trace("failed",r["uid"],reason=repr(ex))

    def run(self, frames):
        proc = psutil.Process()
        proc.cpu_percent()
        for worker in self.workers:
            worker.start()
        pre = deque(maxlen=8)
        next_sample = 0
        try:
            for raw,at in frames:
                if raw is None:
                    if hasattr(self.vad,"reset"):
                        self.vad.reset()
                    if self.rec:
                        self.trace("failed",self.rec["uid"],reason="capture_discontinuity")
                        self.rec = None
                    pre.clear()
                    continue
                if self.ducker:
                    # Capture is post session-volume (evidence/duck-check-3): undo our own ducking exactly.
                    raw = self.ducker.compensate(raw,at)
                voiced = self.vad.is_speech(raw.tobytes(),RATE)
                if self.rec is None:
                    pre.append((raw,at,voiced))
                    if sum(x[2] for x in pre) >= 2:
                        self.begin(pre)
                        pre.clear()
                else:
                    self.advance(raw,at,voiced)
                    if at-self.rec["last"] >= self.endpoint_s(self.rec,at):
                        self.finish()
                if time.perf_counter() >= next_sample:
                    self.trace("resources",rss_mib=proc.memory_info().rss/2**20,cpu_percent=proc.cpu_percent(),
                               backlog=self.jobs.qsize(),playback_pending=self.outputs.qsize(),
                               ingest_lag_ms=1000*(time.perf_counter()-at-len(raw)/RATE))
                    next_sample = time.perf_counter()+2
        finally:
            self.finish()
            self.jobs.put(None)
            for worker in self.workers:
                worker.join()
            self.identity_pool.shutdown()
            self.refine_pool.shutdown()
            self.shadow_pool.shutdown()
            self.mt_pool.shutdown()

def run_session(args, stop=None, callback=None):
    stop = stop or threading.Event()
    out = args.output or DATA_ROOT/"runs"/str(uuid.uuid4())
    state = args.state or (out/"state" if args.mode == "analysis" else DATA_ROOT/"state")
    trace = Trace(out)
    t0 = time.perf_counter()
    try:
        no_cache = args.mode == "analysis" or getattr(args,"no_cache",False)
        if args.mode == "cache" and no_cache:
            raise ValueError("Cache-only mode requires the cache")
        mt_model = getattr(args,"mt_model",None)
        capacity = getattr(args,"maya_capacity",1024)
        depth_dtype = getattr(args,"maya_depth_dtype",None)
        inline_rows = getattr(args,"maya_inline_rows",None)
        detector = getattr(args,"vad","webrtc")
        serial = getattr(args,"serial_gpu_load",False)
        speculation = getattr(args,"speculation","early")
        asr_decoder = getattr(args,"asr_decoder","greedy_search")
        asr_model = getattr(args,"asr_model","zipformer")
        speaker_evidence = getattr(args,"speaker_evidence","full")
        split_clauses = not getattr(args,"whole_line_voice",False)
        maya_precision = getattr(args,"maya_precision","int8")
        asr_refine = getattr(args,"asr_refine","off")
        voice_deadline = None
        if args.mode == "gpu":
            from maya_voice import queue_deadline_ms
            voice_deadline = queue_deadline_ms()
        sink = "clock" if args.mode == "analysis" else args.sink
        trace("loading",game=args.game,mode=args.mode,sink=sink,cache_enabled=not no_cache,wall_time=time.time(),
              mt_model=str(mt_model) if mt_model else None,maya_capacity=capacity if args.mode=="gpu" else None,
              maya_depth_dtype=depth_dtype,maya_inline_rows=inline_rows,vad=detector,serial_gpu_load=serial,
              speculation=speculation if args.mode == "gpu" else "off",asr_decoder=asr_decoder,asr_model=asr_model,
              speaker_evidence=speaker_evidence,split_clauses=split_clauses if args.mode == "gpu" else None,
              maya_first_audio_deadline_ms=voice_deadline,maya_precision=maya_precision if args.mode == "gpu" else None,asr_refine=asr_refine)
        with ExitStack() as services:
            engine = LiveDub(args.game,args.mode,state,trace,stop,services,sink,args.gain,args.performance,
                             args.save_audio,no_cache,mt_model,capacity,depth_dtype,inline_rows,detector,serial,speculation,
                             asr_decoder,speaker_evidence,split_clauses,asr_model,maya_precision,asr_refine)
            trace("ready",load_ms=1000*(time.perf_counter()-t0))
            if sink == "device":
                try:
                    from ducker import own_output_state
                    output_state = own_output_state()
                    if output_state and (output_state[0] or output_state[1] < .05):
                        trace("output_muted",muted=output_state[0],volume=output_state[1])
                        print("WARNING: Windows has this program's audio muted or at 0 % in the volume mixer. "
                              "The Hindi dub will be silent until it is unmuted.",flush=True)
                except Exception as ex:
                    trace("output_state_unknown",reason=repr(ex))
            if callback:
                callback(out)
            if args.pid is not None:
                try:
                    from ducker import process_output_states
                    sessions = process_output_states(args.pid)
                    if sessions and all(s["muted"] or s["volume"] < .01 for s in sessions):
                        trace("capture_input_muted",pid=args.pid,sessions=sessions)
                        print("The selected game's Windows audio session is muted or nearly silent.",flush=True)
                except Exception as ex:
                    trace("capture_mixer_unavailable",pid=args.pid,reason=repr(ex))
                level = 1 if args.mode == "analysis" else getattr(args,"duck_level",0.35)
                if level < 1:
                    from ducker import Ducker
                    engine.ducker = Ducker(args.pid,level=level,trace=trace)
                    services.callback(engine.ducker.close)
                frames = live_frames(args.pid,stop,trace)
            else:
                frames = replay_frames(args.wav,stop,trace,args.repeat, paced=not getattr(args,"fast_replay",False),
                                       channel=getattr(args,"replay_channel","mix"))
            engine.run(frames)
        trace("drained")
    except InterruptedError as ex:
        if not stop.is_set():
            trace("session_failed",reason=repr(ex))
            raise
        trace("startup_cancelled")
    except Exception as ex:
        trace("session_failed",reason=repr(ex))
        raise
    finally:
        trace.file.close()
    return out

def parser():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--pid",type=int)
    src.add_argument("--wav",type=Path)
    p.add_argument("--game",required=True)
    p.add_argument("--mode",required=True,choices=("local","gpu","cache","analysis"))
    p.add_argument("--sink",choices=("clock","device"),default="device")
    p.add_argument("--state",type=Path,help="Character state directory (analysis uses an isolated directory by default)")
    p.add_argument("--output",type=Path)
    p.add_argument("--gain",type=float,default=.85)
    p.add_argument("--performance",choices=("balanced","game-first"),default="game-first")
    p.add_argument("--save-audio",action="store_true")
    p.add_argument("--no-cache",action="store_true",help="Run translation and synthesis for every line")
    p.add_argument("--mt-model",type=Path,help="Override the Gemma GGUF in GPU mode")
    p.add_argument("--maya-capacity",type=int,choices=(512,1024),default=1024)
    p.add_argument("--maya-depth-dtype",choices=("fp16","bf16","fp32"))
    p.add_argument("--maya-inline-rows",type=int,choices=(32,64,128))
    # int8 keeps game + Maya + Gemma inside 16 GB (evidence/vram-pressure-int8-lazy-20261202); bf16 is the
    # original-weights reference. Listening approval of int8: evidence/panel-int8-20261202.
    p.add_argument("--maya-precision",choices=("int8","bf16"),default="int8")
    # GPU second pass on finished lines (film mix WER 29.8 % -> 9.5 % fp32 / 13.1 % fp16). Off until a live game
    # confirms the VRAM budget: fp32 costs 3.1 GB, fp16 1.5 GB.
    p.add_argument("--asr-refine",choices=("off","parakeet-fp32","parakeet-fp16"),default="off")
    p.add_argument("--whole-line-voice",action="store_true",
                   help="Benchmark GPU voice synthesis without splitting long lines into clauses")
    p.add_argument("--vad",choices=("webrtc","silero"),default="webrtc")
    p.add_argument("--asr-decoder",choices=("greedy_search","modified_beam_search"),default="greedy_search")
    p.add_argument("--asr-model",choices=("zipformer","nemotron"),default="zipformer",
                   help="Nemotron is a CPU analysis candidate and needs its separate model files")
    p.add_argument("--speaker-evidence",choices=("full","voiced"),default="full",
                   help="Compare full-span speaker embeddings with embeddings from VAD-positive frames")
    p.add_argument("--fast-replay",action="store_true",help="Run an analysis WAV replay without playback pacing")
    p.add_argument("--replay-channel",choices=("mix","left","right","center"),default="mix",
                   help="Analyze a stereo recording's downmix, channels or experimental center focus")
    p.add_argument("--serial-gpu-load",action="store_true",help="Warm Maya before loading Gemma")
    p.add_argument("--duck-level",type=float,default=0.35,
                   help="game volume while a Hindi line plays (live --pid only); 1 disables ducking")
    # early = best measured on this PC (evidence/suite-early200-1): p50 656 ms, p95 1085 ms, 0 underruns.
    p.add_argument("--speculation",choices=("off","early","shadow"),default="early",
                   help="shadow: translate during the end-of-line silence from a shadow recognizer (CPU-heavy)")
    p.add_argument("--repeat",type=int,default=1)
    return p

if __name__=="__main__":
    cli = parser()
    args = cli.parse_args()
    if not 0 <= args.gain <= 1 or args.repeat < 1:
        raise SystemExit("Gain must be 0–1 and repeat must be positive")
    if args.fast_replay and (args.mode != "analysis" or args.wav is None):
        cli.error("--fast-replay requires --mode analysis and --wav")
    if args.replay_channel != "mix" and args.wav is None:
        cli.error("--replay-channel requires --wav")
    if args.asr_model != "zipformer" and args.mode != "analysis":
        cli.error("--asr-model nemotron requires --mode analysis")
    if args.mode == "analysis" and args.save_audio:
        cli.error("--save-audio requires a dubbing mode")
    if args.whole_line_voice and args.mode != "gpu":
        cli.error("--whole-line-voice requires --mode gpu")
    import signal
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    print(run_session(args,stop),flush=True)

