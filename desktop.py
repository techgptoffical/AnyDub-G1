"""Windows desktop controls for the same LiveDub Engine used by the replay harness."""
import argparse
import json
import os
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from uuid import uuid4

import psutil
from audio_io import game_processes
from characters import known_voices, set_voice
import desktop_settings
from engine import run_session
from fetch_models import DATA_ROOT, ROOT, VOICES
from maya_voice import FEMALE, MALE
from readiness import available_memory, missing_components

MODES = {
    "Cinematic · Maya and Gemma": "gpu",
    "Offline CPU preview": "local",
    "Cached dialogue only": "cache",
}
PERFORMANCE = {"Game-first":"game-first","Balanced":"balanced"}


class Desktop:
    def __init__(self, window):
        self.w=window
        window.title("AnyDub G-1")
        window.geometry("780x620")
        window.minsize(690,600)
        self.messages=queue.Queue()
        self.worker=None
        self.stop=threading.Event()
        self.closing=False
        self.out=None
        self.offset=0
        self.options={}
        self.file=None
        self.game_key=None
        self.settings_path=DATA_ROOT/"preferences.json"
        settings=desktop_settings.load(self.settings_path)
        self.remembered=desktop_settings.remembered_executables(settings.get("executables"))
        preferred=settings.get("last_executable")
        self.preferred=preferred if isinstance(preferred,str) and preferred in self.remembered else None
        self.source=tk.StringVar()
        self.mode=tk.StringVar(value=next((label for label,mode in MODES.items() if mode==settings.get("mode")),next(iter(MODES))))
        self.performance=tk.StringVar(value=next((label for label,value in PERFORMANCE.items()
                                                  if value==settings.get("performance")),next(iter(PERFORMANCE))))
        self.gain=tk.DoubleVar(value=desktop_settings.gain_percent(settings.get("hindi_gain")))
        self.duck=tk.BooleanVar(value=settings.get("duck_game") is not False)
        self.status=tk.StringVar(value="Waiting for a running game")
        self.stats=tk.StringVar(value="Waiting for a session")
        self.alert=tk.StringVar()
        self.english=tk.StringVar()
        self.hindi=tk.StringVar()
        self.volume_session=None
        self.original=tk.DoubleVar(value=100)
        self.w.configure(bg="#f3f3ef")
        style=ttk.Style(window)
        style.theme_use("clam")
        style.configure(".",font=("Segoe UI",10),background="#f3f3ef",foreground="#162523")
        style.configure("Title.TLabel",font=("Segoe UI Semibold",25))
        style.configure("Caption.TLabel",foreground="#4c625e",font=("Segoe UI",10))
        style.configure("Alert.TLabel",foreground="#883c20")
        style.configure("Start.TButton",background="#185d54",foreground="white",padding=(15,9))
        style.map("Start.TButton",background=[("active","#114b44")])
        frame=ttk.Frame(window,padding=(26,18))
        frame.pack(fill="both",expand=True)
        frame.columnconfigure(0,weight=1)
        frame.columnconfigure(1,weight=1)
        ttk.Label(frame,text="AnyDub G-1",style="Title.TLabel").grid(row=0,column=0,sticky="w")
        ttk.Label(frame,text="English  →  हिन्दी",font=("Nirmala UI",14)).grid(row=0,column=1,sticky="e")
        ttk.Label(frame,text="Any Game. Your Language.  ·  TECH GPT",style="Caption.TLabel").grid(row=1,column=1,sticky="e",pady=(18,3))
        ttk.Label(frame,text="Audio source").grid(row=1,column=0,sticky="w",pady=(18,3))
        self.pick=ttk.Combobox(frame,textvariable=self.source,state="readonly")
        self.pick.grid(row=2,column=0,columnspan=2,sticky="ew")
        self.pick.bind("<<ComboboxSelected>>",lambda _ : self.bind_original())
        alt=ttk.Frame(frame)
        alt.grid(row=3,column=0,columnspan=2,sticky="w",pady=5)
        ttk.Button(alt,text="Other process…",command=self.other).pack(side="left")
        ttk.Button(alt,text="Replay a WAV…",command=self.replay).pack(side="left",padx=6)
        ttk.Label(frame,text="Operating mode").grid(row=4,column=0,sticky="w",pady=(12,3))
        ttk.Label(frame,text="Performance").grid(row=4,column=1,sticky="w",pady=(12,3))
        self.modes=ttk.Combobox(frame,state="readonly",textvariable=self.mode,values=tuple(MODES))
        self.modes.grid(row=5,column=0,sticky="ew",padx=(0,8))
        self.perfs=ttk.Combobox(frame,state="readonly",textvariable=self.performance,values=tuple(PERFORMANCE))
        self.perfs.grid(row=5,column=1,sticky="ew")
        ttk.Label(frame,text="Original game mix").grid(row=6,column=0,sticky="w",pady=(16,0))
        ttk.Label(frame,text="Hindi dialogue").grid(row=6,column=1,sticky="w",pady=(16,0))
        self.vol=ttk.Scale(frame,from_=0,to=100,variable=self.original,command=self.change_original)
        self.vol.grid(row=7,column=0,sticky="ew",padx=(0,12))
        self.vol.state(["disabled"])
        self.hindi_vol=ttk.Scale(frame,from_=0,to=100,variable=self.gain)
        self.hindi_vol.grid(row=7,column=1,sticky="ew")
        controls=ttk.Frame(frame)
        controls.grid(row=9,column=0,columnspan=2,sticky="w",pady=(17,8))
        self.duck_control=ttk.Checkbutton(frame,text="Lower game mix while Hindi plays",variable=self.duck)
        self.duck_control.grid(row=8,column=0,columnspan=2,sticky="w",pady=(9,0))
        self.start=ttk.Button(controls,text="Start live dubbing",style="Start.TButton",command=self.toggle)
        self.start.pack(side="left")
        ttk.Button(controls,text="Character voices",command=self.characters).pack(side="left",padx=7)
        ttk.Button(controls,text="Diagnostics",command=self.diagnostics).pack(side="left")
        ttk.Separator(frame).grid(row=10,column=0,columnspan=2,sticky="ew",pady=8)
        for row,var,font in ((11,self.status,("Segoe UI Semibold",12)),(12,self.stats,("Segoe UI",10)),
                             (14,self.english,("Segoe UI",12)),(15,self.hindi,("Nirmala UI",17))):
            ttk.Label(frame,textvariable=var,font=font,wraplength=685).grid(row=row,column=0,columnspan=2,sticky="w",pady=4)
        ttk.Label(frame,textvariable=self.alert,style="Alert.TLabel",wraplength=685).grid(row=13,column=0,columnspan=2,sticky="w")
        self.w.protocol("WM_DELETE_WINDOW",self.close)
        self.refresh()
        self.pump()

    def refresh(self):
        if not self.worker:
            games=game_processes(self.remembered)
            self.options={f"{name}   ·   {pid}":(pid,path) for pid,name,path in games}
            if self.file:
                self.options[f"Replay   ·   {self.file.name}"]=(None,str(self.file))
            self.pick["values"]=list(self.options)
            if self.source.get() not in self.options:
                preferred=next((name for name,(pid,path) in self.options.items()
                                if pid is not None and os.path.normcase(path)==self.preferred),None)
                self.source.set(preferred or next(iter(self.options),""))
                self.bind_original()
            if self.source.get() and self.status.get()=="Waiting for a running game":
                self.status.set("Ready to start")
        self.w.after(2500,self.refresh)

    def bind_original(self):
        self.volume_session=None
        self.vol.state(["disabled"])
        selection=self.options.get(self.source.get())
        if not selection or selection[0] is None:
            return
        try:
            from pycaw.pycaw import AudioUtilities
            for session in AudioUtilities.GetAllSessions():
                if session.ProcessId==selection[0]:
                    self.volume_session=session.SimpleAudioVolume
                    self.original.set(self.volume_session.GetMasterVolume()*100)
                    self.vol.state(["!disabled"])
                    break
        except (OSError,RuntimeError):
            pass

    def change_original(self,value):
        if self.volume_session:
            try:
                self.volume_session.SetMasterVolume(float(value)/100,None)
            except OSError:
                self.bind_original()

    def other(self):
        if self.worker:
            return
        popup=tk.Toplevel(self.w)
        popup.title("Select an audio process")
        choices={f"{p.info['name']}   ·   {p.pid}":(p.pid,p.info["exe"]) for p in psutil.process_iter(["name","exe"])
                 if p.info["exe"] and p.pid!=os.getpid()}
        pick=ttk.Combobox(popup,values=sorted(choices),width=54,state="readonly")
        pick.pack(padx=15,pady=12)
        def choose():
            if pick.get():
                self.options[pick.get()]=choices[pick.get()]
                self.remember_game(choices[pick.get()][1])
                self.save_preferences()
                self.source.set(pick.get())
                self.bind_original()
                popup.destroy()
        ttk.Button(popup,text="Select",command=choose).pack(pady=8)

    def remember_game(self,path):
        self.preferred=os.path.normcase(path)
        if self.preferred not in self.remembered:
            self.remembered.append(self.preferred)

    def save_preferences(self):
        settings = dict(mode=MODES[self.mode.get()],performance=PERFORMANCE[self.performance.get()],
                        hindi_gain=self.gain.get(),duck_game=self.duck.get(),
                        executables=self.remembered,last_executable=self.preferred)
        try:
            desktop_settings.save(self.settings_path,settings)
        except OSError as error:
            self.alert.set(f"Could not save desktop preferences · {error}")

    def replay(self):
        if self.worker:
            return
        path=filedialog.askopenfilename(filetypes=[("WAV audio","*.wav")])
        if path:
            self.file=Path(path)
            name=f"Replay   ·   {self.file.name}"
            self.options[name]=(None,path)
            self.source.set(name)
            self.bind_original()

    def toggle(self):
        if self.worker:
            self.stop.set()
            self.status.set("Finishing accepted dialogue…")
            self.start.state(["disabled"])
            return
        selected=self.options.get(self.source.get())
        mode=MODES.get(self.mode.get())
        if not selected or not mode:
            self.status.set("Choose an audio source and an operating mode.")
            return
        pid,path=selected
        if pid is not None:
            try:
                actual=psutil.Process(pid).exe()
            except psutil.Error:
                actual=None
            if not actual or os.path.normcase(actual) != os.path.normcase(path):
                self.status.set("The selected process has exited or changed. Select the running game again.")
                return
        missing=missing_components(mode,live=pid is not None)
        if missing:
            self.status.set("Setup needed for this operating mode")
            self.alert.set("Missing " + ", ".join(missing) + ". Open Diagnostics for setup information.")
            return
        self.game_key=str(Path(path).resolve()).lower()
        self.out=DATA_ROOT/"runs"/str(uuid4())
        self.offset=0
        self.stop=threading.Event()
        self.english.set("")
        self.hindi.set("")
        self.stats.set("")
        self.alert.set("")
        if pid is not None:
            self.remember_game(path)
        self.save_preferences()
        if mode=="gpu":
            try:
                _,commit=available_memory()
                if commit < 9:
                    self.alert.set(f"Windows has {commit:.1f} GiB of commit available. Cinematic startup previously needed about 9 GiB.")
            except OSError:
                pass
        self.status.set("Loading speech and character models…")
        self.start.configure(text="Stop dubbing")
        for control in (self.pick,self.modes,self.perfs,self.hindi_vol,self.duck_control,self.vol):
            control.state(["disabled"])
        args=argparse.Namespace(pid=pid,wav=None if pid else Path(path),game=self.game_key,repeat=1,
                                state=DATA_ROOT/"state",output=self.out,mode=mode,
                                performance=PERFORMANCE[self.performance.get()],
                                gain=self.gain.get()/100,save_audio=False,sink="device",vad="silero",
                                duck_level=.35 if self.duck.get() else 1.0,serial_gpu_load=True,
                                maya_capacity=512,maya_inline_rows=64)
        def work():
            try:
                run_session(args,self.stop)
                self.messages.put("Session complete")
            except Exception as ex:
                self.messages.put(f"Session stopped · {ex}")
        self.worker=threading.Thread(target=work)
        self.worker.start()

    def pump(self):
        if self.out and (self.out/"trace.jsonl").is_file():
            with (self.out/"trace.jsonl").open("rb") as src:
                src.seek(self.offset)
                for line in src:
                    if not line.endswith(b"\n"):
                        break
                    r=json.loads(line)
                    self.offset+=len(line)
                    s=r["stage"]
                    if s=="ready" and not self.stop.is_set(): self.status.set("Listening for English dialogue")
                    elif s=="voice_warmed" and not self.stop.is_set(): self.status.set("Voice ready · Loading Hindi translation…")
                    elif s=="output_muted": self.alert.set("Windows has muted the Hindi audio output. Check the volume mixer.")
                    elif s=="ducking_unavailable": self.alert.set("Game-mix reduction is unavailable for this audio session.")
                    elif s=="capture_input_muted": self.alert.set("The selected game's Windows audio session is muted or nearly silent.")
                    elif s=="recognized": self.english.set(r["english"])
                    elif s in ("translated","cache_hit"): self.hindi.set(r["hindi"])
                    elif s=="completed":
                        self.stats.set(f"Last line  ·  {r['onset_ms']/1000:.2f} s from onset  ·  "
                                       f"{r['post_end_ms']/1000:.2f} s after English ends  ·  {r['underruns']} underruns")
                    elif s=="failed": self.status.set(f"{r['id']}   ·   {r['reason']}")
                    elif s=="resources" and not self.stats.get().startswith("Last line"):
                        self.stats.set(f"Engine {r['rss_mib']:.0f} MiB   ·   CPU {r['cpu_percent']:.0f}% of one core   ·   {r['backlog']} queued")
        if not self.messages.empty():
            self.status.set(self.messages.get())
            self.worker.join()
            self.worker=None
            self.start.configure(text="Start live dubbing")
            for control in (self.start,self.pick,self.modes,self.perfs,self.hindi_vol,self.duck_control):
                control.state(["!disabled"])
            self.bind_original()
            if self.closing:
                self.w.destroy()
                return
        self.w.after(180,self.pump)

    def diagnostics(self):
        selected=self.options.get(self.source.get())
        mode=MODES[self.mode.get()]
        missing=missing_components(mode,live=bool(selected and selected[0]))
        try:
            ram,commit=available_memory()
            memory=f"{ram:.1f} GiB RAM available · {commit:.1f} GiB Windows commit available"
        except OSError:
            memory="Windows memory information is unavailable."
        path=self.out if self.out and self.out.is_dir() else DATA_ROOT
        box=tk.Toplevel(self.w)
        box.title("AnyDub G-1 diagnostics")
        contents=ttk.Frame(box,padding=18)
        contents.pack(fill="both",expand=True)
        ttk.Label(contents,text=self.mode.get(),font=("Segoe UI Semibold",13)).pack(anchor="w")
        ttk.Label(contents,text=memory,wraplength=480).pack(anchor="w",pady=(5,12))
        setup="Required files are present." if not missing else "Missing files\n" + "\n".join(missing)
        ttk.Label(contents,text=setup,wraplength=480).pack(anchor="w")
        ttk.Label(contents,text="Inference runs locally in the selected mode.",wraplength=480).pack(anchor="w",pady=(8,0))
        if path.is_dir():
            ttk.Button(contents,text="Open session data",command=lambda: os.startfile(path)).pack(anchor="w",pady=(12,0))
        if (ROOT/"INSTALL.md").is_file():
            ttk.Button(contents,text="Installation help",command=lambda: os.startfile(ROOT/"INSTALL.md")).pack(anchor="w",pady=(6,0))

    def characters(self):
        db=DATA_ROOT/"state/livedub.sqlite"
        if not self.game_key or not db.is_file():
            messagebox.showinfo("Character voices","Start a session to identify characters.")
            return
        box=tk.Toplevel(self.w)
        box.title("Character voices")
        palette=(*MALE,*FEMALE) if MODES[self.mode.get()]=="gpu" else VOICES
        rows=known_voices(db,self.game_key,palette)
        if not rows:
            ttk.Label(box,text="Waiting for a confident speaker match.").pack(padx=18,pady=16)
        for ident,voice in rows:
            row=ttk.Frame(box,padding=6)
            row.pack()
            ttk.Label(row,text=f"Character {ident}").pack(side="left")
            pick=ttk.Combobox(row,state="readonly",values=palette,width=18)
            pick.set(voice or "")
            pick.pack(side="left")
            pick.bind("<<ComboboxSelected>>",lambda _, w=pick, i=ident, game=self.game_key: set_voice(db,game,i,w.get(),palette))

    def close(self):
        self.save_preferences()
        if self.worker:
            self.closing=True
            self.stop.set()
            self.status.set("Finishing accepted dialogue before closing…")
        else:
            self.w.destroy()

if __name__=="__main__":
    with desktop_settings.desktop_instance(DATA_ROOT) as first:
        root=tk.Tk()
        if first:
            Desktop(root)
            root.mainloop()
        else:
            root.withdraw()
            messagebox.showinfo("AnyDub G-1","AnyDub is already open for this profile.")
            root.destroy()

