"""Speech detection using a pinned Silero ONNX model."""
import numpy as np

from fetch_models import ASSETS
from voices import cpu_session


class SileroVad:
    block_size = 512
    context_size = 64

    def __init__(self, threshold=.5):
        self.threshold = threshold
        model = ASSETS/"vad/silero.onnx"
        if not model.is_file():
            raise FileNotFoundError("Fetch the Silero model with fetch_models.py vad")
        self.model = cpu_session(model,1)
        self.rate_input = np.array(16000,dtype="int64")
        self.reset()

    def reset(self):
        self.context = np.zeros(self.context_size,dtype="float32")
        self.state = np.zeros((2,1,128),dtype="float32")
        self.waiting = np.empty(0,dtype="float32")
        self.speech = False

    def is_speech(self, pcm, rate):
        if rate != 16000:
            raise ValueError("Silero audio must be sampled at 16 kHz")
        audio = np.frombuffer(pcm,"<i2").astype("float32") / 32768
        self.waiting = np.concatenate((self.waiting,audio))
        while len(self.waiting) >= self.block_size:
            y,self.waiting = self.waiting[:self.block_size],self.waiting[self.block_size:]
            padded = np.concatenate((self.context,y))[None,:]
            prob,self.state = self.model.run(None,{"input":padded,"state":self.state,"sr":self.rate_input})
            self.context = y[-self.context_size:]
            threshold = max(.01,self.threshold-.15) if self.speech else self.threshold
            self.speech = float(prob.item()) >= threshold
        return self.speech
