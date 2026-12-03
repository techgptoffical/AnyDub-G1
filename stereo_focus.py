"""Experimental stereo replay mix for sound sources panned away from the center."""
import numpy as np


class StereoFocus:
    """A 32 ms overlap-add filter operating on 16 kHz stereo PCM."""
    hop = 256
    window = np.sqrt(np.hanning(2*hop+1)[:-1])

    def __init__(self):
        self.pending = np.zeros((self.hop,2),dtype=np.float32)
        self.tail = np.zeros(self.hop)
        self.drop = self.hop
        self.available = 0

    def feed(self, stereo, *, last=False):
        self.available += len(stereo)
        frames = np.concatenate((self.pending,stereo))
        if last:
            frames = np.pad(frames,((0,2*self.hop),(0,0)))
        result = []
        cursor = 0
        while cursor+2*self.hop <= len(frames):
            left,right = np.fft.rfft((frames[cursor:cursor+2*self.hop]*self.window[:,None]).T)
            mid,side = (left+right)*.5,(left-right)*.5
            center_energy,side_energy = np.abs(mid)**2,np.abs(side)**2
            coherence = np.clip((center_energy-side_energy)/np.maximum(center_energy+side_energy,1e-12),0,1)
            # A floor keeps off-center characters audible.
            gain = .45 + .55 * np.sqrt(coherence)
            filtered = np.fft.irfft(mid*gain)*self.window
            result.append(self.tail+filtered[:self.hop])
            self.tail = filtered[self.hop:]
            cursor += self.hop
        self.pending = frames[cursor:]
        if not result:
            return np.empty(0,dtype=np.float32)
        samples = np.concatenate(result)[self.drop:self.drop+self.available]
        self.drop = 0
        self.available -= len(samples)
        return samples.astype(np.float32)
