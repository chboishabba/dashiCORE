"""Explicit Rust dictionary and FP64 projected frame bridge.
No capture/device ownership. Only use with an already-admitted handle.
"""
import hashlib,struct
from pathlib import Path
import numpy as np
from gpu_dashi_audio_projection import compile_audio_projection,ResidentAudioProjection

def load_dictionary(path):
    with open(path,"rb") as f:
        header=f.read(16)
        if len(header)!=16:raise ValueError("dictionary header")
        magic,rate,n=struct.unpack("<8sII",header)
        if magic!=b"DASHIA01" or not 8000<=rate<=192000 or not 4<=n<=65536 or n%2:
            raise ValueError("dictionary configuration")
        size=90*(n//2+1)*8
        raw=f.read(size+1)
        if len(raw)!=size:raise ValueError("dictionary extent")
    rows=np.frombuffer(raw,dtype="<f8").reshape(90,n//2+1)
    return rate,n,rows,hashlib.sha256(header+raw).hexdigest()

def frame_bytes(end,z,energy):
    z=np.asarray(z)
    if type(end) is not int or not 0<=end<2**64 or z.shape!=(90,) or z.dtype!=np.float64:
        raise ValueError("projected frame ABI")
    if not np.all(np.isfinite(z)) or np.any(z<0) or not np.isfinite(energy) or energy<0:
        raise ValueError("invalid projected statistics")
    return struct.pack("<Q",end)+z.astype("<f8",copy=False).tobytes()+struct.pack("<d",energy)

class RustAudioProjection:
    def __init__(self,handles,dictionary,schedule,workspace_limit=256<<20):
        self.rate,self.n,rows,self.dictionary_sha256=load_dictionary(dictionary)
        p=compile_audio_projection(self.n,np.complex128,schedule,rows,workspace_limit)
        self.owner=ResidentAudioProjection(handles,p)
        self.window=np.hanning(self.n)
        self.last=None
    def project_frame(self,end,pcm):
        x=np.asarray(pcm)
        if type(end) is not int or not self.n<=end<2**64 or self.last is not None and end<=self.last:
            raise ValueError("unordered PCM frame")
        if x.shape!=(self.n,) or x.dtype!=np.float64 or not np.all(np.isfinite(x)) or np.any(abs(x)>1):
            raise ValueError("normalized PCM frame required")
        z,q,ms=self.owner.project(x*self.window)
        raw=frame_bytes(end,z,q);self.last=end
        return raw,ms
    def close(self):self.owner.close()
