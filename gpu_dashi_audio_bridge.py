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

def bounded_frame_bytes(end,head,tail,head_error,energy):
    """Explicit full-projection bands for fit-bounded, not the dense ABI.

    head_error must bound arithmetic/measurement discrepancy for each
    retained dot. energy bounds the true same-model spectrum energy.
    Output floating arithmetic is outward nudged, not a formal FP proof.
    """
    h=np.asarray(head);t=np.asarray(tail);e=np.asarray(head_error)
    ql,qu=energy
    if type(end) is not int or not 0<=end<2**64 or any(x.shape!=(90,) for x in (h,t,e)):
        raise ValueError("bounded projection ABI")
    if any(not np.all(np.isfinite(x)) or np.any(x<0) for x in (h,t,e)) or not np.isfinite(ql) or not np.isfinite(qu) or not 0<=ql<=qu:
        raise ValueError("invalid calibrated projection error")
    lo=np.maximum(0.,np.nextafter(h-e,-np.inf))
    radius=np.nextafter(t*np.nextafter(np.sqrt(qu),np.inf),np.inf)
    hi=np.nextafter(np.nextafter(h+e,np.inf)+radius,np.inf)
    if not np.all(np.isfinite(hi)):raise ValueError("projection bound overflow")
    return struct.pack("<Q",end)+lo.astype("<f8").tobytes()+hi.astype("<f8").tobytes()+struct.pack("<dd",ql,qu)

class RustSparseAudioProjection:
    def __init__(self,handles,dictionary,schedule,keep,workspace_limit=256<<20):
        from gpu_dashi_audio_sparse import compile_sparse_audio,ResidentSparseAudioProjection
        self.rate,self.n,rows,self.dictionary_sha256=load_dictionary(dictionary)
        p=compile_sparse_audio(self.n,np.complex128,schedule,rows,keep,workspace_limit)
        self.owner=ResidentSparseAudioProjection(handles,p)
        self.window=np.hanning(self.n);self.last=None
    def project_frame(self,end,pcm,error_band):
        x=np.asarray(pcm)
        if type(end) is not int or not self.n<=end<2**64 or self.last is not None and end<=self.last:
            raise ValueError("unordered PCM frame")
        if x.shape!=(self.n,) or x.dtype!=np.float64 or not np.all(np.isfinite(x)) or np.any(abs(x)>1):
            raise ValueError("normalized PCM frame required")
        h,q,t,ms=self.owner.project_head(x*self.window)
        # Explicit caller calibration, never synthesize error from fit residual.
        e,energy=error_band(h,q)
        raw=bounded_frame_bytes(end,h,t,e,energy);self.last=end
        return raw,ms
    def close(self):self.owner.close()

class RustBoundedFitProcess:
    """One persistent native fit process, bounded nonblocking POSIX transport.
    It owns no Vulkan resources. Errors terminate this fit stream rather than
    retry a different dictionary or silently emit a different result.
    """
    def __init__(self,binary,dictionary,chart,timeout=90):
        import os,subprocess
        rate,n,rows,digest=load_dictionary(dictionary)
        if chart.dtype!=np.dtype("complex128") or chart.bins!=n//2+1 or chart.rows!=90 or hashlib.sha256(rows.tobytes()).hexdigest()!=chart.digest:
            raise ValueError("native bounded dictionary mismatch")
        if not 0<timeout<=90:raise ValueError("bounded native timeout")
        self.timeout=timeout;self.dictionary_sha256=digest;self.rate=rate;self.n=n
        self.proc=subprocess.Popen([str(binary),"fit-bounded",str(dictionary)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0)
        self.buf=bytearray();self.failed=False
        os.set_blocking(self.proc.stdin.fileno(),False);os.set_blocking(self.proc.stdout.fileno(),False)
    def __call__(self,raw):
        import os,select,time,json
        if self.failed or self.proc.poll() is not None or len(raw)!=8+182*8:
            raise RuntimeError("native fit stream unavailable or malformed record")
        deadline=time.monotonic()+self.timeout
        def remaining():
            t=deadline-time.monotonic()
            if t<=0:raise TimeoutError("native fit deadline")
            return t
        try:
            fd=self.proc.stdin.fileno();v=memoryview(raw)
            while v:
                if not select.select([], [fd], [], remaining())[1]:raise TimeoutError("native fit write")
                try:n=os.write(fd,v)
                except BlockingIOError:continue
                if n<=0:raise RuntimeError("native fit write closed")
                v=v[n:]
            fd=self.proc.stdout.fileno()
            while b"\n" not in self.buf:
                if not select.select([fd], [], [], remaining())[0]:raise TimeoutError("native fit read")
                try:b=os.read(fd,65536)
                except BlockingIOError:continue
                if not b:raise RuntimeError("native fit exited")
                self.buf.extend(b)
                if len(self.buf)>1_048_576:raise RuntimeError("native fit output budget")
            line,_,tail=self.buf.partition(b"\n");self.buf=bytearray(tail)
            value=json.loads(line)
            if not isinstance(value,dict):raise RuntimeError("invalid native JSON")
            return value
        except BaseException:self.failed=True;raise
    def close(self):
        import subprocess
        if not self.proc.stdin.closed:self.proc.stdin.close()
        try:
            self.proc.wait(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill();self.proc.wait(timeout=5)
        finally:self.proc.stdout.close()
        if self.proc.returncode!=0 and not self.failed:raise RuntimeError("native fit exit failure")
