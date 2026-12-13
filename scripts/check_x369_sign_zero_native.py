"""Historical migration external oracle, no GPU. Invoke the actual Rust binary."""
import math,random,struct,subprocess,sys
from pathlib import Path

def run(binary):
    rng=random.Random(369);finite=nonfinite=0
    for e,f,kind in [(8,23,"f"),(11,52,"d")]:
        bits=e+f+1;size=bits//8;E=(1<<e)-1
        edge=[0,1,(1<<f)-1,1<<f,((E-1)<<f)|((1<<f)-1),E<<f,(E<<f)|1,(E<<f)|(1<<(f-1))]
        words=edge+[x|(1<<(bits-1)) for x in edge]+[rng.getrandbits(bits) for _ in range(32768)]
        good=[];bad=[]
        for w in words:
            v=struct.unpack("<"+kind,w.to_bytes(size,"little"))[0]
            if math.isfinite(v):good.append((w,int(v>0)-int(v<0)))
            else:bad.append(w)
        for start in range(0,len(good),4093):
            rows=good[start:start+4093]
            raw=b"".join(w.to_bytes(size,"little") for w,_ in rows)
            p=subprocess.run([str(binary),"binary"+str(bits),str(len(rows))],input=raw,
                capture_output=True,timeout=10,check=True)
            expected=[]
            for i in range(0,len(rows),32):
                a=rows[i:i+32]
                s=sum((t!=0)<<j for j,(_,t) in enumerate(a))
                z=sum((t==1)<<j for j,(_,t) in enumerate(a))
                expected.append(struct.pack("<II",s,z))
            if p.stdout!=b"".join(expected):raise RuntimeError("packed projection mismatch")
            finite+=len(rows)
        for w in bad:
            p=subprocess.run([str(binary),"binary"+str(bits),"2"],
                input=(0).to_bytes(size,"little")+w.to_bytes(size,"little"),
                capture_output=True,timeout=10)
            if p.returncode==0 or p.stdout:raise RuntimeError("nonfinite refusal not atomic")
            nonfinite+=1
    print("native finite",finite,"nonfinite refused",nonfinite)
if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
