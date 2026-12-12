"""Host regression of build receipts. Compiler and validator are explicit stubs.
No claim that fixture bytes are valid SPIR-V instructions.
"""
import json,subprocess,tempfile
from pathlib import Path
from unittest.mock import patch
import gpu_dashi_shader_build as b

def main():
    accepted=refused=0
    def accept(ok):
        nonlocal accepted
        assert ok;accepted+=1
    def refuse(fn):
        nonlocal refused
        try:fn()
        except (ValueError,RuntimeError,OSError,subprocess.SubprocessError):refused+=1;return
        raise AssertionError("expected refusal")
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);src=root/"gpu_shaders";src.mkdir()
        for kind in ("gather","fibre_edit"):
            (src/("dashi_fft_"+kind+".comp")).write_text("#version 450\n// "+kind+"\n")
        cache=root/"cache";calls=[];generation=[1];fault=[None]
        def tool(name):
            return {"path":name,"sha256":str(generation[0]),"version":"fixture"}
        def run(argv):
            argv=list(map(str,argv));calls.append(argv)
            if argv[0]=="glslc":
                if fault[0]=="compile":raise subprocess.CalledProcessError(1,argv)
                raw=Path(argv[-3]).read_bytes()
                code=b"\x03\x02\x23\x07"+bytes.fromhex(b.sha(raw+b.canonical(argv[1:-3])))
                if fault[0]=="header":code=b"invalid"
                Path(argv[-1]).write_bytes(code)
            else:
                if fault[0]=="validate":raise subprocess.CalledProcessError(1,argv)
            return b""
        with patch.object(b,"ROOT",root),patch.object(b,"tool",tool),patch.object(b,"run",run):
            accept(len(b.INTEGER)==42 and len(b.FP)==14 and len(b.INTEGER|b.FP)==56)
            x,r=b.build("gather","f32",cache)
            accept(r["binary_sha256"]==b.sha(x) and len(calls)==2)
            y,s=b.build("gather","f32",cache)
            accept(x==y and r==s and len(calls)==3 and calls[-1][0]=="spirv-val")
            z,t=b.build("gather","f64",cache)
            accept(z!=x and t["key"]!=r["key"] and "-DDASHI_FP64" in calls[-2])
            b.build("fibre_edit","u32",cache)
            accept(len(list(cache.glob("*.json")))==3)
            refuse(lambda:b.build("gather","u32",cache))
            refuse(lambda:b.build("fibre_edit","f64",cache))
            refuse(lambda:b.build("missing","u32",cache))
            # Cache tampering never triggers a silent replacement.
            f=cache/(r["key"]+".spv");f.write_bytes(x+b"junk")
            refuse(lambda:b.build("gather","f32",cache));f.write_bytes(x)
            fault[0]="validate"
            refuse(lambda:b.build("gather","f32",cache));fault[0]=None
            rf=cache/(r["key"]+".json");old=rf.read_bytes()
            row=json.loads(old);row["precision"]="f64";rf.write_text(json.dumps(row))
            refuse(lambda:b.build("gather","f32",cache));rf.write_bytes(old)
            p=src/"dashi_fft_gather.comp";p.write_text(p.read_text()+"// revised\n")
            _,u=b.build("gather","f32",cache)
            accept(u["key"]!=r["key"] and u["source_sha256"]!=r["source_sha256"])
            generation[0]+=1
            _,v=b.build("gather","f32",cache)
            accept(v["key"]!=u["key"])
            count=len(list(cache.glob("*.json")))
            for how in ("compile","header","validate"):
                generation[0]+=1;fault[0]=how
                refuse(lambda:b.build("gather","f32",cache))
                accept(len(list(cache.glob("*.json")))==count)
            fault[0]=None
            shadow=root/"spv"/"comp";shadow.mkdir(parents=True)
            q=shadow/p.name;q.write_text("different")
            refuse(lambda:b.build("gather","f32",cache))
            q.write_bytes(p.read_bytes());b.build("gather","f32",cache);accept(True)
            p.write_text('#include "unknown"\n');q.unlink()
            refuse(lambda:b.build("gather","f32",cache))
    print(dict(positive=accepted,refusals=refused,compiler_stub=True,physical_execution=False))

if __name__=="__main__":main()
