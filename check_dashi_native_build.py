"""Bounded native build gate. No device creation or external downloads."""
import argparse,hashlib,json,os,signal,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def run(argv,log,cwd=ROOT):
    with log.open("wb") as stream:
        p=subprocess.Popen(list(map(str,argv)),cwd=cwd,stdout=stream,
                           stderr=subprocess.STDOUT,start_new_session=True)
        try:rc=p.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL);p.wait()
            raise RuntimeError("TIMEOUT "+str(log))
        if rc:raise RuntimeError("BUILD_FAILED "+str(log))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--vkfft-include",type=Path,required=True)
    args=ap.parse_args()
    for name in ("cargo","rustc","c++"):
        if shutil.which(name) is None:raise SystemExit("BLOCKED missing "+name)
    include=args.vkfft_include.resolve()
    if not ((include/"vkFFT.h").is_file() or (include/"vkFFT/vkFFT.h").is_file()):
        raise SystemExit("BLOCKED missing explicit VkFFT headers")
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    receipt={"status":"INCOMPLETE","physical_execution":False,"steps":[]}
    def save():
        t=out/"receipt.tmp";t.write_text(json.dumps(receipt,indent=2)+"\n");os.replace(t,out/"receipt.json")
    save()
    def step(name,argv):
        row={"name":name,"argv":list(map(str,argv)),"status":"RUNNING"}
        receipt["steps"].append(row);save()
        try:run(argv,out/(name+".log"))
        except Exception as e:
            row.update(status="FAILED",error=str(e));save();raise
        row["status"]="PASS";save()
    manifest=ROOT/"native_fourier"/"Cargo.toml"
    # No external crate retrieval. Build into fresh output.
    cargo=["cargo"];common=["--offline","--manifest-path",manifest,"--target-dir",out/"rust"]
    step("rust-test",cargo+["test"]+common)
    step("rust-release",cargo+["build","--release"]+common)
    binary=out/"rust"/"release"/"dashi-native-fourier"
    receipt["rust"]={"path":str(binary),"sha256":digest(binary)};save()
    step("rust-cli",[binary,"27","forward"])
    heisenberg=binary.with_name("heisenberg_plan")
    receipt["heisenberg_rust"]={"path":str(heisenberg),"sha256":digest(heisenberg)};save()
    step("heisenberg-cli",[heisenberg,"6","forward"])
    os.environ["VKFFT_INCLUDE_DIR"]=str(include)
    step("vkfft-build",[sys.executable,"setup_vkfft_vulkan.py","build_ext","--build-lib",out/"vkfft","--build-temp",out/"cpp"])
    candidates=list((out/"vkfft").glob("vkfft_vulkan_py*.so"))
    if len(candidates)!=1:raise RuntimeError("missing or ambiguous freshly built VkFFT module")
    module=candidates[0]
    # Load only the just-built binary, not an installed older bridge.
    probe=("import importlib.util,sys; "
           "s=importlib.util.spec_from_file_location('vkfft_vulkan_py',sys.argv[1]); "
           "m=importlib.util.module_from_spec(s);s.loader.exec_module(m); "
           "assert m.strict_contract_version==4; "
           "assert hasattr(m.VkFFTPlan,'exec') and hasattr(m.VkFFTPlan,'exec_timed')")
    step("vkfft-import",[sys.executable,"-I","-c",probe,module])
    receipt["vkfft"]={"path":str(module),"sha256":digest(module),"strict_contract_version":4}
    receipt["status"]="PASS_NATIVE_BUILD_ONLY";save()
if __name__=="__main__":main()
