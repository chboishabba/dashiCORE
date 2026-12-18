"""Shared, content-bound GLSL build used by native execution and host gates.

Never accept an mtime-only cached module or an alternate source shadow.
Compilation/validation are host-only. Receipt proves build identity, not
differential acceptance or physical execution.
"""
import hashlib,json,os,shutil,struct,subprocess,tempfile
from functools import lru_cache
from pathlib import Path

ROOT=Path(__file__).resolve().parent
FP=frozenset(("audio_magnitude","audio_project","audio_sparse_project","audio_delta_project","heisenberg","affine","batch_tiled","butterfly","first","fused","gather","selected","stage","tiled"))
COMPAT=frozenset(("gather","fibre_edit"))
INTEGER=frozenset((
    "c9_crt","c9_rank","c9_rank_bounded","carry_block_status","carry_emit_blocks_status",
    "carry_emit_status","carry_init_status","carry_scan_status","carry_summary_status",
    "crt_shell_finish","crt_shell_ntt","crt_shell_project","crt_shell_restore","dual_crt_group",
    "dual_crt_signed","eisenstein_tiled","extension_consume","extension_join",
    "extension_product_consume","extension_project","fibre_cached_consume","fibre_consume",
    "fibre_edit","fibre_edit_both","fibre_join","fibre_project","geometric_eisenstein",
    "ntt_dual","ntt_fold","ntt_spectral_cut","ntt_tiled","ntt_two_forward","packed_eisenstein",
    "packed_tensor_first","rank20_eisenstein","refine_field_project","refine_finish",
    "refine_tensor_project","spectral_delta","spectral_successor","swar_phase","swar_phase_reduce","x369_ternary_selected_ports","x369_ternary_credit_batch","x369_ternary_token_hist","x369_ternary_h4_joint","x369_ternary_h4_select","x369_ternary_h45_joint","x369_ternary_h45_select","x369_ternary_h45_eval","x369_ternary_h45_gen","x369_ternary_task_eval","x369_ternary_task_gen","x369_ternary_structured_acquire","x369_ternary_structured_states","x369_ternary_fibre_readout","x369_ternary_fibre_predict","x369_ternary_quotient_train","x369_ternary_quotient_apply","x369_ternary_generation","x369_ternary_block_section","x369_ternary_block_repair"))
TARGET="vulkan1.0"

def sha(b):return hashlib.sha256(b).hexdigest()
def canonical(b):return json.dumps(b,sort_keys=True,separators=(",",":")).encode()

def run(argv):
    return subprocess.run(list(map(str,argv)),check=True,timeout=90,
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT).stdout

@lru_cache(maxsize=8)
def _identity(path,size,mtime):
    return {"path":path,"sha256":sha(Path(path).read_bytes()),
            "version":run([path,"--version"]).decode(errors="replace").strip()}

def tool(name):
    path=shutil.which(name)
    if path is None:raise RuntimeError("BLOCKED missing "+name)
    p=Path(path).resolve();s=p.stat()
    return _identity(str(p),s.st_size,s.st_mtime_ns)

def source(kind):
    if kind not in FP|INTEGER:raise ValueError("unknown native shader")
    name=kind+".comp" if kind.startswith("x369_ternary_") else "dashi_fft_"+kind+".comp"
    if kind=="x369_ternary_generation":name="x369_ternary_selected_ports.comp"
    path=ROOT/"gpu_shaders"/name
    raw=path.read_bytes()
    alternate=ROOT/"spv"/"comp"/path.name
    if alternate.exists() and alternate.read_bytes()!=raw:
        raise RuntimeError("shadow shader differs from original: "+kind)
    if b"#include" in raw:raise RuntimeError("untracked shader dependency")
    return raw

def require_x369_integer_spirv(code):
    """Check the exact binary, not shader naming or the precision flag.

    All valid SPIR-V floating arithmetic requires a floating-point type,
    directly or as a component type. Reject OpTypeFloat anywhere,
    including dead or unused declarations. spirv-val is still required.
    This does not prove the algorithm's balanced-ternary semantics.
    """
    if len(code)<20 or len(code)%4 or code[:4]!=b"\x03\x02\x23\x07":
        raise ValueError("invalid SPIR-V header")
    words=struct.unpack("<"+"I"*(len(code)//4),code)
    i=5
    while i<len(words):
        count=words[i]>>16;opcode=words[i]&65535
        if not count or i+count>len(words):
            raise ValueError("invalid SPIR-V instruction extent")
        if opcode==22:  # OpTypeFloat
            raise ValueError("floating-point type in X369 native module")
        i+=count
    return True

def build(kind,precision,cache=None):
    if precision not in (("f32","f64") if kind in FP else ("u32",)):
        raise ValueError("shader precision contract")
    raw=source(kind);compiler=tool("glslc");validator=tool("spirv-val")
    request={"schema":1,"kind":kind,"precision":precision,"source_sha256":sha(raw),
             "compiler":compiler,"validator":validator,"target":TARGET,
             "defines":["DASHI_FP64"] if precision=="f64" else ["X369_GENERATION"] if kind=="x369_ternary_generation" else []}
    key=sha(canonical(request))
    cache=Path(cache) if cache is not None else ROOT/"spv"/"dashi-content"
    cache.mkdir(parents=True,exist_ok=True)
    binary=cache/(key+".spv");receipt=cache/(key+".json")
    def check(code,rec):
        if rec!={**request,"key":key,"binary_sha256":sha(code)}:
            raise RuntimeError("shader build receipt mismatch")
        if len(code)<20 or len(code)%4 or code[:4]!=b"\x03\x02\x23\x07":
            raise RuntimeError("invalid SPIR-V header")
        if kind.startswith("x369_ternary_"):require_x369_integer_spirv(code)
    if receipt.exists():
        code=binary.read_bytes();rec=json.loads(receipt.read_text());check(code,rec)
        # Validate the exact byte snapshot, not a mutable cache path.
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            p=Path(tmp)/"module.spv";p.write_bytes(code)
            run([validator["path"],"--target-env",TARGET,p])
        return code,rec
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        src=Path(tmp)/("dashi_fft_"+kind+".comp");src.write_bytes(raw)
        out=Path(tmp)/"module.spv"
        run([compiler["path"],"--target-env="+TARGET,
             *("-D"+v for v in request["defines"]),src,"-o",out])
        code=out.read_bytes();rec={**request,"key":key,"binary_sha256":sha(code)}
        check(code,rec)
        run([validator["path"],"--target-env",TARGET,out])
        r=Path(tmp)/"receipt.json";r.write_bytes(canonical(rec))
        # Publish the receipt last. Incomplete builds are never cache hits.
        os.replace(out,binary);os.replace(r,receipt)
        return code,rec
