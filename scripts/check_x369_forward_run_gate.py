"""Host-only X369 run gate. Reuse the bounded native build owner.
No device creation, downloads, CI, or GPU fallback. A PASS is not GPU admission.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from check_dashi_native_build import run

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    owners = [*sorted((ROOT/"native_fourier/src").rglob("*.rs")),
              ROOT/"native_fourier/Cargo.toml",
              ROOT/"scripts/check_x369_junction_learning_reference.py",
              ROOT/"scripts/check_x369_conditional_learning_reference.py",
              ROOT/"scripts/check_x369_constituent_reference.py",
              ROOT/"scripts/check_x369_packet_host.py",
              ROOT/"gpu_dashi_x369_packet.py",ROOT/"gpu_dashi_x369_resident.py",
              ROOT/"gpu_dashi_fourier_resident.py",ROOT/"gpu_dashi_shader_build.py",
              ROOT/"gpu_dashi_prefix_receipts.py",ROOT/"gpu_dashi_resident_generation.py",
              ROOT/"gpu_vulkan_dispatcher.py",
              ROOT/"gpu_shaders/x369_ternary_selected_ports.comp",
              ROOT/"check_dashi_native_build.py", Path(__file__).resolve()]
    hashes = {str(x.relative_to(ROOT)):digest(x) for x in owners}
    receipt = dict(schema="x369.host-preflight.v1", status="INCOMPLETE",
                   gpu_executed=False, device_created=False, steps=[], owners=hashes,
                   missing_tools=[], physical_retirement_certified=False,
                   gpu_run_admitted=False)
    def save():
        temp = out/"receipt.tmp"
        temp.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
        os.replace(temp,out/"receipt.json")
    def step(name,argv):
        row = dict(name=name,argv=list(map(str,argv)),status="RUNNING")
        receipt["steps"].append(row)
        save()
        try:
            run(argv,out/(name+".log"))
        except Exception as exc:
            row.update(status="FAILED",error=str(exc))
            receipt["status"]="FAILED_HOST_PREFLIGHT"
            save()
            raise
        row["status"]="PASS"
        save()
    save()
    missing = [x for x in ("cargo","rustc","glslc","spirv-val") if shutil.which(x) is None]
    if missing:
        receipt.update(status="BLOCKED_TOOLCHAIN",missing_tools=missing)
        save()
        return 2
    common = ["--offline","--manifest-path",ROOT/"native_fourier/Cargo.toml","--target-dir",out/"rust"]
    step("rust-tests",["cargo","test",*common,"--lib","x369"])
    step("rust-release",["cargo","build","--release",*common])
    step("conditional-reference",[sys.executable,ROOT/"scripts/check_x369_conditional_learning_reference.py"])
    step("junction-reference",[sys.executable,ROOT/"scripts/check_x369_junction_learning_reference.py"])
    step("constituent-reference",[sys.executable,ROOT/"scripts/check_x369_constituent_reference.py"])
    step("learned-dispatch-packet",[out/"rust"/"release"/"x369_constituent_packet",out])
    step("host-packet-admission",[sys.executable,ROOT/"scripts/check_x369_packet_host.py",out/"dispatch.json"])
    receipt["dispatch_sha256"]=digest(out/"dispatch.json")
    receipt["oracle_sha256"]=digest(out/"oracle.json")
    save()
    spv = out/"x369_selected_ports.spv"
    step("shader-build",["glslc",ROOT/"gpu_shaders/x369_ternary_selected_ports.comp","-o",spv])
    step("shader-validation",["spirv-val",spv])
    if any(digest(ROOT/x)!=h for x,h in hashes.items()):
        receipt["status"]="SOURCE_CHANGED"
        save()
        return 3
    receipt.update(status="PASS_HOST_PREFLIGHT_ONLY",spv_sha256=digest(spv))
    save()
    return 0

if __name__=="__main__":
    raise SystemExit(main())
