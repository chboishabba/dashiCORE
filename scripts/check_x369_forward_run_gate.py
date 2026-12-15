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
    p.add_argument("--cpu-only", action="store_true", help="native learning acceptance; never GPU admission")
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    owners = [*sorted((ROOT/"native_fourier/src").rglob("*.rs")),
              ROOT/"native_fourier/Cargo.toml",
              ROOT/"scripts/check_x369_junction_learning_reference.py",
              ROOT/"scripts/check_x369_conditional_learning_reference.py",
              ROOT/"scripts/check_x369_constituent_reference.py",
              ROOT/"scripts/check_x369_packet_host.py",
              ROOT/"scripts/check_x369_sign_zero_native.py",
              ROOT/"scripts/check_x369_bidi_credit_reference.py",
              ROOT/"scripts/check_x369_reconciliation_reference.py",
              ROOT/"scripts/check_x369_persistent_credit_reference.py",
              ROOT/"scripts/check_x369_corpus_native.py",
              ROOT/"scripts/check_x369_parallel_reference.py",
              ROOT/"scripts/check_x369_consumer_projection_reference.py",
              ROOT/"scripts/check_x369_credit_batch.py",
              ROOT/"scripts/check_x369_integrated_reference.py",
              ROOT/"scripts/check_x369_weighted_discovery_reference.py",
              ROOT/"scripts/check_x369_group_confirmation_reference.py",
              ROOT/"scripts/check_x369_histogram_fibre_reference.py",
              ROOT/"scripts/check_x369_raw_fit_packet_reference.py",
              ROOT/"scripts/check_x369_resident_decision_reference.py",
              ROOT/"scripts/check_x369_local_fibre_reference.py",
              ROOT/"scripts/check_x369_event_locality_reference.py",
              ROOT/"scripts/check_x369_event_fabric_reference.py",
              ROOT/"scripts/check_x369_fusion_locality_reference.py",
              ROOT/"scripts/check_x369_generation_packet.py",
              ROOT/"scripts/check_x369_block_section.py",
              ROOT/"scripts/check_x369_ranked_block_reference.py",
              ROOT/"scripts/check_x369_collective_reference.py",
              ROOT/"scripts/check_x369_device_repair_reference.py",
              ROOT/"tests/test_x369_packed_queue_policy.py",
              ROOT/"tests/test_x369_resident_fence_policy.py",
              ROOT/"tests/test_x369_integer_spirv.py",
              ROOT/"gpu_dashi_x369_packet.py",ROOT/"gpu_dashi_x369_resident.py",
              ROOT/"gpu_dashi_fourier_resident.py",ROOT/"gpu_dashi_shader_build.py",
              ROOT/"gpu_dashi_prefix_receipts.py",ROOT/"gpu_dashi_resident_generation.py",
              ROOT/"gpu_vulkan_dispatcher.py",
              ROOT/"gpu_shaders/x369_ternary_selected_ports.comp",
              ROOT/"gpu_shaders/x369_ternary_weld_generation.comp",
              ROOT/"gpu_shaders/x369_ternary_history_discovery.comp",
              ROOT/"gpu_shaders/x369_ternary_credit_batch.comp",
              ROOT/"gpu_shaders/x369_ternary_block_section.comp",
              ROOT/"gpu_shaders/x369_ternary_block_repair.comp",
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
    required_tools=("cargo","rustc") if a.cpu_only else ("cargo","rustc","glslc","spirv-val")
    missing = [x for x in required_tools if shutil.which(x) is None]
    if missing:
        receipt.update(status="BLOCKED_TOOLCHAIN",missing_tools=missing)
        save()
        return 2
    common = ["--offline","--manifest-path",ROOT/"native_fourier/Cargo.toml","--target-dir",out/"rust"]
    step("rust-tests",["cargo","test",*common,"--lib","x369"])
    step("rust-release",["cargo","build","--release",*common])
    step("native-sign-zero-boundary",[sys.executable,ROOT/"scripts/check_x369_sign_zero_native.py",out/"rust"/"release"/"x369_sign_zero"])
    step("conditional-reference",[sys.executable,ROOT/"scripts/check_x369_conditional_learning_reference.py"])
    step("junction-reference",[sys.executable,ROOT/"scripts/check_x369_junction_learning_reference.py"])
    step("constituent-reference",[sys.executable,ROOT/"scripts/check_x369_constituent_reference.py"])
    step("bidi-credit-reference",[sys.executable,ROOT/"scripts/check_x369_bidi_credit_reference.py"])
    step("reconciliation-reference",[sys.executable,ROOT/"scripts/check_x369_reconciliation_reference.py"])
    step("persistent-credit-reference",[sys.executable,ROOT/"scripts/check_x369_persistent_credit_reference.py"])
    step("parallel-frame-reference",[sys.executable,ROOT/"scripts/check_x369_parallel_reference.py"])
    step("consumer-projection-reference",[sys.executable,ROOT/"scripts/check_x369_consumer_projection_reference.py"])
    binary=out/"rust"/"release"/"x369_corpus"
    step("native-corpus-functional",[sys.executable,ROOT/"scripts/check_x369_corpus_native.py",binary])
    step("integrated-reference",[sys.executable,ROOT/"scripts/check_x369_integrated_reference.py"])
    step("weighted-discovery-reference",[sys.executable,ROOT/"scripts/check_x369_weighted_discovery_reference.py"])
    step("group-confirmation-reference",[sys.executable,ROOT/"scripts/check_x369_group_confirmation_reference.py"])
    step("histogram-fibre-reference",[sys.executable,ROOT/"scripts/check_x369_histogram_fibre_reference.py"])
    step("raw-fit-packet-reference",[sys.executable,ROOT/"scripts/check_x369_raw_fit_packet_reference.py","--validator",ROOT/"gpu_dashi_x369_packet.py"])
    step("resident-decision-reference",[sys.executable,ROOT/"scripts/check_x369_resident_decision_reference.py","--validator",ROOT/"gpu_dashi_x369_packet.py"])
    step("local-fibre-reference",[sys.executable,ROOT/"scripts/check_x369_local_fibre_reference.py"])
    step("event-locality-reference",[sys.executable,ROOT/"scripts/check_x369_event_locality_reference.py"])
    step("event-fabric-reference",[sys.executable,ROOT/"scripts/check_x369_event_fabric_reference.py","--validator",ROOT/"gpu_dashi_x369_packet.py"])
    step("fusion-locality-reference",[sys.executable,ROOT/"scripts/check_x369_fusion_locality_reference.py"])
    step("credit-batch-functional",[sys.executable,ROOT/"scripts/check_x369_credit_batch.py",binary,out/"generation-control"])
    step("generation-packet-functional",[sys.executable,ROOT/"scripts/check_x369_generation_packet.py",out/"generation-control"])
    step("ranked-block-reference",[sys.executable,ROOT/"scripts/check_x369_ranked_block_reference.py"])
    step("collective-repair-reference",[sys.executable,ROOT/"scripts/check_x369_collective_reference.py"])
    step("device-repair-reference",[sys.executable,ROOT/"scripts/check_x369_device_repair_reference.py"])
    step("packed-queue-policy",[sys.executable,"-m","unittest","discover","-s",ROOT/"tests","-p","test_x369_packed_queue_policy.py"])
    step("resident-fence-policy",[sys.executable,"-m","unittest","discover","-s",ROOT/"tests","-p","test_x369_resident_fence_policy.py"])
    step("x369-integer-carrier-policy",[sys.executable,"-m","unittest","discover","-s",ROOT/"tests","-p","test_x369_integer_spirv.py"])
    step("block-section-functional",[sys.executable,ROOT/"scripts/check_x369_block_section.py",binary,out/"generation-control"])
    receipt["corpus_binary_sha256"]=digest(binary)
    receipt["parallel_corpus_functional"]=True  # native functional check includes frame intervention
    if a.cpu_only:
        if any(digest(ROOT/x)!=h for x,h in hashes.items()):
            receipt["status"]="SOURCE_CHANGED";save();return 3
        receipt["status"]="PASS_NATIVE_CPU_ONLY";save();return 0
    step("learned-dispatch-packet",[out/"rust"/"release"/"x369_constituent_packet",out])
    step("host-packet-admission",[sys.executable,ROOT/"scripts/check_x369_packet_host.py",out/"dispatch.json"])
    receipt["dispatch_sha256"]=digest(out/"dispatch.json")
    receipt["oracle_sha256"]=digest(out/"oracle.json")
    save()
    spv = out/"x369_selected_ports.spv"
    # Compile with the very same content-bound owner and target used at
    # submission. A separately compiled default-target SPIR-V is not a
    # reliable identity check on the eventual runtime shader.
    step("shader-build", [sys.executable,"-c",
        "import json,sys;from pathlib import Path;sys.path.insert(0,sys.argv[2]);from gpu_dashi_shader_build import build;"
        "d=Path(sys.argv[1]);code,receipt=build('x369_ternary_selected_ports','u32',cache=d/'shader-cache');"
        "(d/'x369_selected_ports.spv').write_bytes(code);"
        "(d/'shader-receipt.json').write_text(json.dumps(receipt,sort_keys=True))",out,ROOT])
    step("shader-validation",["spirv-val","--target-env","vulkan1.0",spv])
    shader=json.loads((out/"shader-receipt.json").read_text())
    if shader.get("binary_sha256")!=digest(spv):
        receipt["status"]="FAILED_SHADER_IDENTITY";save();return 4
    receipt["shader_receipt_sha256"]=digest(out/"shader-receipt.json")
    step("credit-shader-build",[sys.executable,"-c",
        "import json,sys;from pathlib import Path;sys.path.insert(0,sys.argv[2]);from gpu_dashi_shader_build import build;"
        "d=Path(sys.argv[1]);code,receipt=build('x369_ternary_credit_batch','u32',cache=d/'shader-cache');"
        "(d/'x369_credit_batch.spv').write_bytes(code);"
        "(d/'credit-shader-receipt.json').write_text(json.dumps(receipt,sort_keys=True))",out,ROOT])
    step("credit-shader-validation",["spirv-val","--target-env","vulkan1.0",out/"x369_credit_batch.spv"])
    credit=json.loads((out/"credit-shader-receipt.json").read_text())
    if credit.get("binary_sha256")!=digest(out/"x369_credit_batch.spv"):
        receipt["status"]="FAILED_CREDIT_SHADER_IDENTITY";save();return 4
    receipt["credit_spv_sha256"]=digest(out/"x369_credit_batch.spv")
    receipt["credit_shader_receipt_sha256"]=digest(out/"credit-shader-receipt.json")
    step("generation-shader-build",[sys.executable,"-c",
        "import json,sys;from pathlib import Path;sys.path.insert(0,sys.argv[2]);from gpu_dashi_shader_build import build;"
        "d=Path(sys.argv[1]);code,receipt=build('x369_ternary_generation','u32',cache=d/'shader-cache');"
        "(d/'x369_generation.spv').write_bytes(code);"
        "(d/'generation-shader-receipt.json').write_text(json.dumps(receipt,sort_keys=True))",out,ROOT])
    step("generation-shader-validation",["spirv-val","--target-env","vulkan1.0",out/"x369_generation.spv"])
    gen=json.loads((out/"generation-shader-receipt.json").read_text())
    if gen.get("binary_sha256")!=digest(out/"x369_generation.spv"):
        receipt["status"]="FAILED_GENERATION_SHADER_IDENTITY";save();return 4
    receipt["generation_spv_sha256"]=digest(out/"x369_generation.spv")
    receipt["generation_shader_receipt_sha256"]=digest(out/"generation-shader-receipt.json")
    step("block-shader-build",[sys.executable,"-c",
        "import json,sys;from pathlib import Path;sys.path.insert(0,sys.argv[2]);from gpu_dashi_shader_build import build;"
        "d=Path(sys.argv[1]);code,receipt=build('x369_ternary_block_section','u32',cache=d/'shader-cache');"
        "(d/'x369_block_section.spv').write_bytes(code);"
        "(d/'block-shader-receipt.json').write_text(json.dumps(receipt,sort_keys=True))",out,ROOT])
    step("block-shader-validation",["spirv-val","--target-env","vulkan1.0",out/"x369_block_section.spv"])
    block=json.loads((out/"block-shader-receipt.json").read_text())
    if block.get("binary_sha256")!=digest(out/"x369_block_section.spv"):
        receipt["status"]="FAILED_BLOCK_SHADER_IDENTITY";save();return 4
    receipt["block_spv_sha256"]=digest(out/"x369_block_section.spv")
    receipt["block_shader_receipt_sha256"]=digest(out/"block-shader-receipt.json")
    step("repair-shader-build",[sys.executable,"-c",
        "import json,sys;from pathlib import Path;sys.path.insert(0,sys.argv[2]);from gpu_dashi_shader_build import build;"
        "d=Path(sys.argv[1]);code,receipt=build('x369_ternary_block_repair','u32',cache=d/'shader-cache');"
        "(d/'x369_block_repair.spv').write_bytes(code);"
        "(d/'repair-shader-receipt.json').write_text(json.dumps(receipt,sort_keys=True))",out,ROOT])
    step("repair-shader-validation",["spirv-val","--target-env","vulkan1.0",out/"x369_block_repair.spv"])
    repair=json.loads((out/"repair-shader-receipt.json").read_text())
    if repair.get("binary_sha256")!=digest(out/"x369_block_repair.spv"):
        receipt["status"]="FAILED_REPAIR_SHADER_IDENTITY";save();return 4
    receipt["repair_spv_sha256"]=digest(out/"x369_block_repair.spv")
    receipt["repair_shader_receipt_sha256"]=digest(out/"repair-shader-receipt.json")
    step("weld-generation-shader-build",[sys.executable,"-c",
        "import json,sys;from pathlib import Path;sys.path.insert(0,sys.argv[2]);from gpu_dashi_shader_build import build;"
        "d=Path(sys.argv[1]);code,receipt=build(\'x369_ternary_weld_generation\',\'u32\',cache=d/\'shader-cache\');"
        "(d/\'x369_weld_generation.spv\').write_bytes(code);"
        "(d/\'weld-generation-shader-receipt.json\').write_text(json.dumps(receipt,sort_keys=True))",out,ROOT])
    step("weld-generation-shader-validation",["spirv-val","--target-env","vulkan1.0",out/"x369_weld_generation.spv"])
    weld=json.loads((out/"weld-generation-shader-receipt.json").read_text())
    if weld.get("binary_sha256")!=digest(out/"x369_weld_generation.spv"):
        receipt["status"]="FAILED_WELD_GENERATION_SHADER_IDENTITY";save();return 4
    receipt["weld_generation_spv_sha256"]=digest(out/"x369_weld_generation.spv")
    receipt["weld_generation_shader_receipt_sha256"]=digest(out/"weld-generation-shader-receipt.json")
    step("history-discovery-shader-build",[sys.executable,"-c",
        "import json,sys;from pathlib import Path;sys.path.insert(0,sys.argv[2]);from gpu_dashi_shader_build import build;"
        "d=Path(sys.argv[1]);code,receipt=build('x369_ternary_history_discovery','u32',cache=d/'shader-cache');"
        "(d/'x369_history_discovery.spv').write_bytes(code);"
        "(d/'history-discovery-shader-receipt.json').write_text(json.dumps(receipt,sort_keys=True))",out,ROOT])
    step("history-discovery-shader-validation",["spirv-val","--target-env","vulkan1.0",out/"x369_history_discovery.spv"])
    discovery=json.loads((out/"history-discovery-shader-receipt.json").read_text())
    if discovery.get("binary_sha256")!=digest(out/"x369_history_discovery.spv"):
        receipt["status"]="FAILED_HISTORY_DISCOVERY_SHADER_IDENTITY";save();return 4
    receipt["history_discovery_spv_sha256"]=digest(out/"x369_history_discovery.spv")
    receipt["history_discovery_shader_receipt_sha256"]=digest(out/"history-discovery-shader-receipt.json")
    if any(digest(ROOT/x)!=h for x,h in hashes.items()):
        receipt["status"]="SOURCE_CHANGED"
        save()
        return 3
    receipt.update(status="PASS_HOST_PREFLIGHT_ONLY",spv_sha256=digest(spv),x369_integer_spirv=True)
    save()
    return 0

if __name__=="__main__":
    raise SystemExit(main())
