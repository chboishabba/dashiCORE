"""CPU-only admitted SPIR-V byte identity controls."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from gpu_vulkan_stream import admitted_spirv
def sha(b):return hashlib.sha256(b).hexdigest()
class Cache(unittest.TestCase):
    def test_exact_and_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);source=p/"x.comp";src=b"#version 450\nvoid main(){}"
            source.write_bytes(src)
            code=bytes.fromhex("03022307")+"00000000".encode()*2
            (p/"shader-binaries").mkdir();blob=p/"shader-binaries"/(sha(code)+".spv");blob.write_bytes(code)
            m=p/"manifest.json";m.write_text(json.dumps(dict(schema="x369.shader-admission.v1",passed=True,gpu_executed=False,
                shaders=[dict(path="spv/comp/x.comp",sha256=sha(src),spv_sha256=sha(code))])))
            h=sha(m.read_bytes())
            def read(s=src,d=h):return admitted_spirv(source,"x",s,manifest_path=m,manifest_sha256=d)
            self.assertEqual(read(),code)
            with self.assertRaises(ValueError):read(src+b" ")
            with self.assertRaises(ValueError):read(d="0"*64)
            blob.write_bytes(code[:-1]+b"x")
            with self.assertRaises(ValueError):read()
