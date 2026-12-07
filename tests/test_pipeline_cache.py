"""CPU-only cache ABI and opaque byte transport checks."""
import json,struct,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import cffi
from gpu_pipeline_cache import header,load_seed,publish,read_driver_cache,sha,MAX_CACHE

class PipelineCache(unittest.TestCase):
    def test_exact_context_and_blob(self):
        ident=dict(vendor_id=4098,device_id=26591,uuid="11"*16,driver_sha256="driver")
        data=struct.pack("<IIII16s",32,1,4098,26591,bytes.fromhex("11"*16))+b"opaque"
        self.assertTrue(header(data,ident))
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);publish(p,data,ident,None);m=p/"pipeline-cache.json";h=sha(m.read_bytes())
            self.assertEqual(load_seed(m,h,ident),data)
            for bad in (dict(ident,device_id=1),dict(ident,uuid="22"*16),dict(ident,driver_sha256="other")):
                with self.assertRaises(ValueError):load_seed(m,h,bad)
            with self.assertRaises(ValueError):load_seed(m,"0"*64,ident)
            (p/"pipeline-cache.bin").write_bytes(data+b"x")
            with self.assertRaises(ValueError):load_seed(m,h,ident)
        for offset in (0,4,8,12,16):
            bad=bytearray(data);bad[offset]^=1
            with self.assertRaises(ValueError):header(bytes(bad),ident)

    def test_bounded_raw_cffi_two_call(self):
        ffi=cffi.FFI();data=b"x"*40
        for n,result,actual in ((40,0,40),(40,5,40),(MAX_CACHE+1,0,40),(40,0,41),(40,0,31)):
            calls=[]
            def get(d,c,size,p):
                calls.append(1)
                if p==ffi.NULL:size[0]=n;return 0
                ffi.memmove(p,data,min(n,len(data)));size[0]=actual;return result
            vk=SimpleNamespace(ffi=ffi,lib=SimpleNamespace(vkGetPipelineCacheData=get),VK_SUCCESS=0)
            if (n,result,actual)==(40,0,40):self.assertEqual(read_driver_cache(vk,None,None),data)
            else:
                with self.assertRaises(ValueError):read_driver_cache(vk,None,None)
            self.assertEqual(len(calls),1 if n>MAX_CACHE else 2)
