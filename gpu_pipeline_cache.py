"""Bounded Vulkan pipeline-cache transport within a sealed local campaign.

Only opaque bytes from a completed same-device cache are accepted.
Header checks are compatibility checks, not authentication of arbitrary
third-party driver data. The campaign parent authorizes each predecessor.
"""
import hashlib,json,os,struct
from pathlib import Path

MAX_CACHE=64*1024*1024
SCHEMA="dashi.vulkan.pipeline-cache.v1"

def sha(data):return hashlib.sha256(data).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)

def header(data,identity):
    require(type(data) is bytes and 32<=len(data)<=MAX_CACHE,"bounded pipeline cache bytes")
    size,version,vendor,device,uuid=struct.unpack_from("<IIII16s",data)
    require(size==32 and version==1 and vendor==identity["vendor_id"]
            and device==identity["device_id"] and uuid.hex()==identity["uuid"],"pipeline cache device header")
    return True

def context(props):
    paths=set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts=line.split(maxsplit=5)
        if len(parts)==6 and "libvulkan_radeon.so" in parts[5]:
            require(not parts[5].endswith(" (deleted)"),"deleted RADV mapping")
            paths.add(Path(parts[5]).resolve(strict=True))
    require(len(paths)==1,"unique mapped RADV")
    with paths.pop().open("rb") as f:driver=hashlib.file_digest(f,"sha256").hexdigest()
    require(driver==os.environ["X369_RADV_SHA256"],"actual mapped RADV identity")
    return dict(vendor_id=int(props.vendorID),device_id=int(props.deviceID),
        uuid=bytes(int(props.pipelineCacheUUID[i]) for i in range(16)).hex(),
        driver_version=int(props.driverVersion),api_version=int(props.apiVersion),
        driver_sha256=driver,plan_sha256=os.environ["X369_TRANSITION_PLAN_SHA"],
        shader_manifest_sha256=os.environ["X369_ADMITTED_SPIRV_SHA256"])

def load_seed(path,expected,identity):
    path=Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=65536,"bounded cache receipt")
    raw=path.read_bytes();require(sha(raw)==expected,"cache predecessor receipt hash")
    meta=json.loads(raw)
    require(meta["schema"]==SCHEMA and meta["identity"]==identity and meta["driver_returned"] is True,"cache context identity")
    blob=path.with_name("pipeline-cache.bin")
    require(blob.is_file() and not blob.is_symlink() and 32<=blob.stat().st_size<=MAX_CACHE,"bounded predecessor blob")
    data=blob.read_bytes()
    require(len(data)==meta["bytes"] and sha(data)==meta["sha256"],"cache predecessor binary hash")
    header(data,identity)
    return data

def read_driver_cache(vk,device,cache):
    """Raw CFFI API: require full success, never persist VK_INCOMPLETE."""
    ffi=vk.ffi
    size=ffi.new("size_t *")
    call=vk.lib.vkGetPipelineCacheData
    require(call(device,cache,size,ffi.NULL)==vk.VK_SUCCESS,"pipeline cache size query")
    capacity=int(size[0])
    require(32<=capacity<=MAX_CACHE,"bounded driver cache size")
    buf=ffi.new("char[]",capacity)
    require(call(device,cache,size,buf)==vk.VK_SUCCESS and 32<=int(size[0])<=capacity,"complete driver cache retrieval")
    return bytes(ffi.buffer(buf,int(size[0])))

def publish(directory,data,identity,seed_sha):
    directory=Path(directory)
    header(data,identity)
    row=dict(schema=SCHEMA,identity=identity,bytes=len(data),sha256=sha(data),
             seed_receipt_sha256=seed_sha,driver_returned=True)
    for path,raw in ((directory/"pipeline-cache.bin",data),(directory/"pipeline-cache.json",
            json.dumps(row,sort_keys=True,separators=(",",":"),allow_nan=False).encode())):
        with path.open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
    fd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return row
