"""One process-local wrapper per live VkDevice identity.

Registry protects wrapper identity, not queue scheduling or driver reset
epochs. A borrowed/external device cannot be certified destroyed here;
its identity remains quarantined on close. Only successful destruction
by the original owning wrapper permits reuse of the numeric address.
"""
from threading import RLock

class RawDeviceOwners:
    def __init__(self):
        self._lock=RLock()
        self._owners={}

    def claim(self,address,owner):
        if type(address) is not int or address<=0:
            raise ValueError("invalid raw Vulkan device identity")
        with self._lock:
            if address in self._owners:
                raise RuntimeError("raw Vulkan device already owned or quarantined")
            self._owners[address]=owner

    def validate(self,address,owner):
        with self._lock:
            if self._owners.get(address) is not owner:
                raise RuntimeError("unregistered raw Vulkan wrapper")

    def destroyed(self,address,owner):
        # Caller must have already sealed the generation and completed
        # vkDestroyDevice. A wrapper cannot obtain this from a fence alone.
        with self._lock:
            self.validate(address,owner)
            del self._owners[address]

RAW_DEVICES=RawDeviceOwners()

def raw_device_address(vk,device):
    # Dispatchable handles in the Vulkan Python binding are cffi pointers.
    # Explicit integers are supported for binding-level host tests.
    if type(device) is int:return device
    return int(vk.ffi.cast("uintptr_t",device))
