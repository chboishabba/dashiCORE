"""Host-side generation seal for shared resident Vulkan allocations.

Externally synchronized by the existing single queue owner. No reset,
device-idle, or physical retirement is inferred from a host token.
"""

class ResidentGeneration:
    def __init__(self):
        self._epoch=object()
        self._live=set()
        self._poisoned=False
        self._closed=False

    def admit(self):
        self.available()
        token=object()
        self._live.add(token)
        return self._epoch,token

    def available(self):
        if self._closed or self._poisoned:
            raise RuntimeError("resident device generation unavailable")

    def validate(self,receipt):
        self.available()
        if receipt[0] is not self._epoch or receipt[1] not in self._live:
            raise RuntimeError("stale resident generation receipt")

    def poison(self,receipt):
        # Repeated poisoning is safe; never reopen the generation.
        if receipt[0] is not self._epoch or receipt[1] not in self._live:
            raise RuntimeError("stale resident poison receipt")
        self._poisoned=True

    def release(self,receipt):
        self.validate(receipt)
        self._live.remove(receipt[1])

    def may_close(self):
        self.available()
        if self._live:
            raise RuntimeError("resident generation has live resources")

    def seal(self):
        self.may_close()
        self._closed=True
