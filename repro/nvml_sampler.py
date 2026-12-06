"""Read device memory/utilization through NVML without creating a CUDA context."""
import ctypes as C


class Memory(C.Structure):
    _fields_ = [('version', C.c_uint), ('total', C.c_ulonglong), ('reserved', C.c_ulonglong),
                ('free', C.c_ulonglong), ('used', C.c_ulonglong)]


class Utilization(C.Structure):
    _fields_ = [('gpu', C.c_uint), ('memory', C.c_uint)]


class Sampler:
    def __init__(self, uuid):
        self.lib = C.CDLL('libnvidia-ml.so.1')
        self.lib.nvmlInit_v2.argtypes = []
        self.lib.nvmlDeviceGetHandleByUUID.argtypes = [C.c_char_p, C.POINTER(C.c_void_p)]
        self.lib.nvmlDeviceGetMemoryInfo_v2.argtypes = [C.c_void_p, C.POINTER(Memory)]
        self.lib.nvmlDeviceGetUtilizationRates.argtypes = [C.c_void_p, C.POINTER(Utilization)]
        self.lib.nvmlShutdown.argtypes = []
        self.check(self.lib.nvmlInit_v2())
        self.handle = C.c_void_p()
        self.check(self.lib.nvmlDeviceGetHandleByUUID(uuid.encode(), C.byref(self.handle)))

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f'NVML returned error {code}')

    def read(self):
        mem, util = Memory(), Utilization()
        mem.version = C.sizeof(Memory) | (2 << 24)
        self.check(self.lib.nvmlDeviceGetMemoryInfo_v2(self.handle, C.byref(mem)))
        self.check(self.lib.nvmlDeviceGetUtilizationRates(self.handle, C.byref(util)))
        return {'memory_used_mib': mem.used / 2**20, 'driver_reserved_mib': mem.reserved / 2**20,
                'memory_including_driver_reserved_mib': (mem.used + mem.reserved) / 2**20,
                'utilization_percent': util.gpu}

    def close(self):
        self.check(self.lib.nvmlShutdown())
