"""Read-only GPU inventory, including graphics processes; never opens CUDA."""
import ctypes as C
import os
from pathlib import Path

from nvml_sampler import Memory, Utilization


class Process(C.Structure):
    _fields_ = [('pid', C.c_uint), ('used', C.c_ulonglong),
                ('gpu_instance', C.c_uint), ('compute_instance', C.c_uint)]


class Pci(C.Structure):
    _fields_ = [('legacy', C.c_char * 16), ('domain', C.c_uint), ('bus', C.c_uint),
                ('device', C.c_uint), ('device_id', C.c_uint),
                ('subsystem_id', C.c_uint), ('bus_id', C.c_char * 32)]


def pci_key(value):
    domain, bus, device = value.lower().split(':')
    return int(domain, 16), int(bus, 16), device


def is_idle(card):
    return (card['memory_total_mib'] >= 40960 and card['memory_used_mib'] < 200
            and card['utilization_percent'] <= 3 and not card['pids'])


def external_pids(card, owned_group, getpgid=os.getpgid):
    found = []
    for pid in card['pids']:
        try:
            if getpgid(pid) != owned_group:
                found.append(pid)
        except ProcessLookupError:
            continue
        except PermissionError:
            found.append(pid)  # Cannot prove ownership: yield the GPU.
    return found


def display_identity(pid):
    """Allow only the already-running system Xorg, with its exact PID lifetime."""
    directory = Path('/proc') / str(pid)
    try:
        command = (directory / 'cmdline').read_bytes().split(b'\0')[0].decode()
        uid = directory.stat().st_uid
        fields = (directory / 'stat').read_text().rsplit(')', 1)[1].split()
        if command == '/usr/lib/xorg/Xorg' and uid != os.getuid():
            return {'pid': pid, 'uid': uid, 'start_ticks': int(fields[19]), 'command': command}
    except (OSError, ValueError, IndexError):
        pass
    return None


class Fleet:
    def __init__(self):
        self.lib = C.CDLL('libnvidia-ml.so.1')
        signatures = {
            'nvmlInit_v2': [], 'nvmlShutdown': [],
            'nvmlDeviceGetCount_v2': [C.POINTER(C.c_uint)],
            'nvmlDeviceGetHandleByIndex_v2': [C.c_uint, C.POINTER(C.c_void_p)],
            'nvmlDeviceGetUUID': [C.c_void_p, C.c_char_p, C.c_uint],
            'nvmlDeviceGetName': [C.c_void_p, C.c_char_p, C.c_uint],
            'nvmlDeviceGetPciInfo_v3': [C.c_void_p, C.POINTER(Pci)],
            'nvmlDeviceGetMemoryInfo_v2': [C.c_void_p, C.POINTER(Memory)],
            'nvmlDeviceGetUtilizationRates': [C.c_void_p, C.POINTER(Utilization)],
            'nvmlDeviceGetComputeRunningProcesses_v2': [C.c_void_p, C.POINTER(C.c_uint), C.POINTER(Process)],
            'nvmlDeviceGetGraphicsRunningProcesses_v2': [C.c_void_p, C.POINTER(C.c_uint), C.POINTER(Process)],
        }
        for name, args in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes, function.restype = args, C.c_uint
        self.check(self.lib.nvmlInit_v2())
        count = C.c_uint()
        self.check(self.lib.nvmlDeviceGetCount_v2(C.byref(count)))
        self.devices = {}
        for index in range(count.value):
            handle, name, uuid, pci = C.c_void_p(), C.create_string_buffer(256), C.create_string_buffer(128), Pci()
            self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(index, C.byref(handle)))
            self.check(self.lib.nvmlDeviceGetName(handle, name, len(name)))
            self.check(self.lib.nvmlDeviceGetUUID(handle, uuid, len(uuid)))
            self.check(self.lib.nvmlDeviceGetPciInfo_v3(handle, C.byref(pci)))
            self.devices[index] = (handle, {'index': index, 'name': name.value.decode(),
                                          'uuid': uuid.value.decode(), 'pci': pci.bus_id.decode()})
        self.display_baseline = {}
        for handle, _ in self.devices.values():
            for pid in self.processes(handle, 'Graphics'):
                identity = display_identity(pid)
                if identity:
                    self.display_baseline[pid] = identity

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f'NVML error {code}; no GPU workload may start without a working guard')

    def processes(self, handle, kind):
        function = getattr(self.lib, f'nvmlDeviceGet{kind}RunningProcesses_v2')
        count = C.c_uint()
        code = function(handle, C.byref(count), None)
        if code not in (0, 7):  # NVML_ERROR_INSUFFICIENT_SIZE
            self.check(code)
        if count.value == 0:
            return {}
        for _ in range(4):
            if count.value > 4096:
                raise RuntimeError('Unexpected GPU process count')
            count.value += 8
            rows = (Process * count.value)()
            code = function(handle, C.byref(count), rows)
            if code == 7:
                continue
            self.check(code)
            return {int(rows[i].pid): rows[i].used / 2**20 for i in range(count.value)}
        raise RuntimeError('GPU process inventory kept changing; defer evaluation')

    def read(self, index):
        handle, identity = self.devices[index]
        memory, util = Memory(), Utilization()
        memory.version = C.sizeof(Memory) | (2 << 24)
        self.check(self.lib.nvmlDeviceGetMemoryInfo_v2(handle, C.byref(memory)))
        self.check(self.lib.nvmlDeviceGetUtilizationRates(handle, C.byref(util)))
        compute = self.processes(handle, 'Compute')
        graphics = self.processes(handle, 'Graphics')
        display = [pid for pid, used in graphics.items()
                   if pid not in compute and used <= 16 and pid in self.display_baseline
                   and display_identity(pid) == self.display_baseline[pid]]
        return {**identity, 'memory_total_mib': memory.total / 2**20,
                'memory_used_mib': memory.used / 2**20,
                'driver_reserved_mib': memory.reserved / 2**20,
                'memory_including_driver_reserved_mib': (memory.used + memory.reserved) / 2**20,
                'utilization_percent': int(util.gpu), 'compute_pids': sorted(compute),
                'graphics_pids': sorted(graphics), 'graphics_memory_mib': graphics,
                'baseline_display_pids': display, 'all_pids': sorted(set(compute) | set(graphics)),
                'pids': sorted((set(compute) | set(graphics)) - set(display))}

    def snapshot(self):
        return [self.read(index) for index in self.devices]

    def close(self):
        self.check(self.lib.nvmlShutdown())
