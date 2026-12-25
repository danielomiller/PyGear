"""The compiled Z80 core must behave exactly like the pure-Python one."""

import random

import pytest

from pygear.cartridge import Cartridge
from pygear.cpu.z80 import COMPILED, PyZ80, Z80
from pygear.memory.bus import MemoryBus

pytestmark = pytest.mark.skipif(not COMPILED, reason="compiled Z80 core not built")

PREFIXES = [(), (0xCB,), (0xED,), (0xDD,), (0xFD,), (0xDD, 0xCB), (0xFD, 0xCB)]
REG8  = ['A', 'F', 'B', 'C', 'D', 'E', 'H', 'L',
         'A_', 'F_', 'B_', 'C_', 'D_', 'E_', 'H_', 'L_', 'I']
REG16 = ['IX', 'IY', 'SP', 'PC']


class LoggingBus:
    """64 KB of flat RAM that logs every access and undoes its writes."""

    def __init__(self, mem):
        self.mem = bytearray(mem)
        self.log = []
        self.undo = []

    def read(self, addr):
        self.log.append(('r', addr))
        return self.mem[addr]

    def write(self, addr, value):
        self.log.append(('w', addr, value))
        self.poke(addr, value)

    def poke(self, addr, value):
        self.undo.append((addr, self.mem[addr]))
        self.mem[addr] = value

    def take_log(self):
        log, self.log = self.log, []
        while self.undo:
            addr, value = self.undo.pop()
            self.mem[addr] = value
        return log


class Ports:
    def __init__(self, log, bus=None):
        self.log = log
        self.bus = bus

    def read(self, port):
        self.log.append(('in', port))
        return (port * 7 + 3) & 0xFF

    def write(self, port, value):
        self.log.append(('out', port, value))
        if self.bus is not None and port == 0x3E:
            self.bus.set_mem_ctrl(value)


class SharedLogPorts(Ports):
    def __init__(self, bus):
        self._bus = bus
        self.bus = None

    @property
    def log(self):
        return self._bus.log


def random_state(rnd):
    s = {r: rnd.randrange(0x100) for r in REG8}
    s.update({r: rnd.randrange(0x10000) for r in REG16})
    s.update(R=rnd.randrange(0x80), IM=rnd.randrange(3), cycles=0,
             halted=rnd.random() < 0.05, _int_pending=rnd.random() < 0.1,
             _nmi_pending=rnd.random() < 0.05, _ei_delay=rnd.random() < 0.1,
             IFF1=rnd.random() < 0.5, IFF2=rnd.random() < 0.5)
    return s


@pytest.mark.parametrize("prefix", PREFIXES, ids=lambda p: bytes(p).hex() or "main")
def test_every_opcode_matches(prefix):
    rnd  = random.Random(1)
    mem  = rnd.randbytes(0x10000)
    cpus = []
    for cls in (PyZ80, Z80):
        bus = LoggingBus(mem)
        cpus.append((cls(bus, SharedLogPorts(bus)), bus))

    for op in range(256):
        for _ in range(12):
            state = random_state(rnd)
            state.update(halted=False, _int_pending=False, _nmi_pending=False)
            code = list(prefix)
            if len(prefix) == 2:
                code.append(rnd.randrange(256))  # displacement precedes opcode
            code.append(op)
            results = []
            for cpu, bus in cpus:
                for i, b in enumerate(code):
                    bus.poke((state['PC'] + i) & 0xFFFF, b)
                cpu.set_state(state)
                cycles = cpu.step()
                results.append((cycles, cpu.get_state(), bus.take_log()))
            assert results[0] == results[1], f"{bytes(code).hex()} from {state}"


@pytest.mark.parametrize("codemasters", [False, True])
def test_random_programs_on_real_bus_match(tmp_path, codemasters):
    """Covers direct page access: bank switches, cart RAM and BIOS unmapping."""
    rnd = random.Random(2)
    rom = bytearray(rnd.randbytes(0x20000))
    if codemasters:
        rom[0x7FE6:0x7FE8] = (sum(rom[:0x7FE6]) & 0xFFFF).to_bytes(2, "little")
    path = tmp_path / "t.gg"
    path.write_bytes(rom)
    cart = Cartridge(str(path))
    assert cart.is_codemasters == codemasters
    bios = rnd.randbytes(0x400)

    # Program fragments that switch banks, enable cart RAM and unmap the BIOS
    switches = ([bytes([0x3E, v, 0x32, 0x00, a, 0x3A, 0x10, a])       # LD (a00),A
                 for v in (3, 5, 0x82) for a in (0x00, 0x40, 0x80)] if codemasters else
                [bytes([0x3E, v, 0x32, r, 0xFF, 0x3A, 0x10, 0x80])    # LD ($FFxx),A
                 for v in (3, 6, 0x08, 0x0C) for r in range(0xFC, 0x100)])
    switches += [bytes([0x3E, 0x10, 0xD3, 0x3E]),                     # OUT ($3E),A
                 bytes([0x32, 0x20, 0x80]), bytes([0x3A, 0x20, 0x80])]

    for _ in range(40):
        ram = b"".join(rnd.choice(switches) if rnd.random() < 0.5
                       else rnd.randbytes(3) for _ in range(3000))[:0x2000]
        state = random_state(rnd)
        state.update(PC=0xC000 + rnd.randrange(0x1000), halted=False)
        results = []
        for cls in (PyZ80, Z80):
            bus = MemoryBus(cart)
            bus.load_bios(bios)
            bus.ram.set_state({'mem': ram})
            log = []
            cpu = cls(bus, Ports(log, bus))
            cpu.set_state(state)
            trace = []
            for _ in range(40):
                trace.append((cpu.run_cycles(50), cpu.get_state()))
            results.append((trace, log, bus.get_state()))
        assert results[0] == results[1]
