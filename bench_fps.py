"""Headless FPS benchmark for PyGear.

Creates a minimal synthetic ROM (all NOPs + a halt loop so the Z80 stays
busy), runs the emulator for a fixed number of frames, and reports the
frame rate and per-subsystem timing.
"""
import sys, time
sys.path.insert(0, '.')

import numpy as np

# ---------------------------------------------------------------------------
# Build a minimal ROM: bank 0 filled with NOP (0x00), entry at 0x0000
# jumps into a halt loop so the CPU is always running.
# ---------------------------------------------------------------------------
ROM_SIZE = 0x8000   # 32 KB (one full bank)
rom = bytearray(ROM_SIZE)

# Z80 halt loop at 0x0000:  HALT  (0x76)  then  JP 0x0000  (0xC3 0x00 0x00)
rom[0x0000] = 0x76        # HALT — waits for interrupt
rom[0x0001] = 0xC3        # JP nn
rom[0x0002] = 0x00
rom[0x0003] = 0x00

# RST 38h interrupt handler at 0x0038: EI + RETI
# (VBlank/line IRQs land here on a plain Z80 without a proper vector table)
rom[0x0038] = 0xFB        # EI
rom[0x0039] = 0xC9        # RET

# Write the ROM to a temp file
import tempfile, os
tf = tempfile.NamedTemporaryFile(suffix='.gg', delete=False)
tf.write(rom)
tf.close()
rom_path = tf.name

# ---------------------------------------------------------------------------
# Boot the console
# ---------------------------------------------------------------------------
from pygear.cartridge import Cartridge
from pygear.console import GameGearConsole

cart    = Cartridge(rom_path)
console = GameGearConsole(cart, no_bios=True)

# Enable VDP display so render_line is exercised
console.vdp.regs[1] = 0x40   # display enable
console.vdp.regs[2] = 0x0E   # name table at 0x3800

# Enable VBlank interrupt so the CPU wakes from HALT each frame
console.vdp.regs[1] |= 0x20
console.cpu.IFF1 = True
console.cpu.IFF2 = True

WARMUP_FRAMES  = 30
BENCH_FRAMES   = 300
TOTAL_FRAMES   = WARMUP_FRAMES + BENCH_FRAMES

print(f"Warming up ({WARMUP_FRAMES} frames)…", flush=True)
for _ in range(WARMUP_FRAMES):
    console.step_frame()

print(f"Benchmarking ({BENCH_FRAMES} frames)…", flush=True)

# --- Per-subsystem timing ---
import cProfile, pstats, io

pr = cProfile.Profile()
pr.enable()

t0 = time.perf_counter()
for _ in range(BENCH_FRAMES):
    console.step_frame()
t1 = time.perf_counter()

pr.disable()

elapsed = t1 - t0
fps     = BENCH_FRAMES / elapsed
ms_per  = elapsed / BENCH_FRAMES * 1000

print()
print("=" * 55)
print(f"  Frames      : {BENCH_FRAMES}")
print(f"  Elapsed     : {elapsed:.3f} s")
print(f"  FPS         : {fps:.1f}")
print(f"  ms / frame  : {ms_per:.2f}")
print("=" * 55)
print()

# Top 15 hotspots
s  = io.StringIO()
ps = pstats.Stats(pr, stream=s).sort_stats('cumulative')
ps.print_stats(15)
print(s.getvalue())

os.unlink(rom_path)
