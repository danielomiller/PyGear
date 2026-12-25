"""Headless benchmark: python bench_fps.py [--profile]

Runs a synthetic ROM that keeps the CPU busy copying RAM, with a full
background, 40 sprites and all four PSG channels sounding.  Real games vary.
"""
import cProfile
import os
import pstats
import random
import sys
import tempfile
import time

from pygear.cartridge import Cartridge
from pygear.console import GameGearConsole

WARMUP, FRAMES, REPEATS = 20, 100, 3

ROM = bytearray(0x8000)
ROM[0x0000:0x0014] = bytes([
    0x31, 0xF0, 0xDF,        # LD SP,$DFF0
    0xED, 0x56, 0xFB,        # IM 1 ; EI
    0x21, 0x00, 0xC0,        # loop: LD HL,$C000
    0x06, 0x00,              #       LD B,0
    0x7E, 0x3C, 0x77, 0x23,  # copy: LD A,(HL) ; INC A ; LD (HL),A ; INC HL
    0x10, 0xFA,              #       DJNZ copy
    0xC3, 0x06, 0x00,        #       JP loop
])
ROM[0x0038:0x003F] = bytes([
    0xF5, 0xDB, 0xBF, 0xF1,  # PUSH AF ; IN A,($BF) ; POP AF
    0xFB, 0xED, 0x4D,        # EI ; RETI
])


def make_console() -> GameGearConsole:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "bench.gg")
        with open(path, "wb") as f:
            f.write(ROM)
        console = GameGearConsole(Cartridge(path), no_bios=True)

    vdp, rnd = console.vdp, random.Random(1)
    vdp.vram[:0x3F00]       = bytes(rnd.randrange(256) for _ in range(0x3F00))
    vdp.vram[0x3F00:0x3F28] = bytes(rnd.randrange(24, 160) for _ in range(40))
    vdp.vram[0x3F28]        = 0xD0
    vdp.vram[0x3F80:0x3FD0] = bytes(rnd.randrange(256) for _ in range(80))
    vdp.cram[:]             = bytes(rnd.randrange(256) for _ in range(64))
    for reg, value in ((1, 0x60), (2, 0x0E), (5, 0x7E), (6, 0x00)):
        vdp.port_write(0xBF, value)
        vdp.port_write(0xBF, 0x80 | reg)
    for value in (0x8E, 0x0F, 0x90, 0xA5, 0x12, 0xB2, 0xC3, 0x08, 0xD4, 0xE4, 0xF6):
        console.psg.write(value)
    return console


def main() -> None:
    console = make_console()
    print(f"CPU core: {type(console.cpu).__module__}")
    for _ in range(WARMUP):
        console.step_frame()

    best = float("inf")
    for _ in range(REPEATS):
        start = time.perf_counter()
        for _ in range(FRAMES):
            console.step_frame()
        best = min(best, (time.perf_counter() - start) / FRAMES)
    print(f"{best * 1000:.2f} ms/frame  ({1 / best:.0f} FPS, emulation only)")

    if "--profile" in sys.argv:
        with cProfile.Profile() as prof:
            for _ in range(FRAMES):
                console.step_frame()
        pstats.Stats(prof).sort_stats("tottime").print_stats(18)


if __name__ == "__main__":
    main()
