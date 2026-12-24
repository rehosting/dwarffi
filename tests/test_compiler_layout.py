"""
Compares dwarffi with real compilers: random structs are initialised in C, and the bytes the
compiler lays down must read back as those values, in both byte orders.
"""

import random
import shutil
import struct
import subprocess

import pytest

from dwarffi import DFFI
from dwarffi.utils import get_dwarf2json_path

pytestmark = pytest.mark.skipif(
    not get_dwarf2json_path() or not shutil.which("clang"), reason="needs dwarf2json and clang"
)

# (clang target, is big-endian)
TARGETS = [
    ("x86_64-linux-gnu", False),
    ("mipsel-linux-gnu", False),
    ("mips-linux-gnu", True),
    ("powerpc64-linux-gnu", True),
]

# The two ways DWARF gives the position of a bitfield. Tuning for LLDB makes clang write the
# second one, which is also what GCC writes for DWARF 5.
BIT_OFFSETS = {"bit_offset": ["-gdwarf-4"], "data_bit_offset": ["-gdwarf-4", "-glldb"]}

INTS = [
    ("signed char", 8, True), ("unsigned char", 8, False),
    ("short", 16, True), ("unsigned short", 16, False),
    ("int", 32, True), ("unsigned int", 32, False),
    ("long long", 64, True), ("unsigned long long", 64, False),
]  # fmt: skip


@pytest.fixture(params=[(t, b) for t in TARGETS for b in BIT_OFFSETS], ids=lambda p: f"{p[0][0]}-{p[1]}")
def build(request, tmp_path):
    """Returns a function that compiles C source and gives (ffi, {variable: its bytes})."""
    (target, big), bit_offset = request.param

    def _build(source):
        (tmp_path / "t.c").write_text(source)
        obj = tmp_path / "t.o"
        cmd = ["clang", f"--target={target}", "-g", *BIT_OFFSETS[bit_offset], "-w", "-O0", "-c"]
        res = subprocess.run([*cmd, str(tmp_path / "t.c"), "-o", str(obj)], capture_output=True, text=True)
        if res.returncode:
            pytest.skip(f"clang cannot build for {target}: {res.stderr[:200]}")
        ffi = DFFI()
        ffi.load_elf(str(obj))
        data = _section(obj.read_bytes(), b".data", ">" if big else "<")
        blobs = {}
        for name, sym in ffi.symbols.items():
            if name.startswith("v") and sym.type_info.get("kind") == "struct":
                start = sym.address
                blobs[name] = data[start : start + ffi.sizeof(f"struct {sym.type_info['name']}")]
        return ffi, blobs

    return _build


def _section(elf, wanted, order):
    """The contents of an ELF section."""
    if elf[4] == 2:
        shoff, (shentsize, shnum, shstrndx) = struct.unpack_from(order + "Q", elf, 40)[0], struct.unpack_from(order + "3H", elf, 58)
        fmt = order + "2I4Q"
    else:
        shoff, (shentsize, shnum, shstrndx) = struct.unpack_from(order + "I", elf, 32)[0], struct.unpack_from(order + "3H", elf, 46)
        fmt = order + "6I"
    headers = [struct.unpack_from(fmt, elf, shoff + i * shentsize) for i in range(shnum)]
    names = headers[shstrndx][4]
    for name, _, _, _, offset, size in headers:
        if elf[names + name :].split(b"\0", 1)[0] == wanted:
            return elf[offset : offset + size]
    raise AssertionError(f"no {wanted!r} section")


def _check(build, prelude, make_field, count=30):
    """Reads and writes every field of ``count`` random structs made of ``make_field(rng)``."""
    rng = random.Random(1)
    source, expected = prelude, []
    for i in range(count):
        fields = [make_field(rng) for _ in range(rng.randint(2, 8))]
        packed = "__attribute__((packed))" if i % 3 == 0 else ""
        decls = " ".join(f"{ctype} f{n}{suffix};" for n, (ctype, suffix, _) in enumerate(fields))
        values = ", ".join(_literal(v) for _, _, v in fields)
        # The leading 1 keeps the variable out of .bss.
        source += f"struct S{i} {{ char one; {decls} }} {packed}; struct S{i} v{i} = {{ 1, {values} }};\n"
        expected.append([v for _, _, v in fields])

    ffi, blobs = build(source)
    for i, values in enumerate(expected):
        raw = blobs[f"v{i}"]
        inst = ffi.from_buffer(f"struct S{i}", raw)
        assert [getattr(inst, f"f{n}") for n in range(len(values))] == values, source.splitlines()[i]
        for n, value in enumerate(values):
            # Clear the field, then put it back: only its own bits may change.
            setattr(inst, f"f{n}", 0)
            assert getattr(inst, f"f{n}") == 0
            others = [getattr(inst, f"f{k}") for k in range(len(values)) if k != n]
            assert others == values[:n] + values[n + 1 :]
            setattr(inst, f"f{n}", value)
            assert bytes(inst) == raw


def _literal(value):
    return f"(-{-value - 1}LL - 1)" if value < 0 else f"{int(value)}ULL"


def _int_bitfield(rng):
    ctype, bits, signed = rng.choice(INTS)
    # Not the full width: clang then writes a plain member, even if it is not byte-aligned.
    width = rng.randint(1, bits - 1)
    value = rng.getrandbits(width)
    if signed and value >> (width - 1):
        value -= 1 << width
    return ctype, f":{width}", value


def test_integer_bitfields(build):
    _check(build, "", _int_bitfield)


def test_bool_bitfields(build):
    def field(rng):
        return ("_Bool", ":1", rng.random() < 0.5) if rng.random() < 0.7 else _int_bitfield(rng)

    _check(build, "", field)


def test_enum_bitfields(build):
    prelude = """
        enum plain { P0, P1, P2, P3 };
        enum negative { N1 = -1, N0, N2 };
        enum __attribute__((packed)) small { S0, S1, S2, S3 };
    """

    def field(rng):
        kind = rng.choice(["plain", "negative", "small", "int"])
        if kind == "int":
            return _int_bitfield(rng)
        return f"enum {kind}", ":3", rng.randint(-1, 1) if kind == "negative" else rng.randint(0, 3)

    _check(build, prelude, field)


def test_ip_header(build):
    ffi, _ = build(
        """
        struct iphdr {
        #if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
            unsigned char version:4, ihl:4;
        #else
            unsigned char ihl:4, version:4;
        #endif
            unsigned char tos;
        } hdr = { 1, 1, 1 };
        """
    )
    hdr = ffi.from_buffer("struct iphdr", b"\x45\x00")
    assert (hdr.version, hdr.ihl) == (4, 5)
    hdr.version = 6
    assert bytes(hdr) == b"\x65\x00"
