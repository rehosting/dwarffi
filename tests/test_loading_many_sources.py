import shutil

import pytest

from dwarffi import DFFI
from dwarffi.utils import get_dwarf2json_path

needs_compiler = pytest.mark.skipif(
    not get_dwarf2json_path() or not shutil.which("gcc"), reason="needs dwarf2json and gcc"
)


def _isf(base_types=None, user_types=None):
    return {
        "metadata": {}, "enums": {}, "symbols": {},
        "base_types": base_types or {}, "user_types": user_types or {},
    }  # fmt: skip


def _int(size):
    return {"size": size, "signed": False, "kind": "int", "endian": "little"}


@needs_compiler
def test_every_cdef_is_kept():
    ffi = DFFI()
    for i in range(6):
        ffi.cdef(f"struct t{i} {{ int a[{i + 1}]; }} g;")
    assert [ffi.sizeof(f"struct t{i}") for i in range(6)] == [4 * (i + 1) for i in range(6)]


def test_every_dict_is_kept():
    ffi = DFFI()
    for i in range(12):
        ffi.load_isf(_isf({f"b{i}": _int(1)}))
    assert [i for i in range(12) if ffi.get_type(f"b{i}") is None] == []


def test_loading_a_dict_twice_does_nothing():
    isf = _isf({"u8": _int(1)})
    ffi = DFFI(isf)
    ffi.load_isf(isf)
    assert len(ffi.vtypejsons) == 1
    ffi.load_isf(dict(isf))
    assert len(ffi.vtypejsons) == 2


def test_types_used_before_a_load_see_the_new_definitions():
    def field(offset, kind, name):
        return {"offset": offset, "type": {"kind": kind, "name": name}}

    outer = {"kind": "struct", "size": 8, "fields": {
        "n": field(0, "base", "u32"), "in": field(4, "struct", "inner")}}  # fmt: skip
    ffi = DFFI(_isf({"u32": _int(4)}, {"outer": outer}))
    inst = ffi.from_buffer("struct outer", bytes(4) + b"\x05\0\0\0")
    assert inst.n == 0
    with pytest.raises(KeyError):
        getattr(inst, "in")

    inner = {"kind": "struct", "size": 4, "fields": {"x": field(0, "base", "u32")}}
    ffi.load_isf(_isf(user_types={"inner": inner}))
    assert getattr(inst, "in").x == 5
    assert getattr(ffi.new("struct outer"), "in").x == 0
