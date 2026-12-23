import pytest

from dwarffi import DFFI


def _isf(endian="little", pointer_size=4):
    def base(kind, size, signed=False):
        return {"kind": kind, "size": size, "signed": signed, "endian": endian}

    def field(offset, name, count=None):
        info = {"kind": "base", "name": name}
        if count is not None:
            info = {"kind": "array", "count": count, "subtype": info}
        return {"offset": offset, "type": info}

    return {
        "metadata": {}, "enums": {}, "symbols": {},
        "base_types": {
            "u32": base("int", 4), "u16": base("int", 2), "char": base("char", 1, True),
            "le32": {**base("int", 4), "endian": "little"},
            "pointer": base("int", pointer_size),
        },
        "user_types": {
            "mix": {"kind": "struct", "size": 12, "fields": {
                "a": field(0, "u32"), "b": field(4, "u16"), "c": field(6, "u16")}},
            "both": {"kind": "struct", "size": 8, "fields": {"a": field(0, "u32"), "b": field(4, "le32")}},
            "names": {"kind": "struct", "size": 8, "fields": {
                "name": field(0, "char", 4), "after": field(4, "char", 4), "flex": field(4, "char", 0)}},
        },
    }  # fmt: skip


@pytest.mark.parametrize("endian", ["little", "big"])
def test_unpack_uses_the_byte_order_of_the_target(endian):
    ffi = DFFI(_isf(endian))
    raw = b"".join(n.to_bytes(size, endian) for n, size in ((1, 4), (2, 2), (3, 2), (0, 4)))
    assert ffi.unpack(ffi.from_buffer("struct mix", raw)) == (1, 2, 3)


def test_unpack_refuses_a_struct_of_mixed_byte_order():
    ffi = DFFI(_isf("big"))
    with pytest.raises(TypeError, match="cannot be bulk-unpacked"):
        ffi.unpack(ffi.new("struct both"))


@pytest.mark.parametrize("live", [False, True], ids=["buffer", "backend"])
def test_string_stops_at_the_end_of_the_array(live):
    memory = bytearray(b"ABCDEFG\0")
    ffi = DFFI(_isf(), backend=memory)
    s = ffi.from_address("struct names", 0) if live else ffi.from_buffer("struct names", memory)
    assert ffi.string(s.name) == b"ABCD"
    assert ffi.string(s.after) == b"EFG"
    assert ffi.string(s.name, maxlen=2) == b"AB"
    assert ffi.string(s.name, maxlen=6) == b"ABCDEF"  # an explicit limit wins, as in CFFI
    if not live:
        assert ffi.string(s.flex) == b"EFG"  # a flexible array has no length to stop at


def test_dimensions_are_read_from_the_left():
    ffi = DFFI(_isf())
    arr = ffi.new("u16[2][3]")
    assert (len(arr), len(arr[0]), ffi.sizeof(arr)) == (2, 3, 12)
    arr[1][2] = 7
    assert bytes(arr) == bytes(10) + b"\x07\x00"
    pointers = ffi.typeof("u16 *[4]")
    assert (pointers["kind"], pointers["count"], pointers["subtype"]["kind"]) == ("array", 4, "pointer")


def test_array_of_an_unknown_type_is_an_error():
    ffi = DFFI(_isf())
    assert ffi.typeof("nosuch[4]") is None
    with pytest.raises(KeyError, match="nosuch"):
        ffi.sizeof("nosuch[4]")
    with pytest.raises(ValueError, match="nosuch"):
        ffi.new("struct nosuch[4]")
    # A pointer to a type that is only declared is normal C
    assert ffi.sizeof("struct nosuch *") == 4


@pytest.mark.parametrize("size", [4, 8])
def test_pointers_wrap_to_the_pointer_size(size):
    ffi = DFFI(_isf(pointer_size=size))
    top = (1 << (8 * size)) - 1
    assert ffi.cast("void *", -1).address == top
    assert ffi.cast("void *", -1) == ffi.from_buffer("void *", b"\xff" * size)[0]
    assert (ffi.cast("char *", 0) - 1).address == top
    assert (ffi.cast("char *", top) + 1).address == 0
