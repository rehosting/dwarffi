import pytest

from dwarffi import DFFI

ISF = {
    "metadata": {},
    "base_types": {
        "int": {"kind": "int", "size": 4, "signed": True, "endian": "little"},
        "char": {"kind": "char", "size": 1, "signed": True, "endian": "little"},
        "pointer": {"kind": "int", "size": 8, "signed": False, "endian": "little"},
    },
    "user_types": {},
    "enums": {},
    "symbols": {},
}


def test_new_array_has_the_requested_type_after_others_were_freed():
    # Each array is freed before the next one is made, so CPython reuses its buffer address.
    ffi = DFFI(ISF)
    for _ in range(200):
        for ctype, count, size in (("char[4]", 4, 4), ("char[8]", 8, 8), ("int[2]", 2, 8), ("int[1]", 1, 4)):
            arr = ffi.new(ctype)
            assert (len(arr), ffi.sizeof(arr), bytes(arr)) == (count, size, bytes(size))
            del arr


@pytest.mark.parametrize(
    "bind",
    [
        lambda ffi: ffi.new("int[4]"),
        lambda ffi: ffi.from_buffer("int[4]", bytearray(16)),
        lambda ffi: ffi.from_buffer("int *", bytearray(16)),
        lambda ffi: ffi.from_address("int[4]", 0),
    ],
    ids=["new", "from_buffer", "from_buffer_pointer", "from_address"],
)
def test_arrays_leave_nothing_in_the_type_table(bind):
    ffi = DFFI(ISF, backend=bytearray(64))
    arrays = [bind(ffi) for _ in range(5)]
    assert ffi.types == {}
    arrays[0][1] = 7
    assert arrays[0][1] == 7
    assert ffi.sizeof(arrays[0]) == 16
