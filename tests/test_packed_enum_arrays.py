from dwarffi import DFFI


def test_array_of_enums_without_a_known_base_type():
    ffi = DFFI({
        "metadata": {}, "symbols": {},
        "base_types": {"void": {"kind": "void", "size": 0, "signed": False, "endian": "little"}},
        "user_types": {
            "s": {
                "kind": "struct", "size": 4,
                "fields": {
                    "arr": {"offset": 0, "type": {"kind": "array", "count": 4, "subtype": {"kind": "enum", "name": "pe"}}}
                },
            }
        },
        "enums": {"pe": {"size": 1, "base": "void", "constants": {"PA": 0, "PB": 1, "PC": 5}}},
    })  # fmt: skip

    s = ffi.from_buffer("struct s", b"\x00\x01\x05\x00")
    assert [int(x) for x in s.arr] == [0, 1, 5, 0]
    assert bytes(s.arr) == b"\x00\x01\x05\x00"
    s.arr[3] = "PC"
    assert bytes(s) == b"\x00\x01\x05\x05"
    assert ffi.sizeof("enum pe[4]") == 4
