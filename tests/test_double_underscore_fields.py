import pytest

from dwarffi import DFFI


@pytest.fixture
def ffi():
    def field(offset):
        return {"offset": offset, "type": {"kind": "base", "name": "int"}}

    return DFFI({
        "metadata": {}, "enums": {}, "symbols": {},
        "base_types": {"int": {"kind": "int", "size": 4, "signed": True, "endian": "little"}},
        "user_types": {"task": {"kind": "struct", "size": 8, "fields": {"__state": field(0), "pid": field(4)}}},
    })  # fmt: skip


def test_fields_starting_with_two_underscores(ffi):
    task = ffi.new("struct task", {"__state": 7, "pid": 3})
    assert bytes(task) == b"\x07\0\0\0\x03\0\0\0"
    assert getattr(task, "__state") == 7  # noqa: B009
    setattr(task, "__state", 9)  # noqa: B010
    assert ffi.to_dict(task) == {"__state": 9, "pid": 3}
    assert "__state: 9" in ffi.pretty_print(task)


def test_python_special_names_are_still_rejected(ffi):
    task = ffi.new("struct task")
    assert not hasattr(task, "__array_interface__")
    with pytest.raises(AttributeError):
        getattr(task, "__no_such_field")  # noqa: B009
