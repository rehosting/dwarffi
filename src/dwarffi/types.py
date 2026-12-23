import base64
import struct
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple, Union, cast

import msgspec

if TYPE_CHECKING:
    from .dtyping import FlatFieldsDict, StructLike, TypeAccessor
else:
    # Provide runtime dummies so msgspec's type evaluation doesn't crash
    TypeAccessor = Any
    StructLike = Any
    FlatFieldsDict = Any

Endian = Literal["little", "big"]

class SourceMetadata(msgspec.Struct):
    """Represents source file metadata within the ISF, tracking provenance."""
    kind: Optional[str] = None
    name: Optional[str] = None
    hash_type: Optional[str] = None
    hash_value: Optional[str] = None

    def __repr__(self) -> str:
        return f"<SourceMetadata Name='{self.name}' Kind='{self.kind}'>"


class UnixMetadata(msgspec.Struct):
    """Represents Unix-specific (Linux/Mac) metadata grouping symbols and types."""
    symbols: List[Optional[SourceMetadata]] = msgspec.field(default_factory=list)
    types: List[Optional[SourceMetadata]] = msgspec.field(default_factory=list)

    def __post_init__(self) -> None:
        # Filter out null entries
        self.symbols = [s for s in self.symbols if s is not None]
        self.types = [t for t in self.types if t is not None]

    def __repr__(self) -> str:
        return f"<UnixMetadata Symbols={len(self.symbols)} Types={len(self.types)}>"


class VtypeMetadata(msgspec.Struct):
    """Represents the top-level provenance and format metadata in the ISF."""
    linux: Optional[UnixMetadata] = None
    mac: Optional[UnixMetadata] = None
    producer: Dict[str, str] = msgspec.field(default_factory=dict)
    format_version: Optional[str] = msgspec.field(name="format", default=None)

    def __repr__(self) -> str:
        return (
            f"<VtypeMetadata Format='{self.format_version}' Producer='{self.producer.get('name')}'>"
        )


class _FallbackIntStruct:
    """
    A struct.Struct-like duck type for handling exotic integer sizes 
    (e.g., 128-bit or 24-bit integers) that are unsupported by the C struct module.
    """

    __slots__ = ("size", "signed", "endian", "format")
    size: int
    signed: bool
    endian: Endian
    format: str

    def __init__(self, size: int, signed: bool, endian: Endian):
        self.size = size
        self.signed = signed
        self.endian = endian
        self.format = ""  # Empty format aborts sequential aggregation in VtypeUserType

    def unpack_from(self, buffer: Union[bytes, bytearray, memoryview], offset: int = 0) -> Tuple[int]:
        buf_slice = buffer[offset : offset + self.size]
        if len(buf_slice) < self.size:
            buf_slice = bytes(buf_slice) + b'\x00' * (self.size - len(buf_slice))
        return (int.from_bytes(buf_slice, byteorder=self.endian, signed=self.signed),)

    def pack_into(self, buffer: Union[bytearray, memoryview], offset: int, value: int) -> None:
        # Replicate C-style truncation and sign-extension wrapping
        bits = self.size * 8
        mask = (1 << bits) - 1
        val = value & mask
        if self.signed:
            sign_bit = 1 << (bits - 1)
            if val & sign_bit:
                val -= 1 << bits
        
        raw_bytes = val.to_bytes(self.size, byteorder=self.endian, signed=self.signed)
        valid_len = min(self.size, len(buffer) - offset)
        if valid_len > 0:
            buffer[offset : offset + valid_len] = raw_bytes[:valid_len]


class _FallbackBytesStruct:
    """Duck-type for opaque or un-parseable base types (e.g. 80-bit floats, SIMD vectors)."""
    __slots__ = ("size", "format")
    size: int
    format: str

    def __init__(self, size: int):
        self.size = size
        self.format = ""

    def unpack_from(self, buffer: Union[bytes, bytearray, memoryview], offset: int = 0) -> Tuple[bytes]:
        buf_slice = buffer[offset : offset + self.size]
        if len(buf_slice) < self.size:
            buf_slice = bytes(buf_slice) + b'\x00' * (self.size - len(buf_slice))
        return (bytes(buf_slice),)

    def pack_into(self, buffer: Union[bytearray, memoryview], offset: int, value: Union[bytes, bytearray]) -> None:
        if not isinstance(value, (bytes, bytearray, memoryview)):
            raise TypeError(f"Unsupported primitive type requires raw bytes, got {type(value).__name__}")
        if len(value) != self.size:
            raise ValueError(f"Expected exactly {self.size} bytes, got {len(value)}")
        valid_len = min(self.size, len(buffer) - offset)
        if valid_len > 0:
            buffer[offset : offset + valid_len] = value[:valid_len]


class VtypeBaseType(msgspec.Struct):
    """
    Represents a primitive base type definition (e.g., int, char, float).
    """
    size: int = 0
    signed: bool = False
    kind: str = "int"
    endian: str = "little"
    name: str = "" 
    _compiled_struct: Optional[StructLike] = msgspec.field(default=None)
    _dffi: Any = msgspec.field(default=None)

    def bind(self, dffi: Any) -> "VtypeBaseType": # Use the class name if Self isn't imported
        """Binds the DFFI engine to the type for instantiation."""
        self._dffi = dffi
        return self

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """
        Syntactic sugar: Allows instantiating the type directly via `my_type(...)`.
        Delegates to `dffi.new()`.
        """
        if not self._dffi:
            raise RuntimeError(f"Type '{self.name}' is not bound to a DFFI engine.")
        
        init = None
        if args:
            # Pass single argument directly (like a dict, bytes, or base value)
            if len(args) == 1 and not kwargs:
                init = args[0]
            else:
                # Pass multiple positional arguments as a list (useful for arrays)
                init = list(args)
        
        if kwargs:
            if init is not None:
                if isinstance(init, dict):
                    # Merge positional dict with kwargs
                    init = {**init, **kwargs}
                else:
                    raise ValueError("Cannot mix positional arguments and keyword arguments for initialization.")
            else:
                # Use kwargs directly as the initialization dict for structs
                init = kwargs

        instance = self._dffi.new(self, init)
        
        # Unbox Base Types and Enums
        # Use getattr(self, 'kind', None) because msgspec objects don't have .get()
        kind = getattr(self, "kind", None)
        if isinstance(self, (VtypeBaseType, VtypeEnum)) or kind in ("base", "enum"):
            return instance[0] 
            
        return instance

    def get_compiled_struct(self) -> Optional[StructLike]:
        """
        Lazily compiles and returns the `struct.Struct` object for this type.
        Returns a fallback wrapper for arbitrary integer sizes.
        Returns None for types that cannot be packed (like 'void').
        """
        if self._compiled_struct is not None:
            return self._compiled_struct

        if self.size == 0:
            return None

        endian_char = "<" if self.endian == "little" else ">"
        fmt_char: Optional[str] = None

        if self.kind in ("int", "pointer"):
            mapping = {1: "b", 2: "h", 4: "i", 8: "q"}
            fmt_char = mapping.get(self.size)
            if fmt_char and not self.signed:
                fmt_char = fmt_char.upper()
        elif self.kind == "char":
            fmt_char = "b" if self.signed else "B"
        elif self.kind == "bool":
            fmt_char = "?"
        elif self.kind == "float":
            if self.size == 2:
                fmt_char = "e"  # IEEE 754 binary16 (half-precision)
            elif self.size == 4:
                fmt_char = "f"  # binary32 (single-precision)
            elif self.size == 8:
                fmt_char = "d"  # binary64 (double-precision)
        elif self.kind == "complex":
            # Natively supported in Python 3.14+, we'll attempt to compile it if present
            if self.size == 8:
                fmt_char = "F"  # float complex
            elif self.size == 16:
                fmt_char = "D"  # double complex

        if fmt_char:
            try:
                self._compiled_struct = cast(StructLike, struct.Struct(endian_char + fmt_char))
                return self._compiled_struct
            except struct.error:
                # Catch formats unsupported by the running Python version (e.g., F/D in < 3.14)
                pass
 
        # Fallback to pure Python byte manipulation for odd sizes like __int128_t (16 bytes)
        if self.kind in ("int", "pointer"):
            self._compiled_struct = cast(StructLike, _FallbackIntStruct(self.size, self.signed, cast(Endian, self.endian)))
            return self._compiled_struct

        # For unhandled floats (80-bit, 128-bit) or SIMD vectors, fall back to raw bytes.
        self._compiled_struct = cast(StructLike, _FallbackBytesStruct(self.size))
        return self._compiled_struct

    def __repr__(self) -> str:
        return f"<VtypeBaseType Name='{self.name}' Kind='{self.kind}' Size={self.size} Signed={self.signed}>"
    
    @property
    def ptr(self) -> "VtypeDerived":
        """Syntactic sugar to get a pointer to this type."""
        return VtypeDerived({"kind": "pointer", "subtype": {"kind": "base", "name": self.name}}, getattr(self, "_dffi", None))

    def array(self, count: int = 0) -> "VtypeDerived":
        """Syntactic sugar to get an array of this type."""
        return VtypeDerived({"kind": "array", "count": count, "subtype": {"kind": "base", "name": self.name}}, getattr(self, "_dffi", None))


class BitfieldLayout:
    """
    Where the bits of a bitfield are, worked out once per field.

    The field is loaded as an unsigned integer from only the bytes that hold its bits, so
    it does not matter how it lies relative to the storage units of its declared type.

    ``bit_position`` counts from the byte at the field's offset. On a little-endian target
    it counts from the least significant bit of that byte. On a big-endian target it counts
    from the most significant bit, which is how DWARF numbers bits there (both
    DW_AT_bit_offset and DW_AT_data_bit_offset) and what dwarf2json writes.
    """
    __slots__ = ("first_byte", "num_bytes", "shift", "mask", "sign_bit", "byteorder", "is_bool", "enum")

    def __init__(self, bit_position: int, bit_length: int, signed: bool, byteorder: Endian, is_bool: bool = False,
                 enum: Optional["VtypeEnum"] = None):
        self.first_byte, bit = divmod(bit_position, 8)
        self.num_bytes = max(1, (bit + bit_length + 7) // 8)
        self.shift = bit if byteorder == "little" else 8 * self.num_bytes - bit - bit_length
        self.mask = (1 << bit_length) - 1
        self.sign_bit = (self.mask + 1) >> 1 if signed else 0
        self.byteorder = byteorder
        self.is_bool = is_bool
        self.enum = enum

    @classmethod
    def from_type_info(cls, info: Dict[str, Any], accessor: TypeAccessor) -> Optional["BitfieldLayout"]:
        """Returns the layout, or None if the declared type is not known."""
        declared = accessor._resolve_type_info(info["type"])
        name = declared.get("name", "")
        if declared.get("kind") == "enum":
            enum = accessor.get_enum(name)
            if enum is None:
                return None
            # The base may be "void" if dwarf2json found no match; its byte order still counts.
            base = accessor.get_base_type(enum.base or "") or accessor.get_base_type("pointer")
            signed = any(value < 0 for value in enum.constants.values())
            byteorder = cast(Endian, base.endian if base else "little")
            return cls(info["bit_position"], info["bit_length"], signed, byteorder, enum=enum)

        base = accessor.get_base_type(name)
        if base is None:
            return None
        # dwarf2json marks _Bool as signed, but a one-bit bool holds 0 or 1, not 0 or -1.
        is_bool = base.kind == "bool"
        signed = base.signed and not is_bool
        return cls(info["bit_position"], info["bit_length"], signed, cast(Endian, base.endian), is_bool)


class VtypeStructField(msgspec.Struct):
    """Represents a single field within a user-defined struct or union."""
    type_info: Dict[str, Any] = msgspec.field(name="type", default_factory=dict)
    offset: int = 0
    anonymous: bool = False
    name: str = ""

    def __repr__(self) -> str:
        type_kind = self.type_info.get("kind", "unknown")
        type_name_val = self.type_info.get("name", "")
        name_part = f" TypeName='{type_name_val}'" if type_name_val else ""
        return f"<VtypeStructField Name='{self.name}' Offset={self.offset} TypeKind='{type_kind}'{name_part}>"


class VtypeUserType(msgspec.Struct):
    """
    Represents a complex user-defined type (struct or union).
    
    Supports O(1) flattened field lookups and optimized block-unpacking 
    for primitive-only structures.
    """
    kind: str
    size: int = 0
    fields: Dict[str, VtypeStructField] = msgspec.field(default_factory=dict)
    name: str = ""
    _flattened_fields: Optional[FlatFieldsDict] = msgspec.field(default=None)
    _aggregated_struct: Optional[StructLike] = msgspec.field(default=None)
    _dffi: Any = msgspec.field(default=None)

    def bind(self, dffi: Any) -> "VtypeUserType": # Use the class name if Self isn't imported
        """Binds the DFFI engine to the type for instantiation."""
        self._dffi = dffi
        return self

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """
        Syntactic sugar: Allows instantiating the type directly via `my_type(...)`.
        Delegates to `dffi.new()`.
        """
        if not self._dffi:
            raise RuntimeError(f"Type '{self.name}' is not bound to a DFFI engine.")
        
        init = None
        if args:
            # Pass single argument directly (like a dict, bytes, or base value)
            if len(args) == 1 and not kwargs:
                init = args[0]
            else:
                # Pass multiple positional arguments as a list (useful for arrays)
                init = list(args)
        
        if kwargs:
            if init is not None:
                if isinstance(init, dict):
                    # Merge positional dict with kwargs
                    init = {**init, **kwargs}
                else:
                    raise ValueError("Cannot mix positional arguments and keyword arguments for initialization.")
            else:
                # Use kwargs directly as the initialization dict for structs
                init = kwargs

        instance = self._dffi.new(self, init)
        
        # Unbox Base Types and Enums
        # Use getattr(self, 'kind', None) because msgspec objects don't have .get()
        kind = getattr(self, "kind", None)
        if isinstance(self, (VtypeBaseType, VtypeEnum)) or kind in ("base", "enum"):
            return instance[0] 
            
        return instance

    def __post_init__(self) -> None:
        if self.fields:
            clean_fields: Dict[str, VtypeStructField] = {}
            for k, v in self.fields.items():
                if v is not None:
                    v.name = k
                    clean_fields[k] = v
            self.fields = clean_fields

    def get_flattened_fields(self, vtype_accessor: TypeAccessor) -> FlatFieldsDict:
        """
        Builds and caches an O(1) lookup table for all fields.
        Returns a mapping of: field_name -> (field_def, absolute_offset, resolved_type_info, resolved_type_obj)
        This recursively flattens anonymous unions and structs so their fields
        can be accessed as if they were members of the parent.
        """
        if self._flattened_fields is None:
            self._flattened_fields = self._flatten_fields(vtype_accessor)
        return self._flattened_fields

    def refresh_flattened_fields(self, vtype_accessor: TypeAccessor) -> None:
        """
        Resolves the fields again if they were cached, after more types were loaded.
        The table is changed in place, because existing instances hold a reference to it.
        """
        if self._flattened_fields is not None:
            fields = self._flatten_fields(vtype_accessor)
            self._flattened_fields.clear()
            self._flattened_fields.update(fields)
            self._aggregated_struct = None

    def _flatten_fields(self, vtype_accessor: TypeAccessor) -> FlatFieldsDict:
        flattened: FlatFieldsDict = {}

        def _flatten(t_def: VtypeUserType, current_offset: int) -> None:
            for name, field in t_def.fields.items():
                # Pre-resolve typedefs and target type info
                resolved_info = vtype_accessor._resolve_type_info(field.type_info)
                kind = resolved_info.get("kind")
                t_name = resolved_info.get("name")
                
                # Explicity type this to prevent None union drift
                resolved_obj: Optional[Union[VtypeBaseType, VtypeEnum, VtypeUserType, BitfieldLayout]] = None
                if kind == "base" and t_name:
                    resolved_obj = vtype_accessor.get_base_type(t_name)
                elif kind == "enum" and t_name:
                    resolved_obj = vtype_accessor.get_enum(t_name)
                elif kind in ("struct", "union") and t_name:
                    resolved_obj = vtype_accessor.get_user_type(t_name)
                elif kind == "bitfield":
                    resolved_obj = BitfieldLayout.from_type_info(resolved_info, vtype_accessor)

                if not field.anonymous:
                    flattened[name] = (field, current_offset + field.offset, resolved_info, resolved_obj)
                else:
                    # Resolve anonymous type and recurse
                    if isinstance(resolved_obj, VtypeUserType):
                        _flatten(resolved_obj, current_offset + field.offset)

        _flatten(self, 0)
        return flattened

    def get_aggregated_struct(self, vtype_accessor: Any) -> Optional[StructLike]:
        """
        Attempts to compile a single `struct.Struct` for the entire object.
        
        This succeeds only if the struct is composed entirely of primitive base types 
        with no overlapping fields (unions) or complex subtypes (arrays/pointers).
        
        Returns a `struct.Struct` for bulk memory unpacking, or None if aggregation is impossible.
        """
        if self._aggregated_struct is not None:
            return self._aggregated_struct
            
        fields_flat = self.get_flattened_fields(vtype_accessor)
        
        # Sort fields by absolute offset to read sequentially
        sorted_fields = sorted(fields_flat.values(), key=lambda x: x[1])
        
        fmt_string = ""
        byteorder = ""
        current_offset = 0
        
        # Unpack all 4 elements from the new cache tuple
        for _, abs_offset, resolved_info, resolved_obj in sorted_fields:
            # Overlapping memory (unions) cannot be aggregated into a sequential Struct
            if abs_offset < current_offset:
                return None

            # Use the pre-resolved info
            if resolved_info.get("kind") != "base":
                return None 
            # Use the pre-resolved object
            if not isinstance(resolved_obj, VtypeBaseType):
                return None

            # Handle compiler padding gaps with 'x'
            if abs_offset > current_offset:
                fmt_string += f"{abs_offset - current_offset}x"
                current_offset = abs_offset
                
            base_struct = resolved_obj.get_compiled_struct()
            # If base_struct is None, or it's a _FallbackIntStruct lacking a formatting char
            if not base_struct or not getattr(base_struct, "format", ""):
                return None

            # One struct.Struct has one byte order
            if byteorder and base_struct.format[0] != byteorder:
                return None
            byteorder = base_struct.format[0]
                
            fmt_string += base_struct.format[-1]
            current_offset += resolved_obj.size

        try:
            self._aggregated_struct = cast(StructLike, struct.Struct((byteorder or "<") + fmt_string))
        except struct.error:
            self._aggregated_struct = None
            
        return self._aggregated_struct

    def __repr__(self) -> str:
        return f"<VtypeUserType Name='{self.name}' Kind='{self.kind}' Size={self.size} Fields={len(self.fields)}>"

    @property
    def members(self) -> Dict[str, VtypeStructField]:
        """Alias for fields, providing a semantic dictionary of struct/union members."""
        return self.fields

    def to_dict(self) -> Dict[str, Any]:
        """Returns a raw dictionary representation of the type's structure."""
        return {
            "name": self.name,
            "kind": self.kind,
            "size": self.size,
            "fields": {k: {"offset": v.offset, "type": v.type_info, "anonymous": v.anonymous} 
                       for k, v in self.fields.items()}
        }

    def pretty_print(self) -> str:
        """Returns a C-like formatted string of the struct/union layout."""
        lines = [f"{self.kind} {self.name} (size: {self.size} bytes) {{"]
        # Sort fields by offset for a true layout view
        for f_name, f_def in sorted(self.fields.items(), key=lambda x: x[1].offset):
            t_kind = f_def.type_info.get("kind", "unknown")
            t_name = f_def.type_info.get("name", "")
            type_desc = f"{t_kind} {t_name}".strip()
            
            if f_def.anonymous:
                lines.append(f"  [+{f_def.offset:<3}] <anonymous> {type_desc};")
            else:
                lines.append(f"  [+{f_def.offset:<3}] {type_desc} {f_name};")
        lines.append("}")
        return "\n".join(lines)
    
    def __str__(self) -> str:
        return self.pretty_print()

    @property
    def ptr(self) -> "VtypeDerived":
        """Syntactic sugar to get a pointer to this type."""
        return VtypeDerived({"kind": "pointer", "subtype": {"kind": self.kind, "name": self.name}}, getattr(self, "_dffi", None))

    def array(self, count: int = 0) -> "VtypeDerived":
        """Syntactic sugar to get an array of this type."""
        return VtypeDerived({"kind": "array", "count": count, "subtype": {"kind": self.kind, "name": self.name}}, getattr(self, "_dffi", None))


class VtypeEnum(msgspec.Struct):
    """Represents a C enumeration and its constant mappings."""
    size: int = 0
    base: Optional[str] = None
    constants: Dict[str, int] = msgspec.field(default_factory=dict)
    name: str = ""
    _val_to_name: Optional[Dict[int, str]] = msgspec.field(default=None)
    _dffi: Any = msgspec.field(default=None)

    def bind(self, dffi: Any) -> "VtypeEnum": # Use the class name if Self isn't imported
        """Binds the DFFI engine to the type for instantiation."""
        self._dffi = dffi
        return self

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """
        Syntactic sugar: Allows instantiating the type directly via `my_type(...)`.
        Delegates to `dffi.new()`.
        """
        if not self._dffi:
            raise RuntimeError(f"Type '{self.name}' is not bound to a DFFI engine.")
        
        init = None
        if args:
            # Pass single argument directly (like a dict, bytes, or base value)
            if len(args) == 1 and not kwargs:
                init = args[0]
            else:
                # Pass multiple positional arguments as a list (useful for arrays)
                init = list(args)
        
        if kwargs:
            if init is not None:
                if isinstance(init, dict):
                    # Merge positional dict with kwargs
                    init = {**init, **kwargs}
                else:
                    raise ValueError("Cannot mix positional arguments and keyword arguments for initialization.")
            else:
                # Use kwargs directly as the initialization dict for structs
                init = kwargs

        instance = self._dffi.new(self, init)
        
        # Unbox Base Types and Enums
        # Use getattr(self, 'kind', None) because msgspec objects don't have .get()
        kind = getattr(self, "kind", None)
        if isinstance(self, (VtypeBaseType, VtypeEnum)) or kind in ("base", "enum"):
            return instance[0] 
            
        return instance

    def get_name_for_value(self, value: int) -> Optional[str]:
        """Performs a reverse lookup to find a constant name for an integer value."""
        if self._val_to_name is None:
            self._val_to_name = {v: k for k, v in self.constants.items()}
        return self._val_to_name.get(value)

    def __repr__(self) -> str:
        return f"<VtypeEnum Name='{self.name}' Size={self.size} Base='{self.base}' Constants={len(self.constants)}>"
    
    @property
    def members(self) -> Dict[str, int]:
        """Alias for constants, providing a semantic dictionary of enum members."""
        return self.constants

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "size": self.size,
            "base": self.base,
            "constants": self.constants
        }

    def pretty_print(self) -> str:
        """Returns a C-like formatted string of the enum layout."""
        lines = [f"enum {self.name} (size: {self.size}, base: {self.base}) {{"]
        for name, val in sorted(self.constants.items(), key=lambda x: x[1]):
            lines.append(f"  {name} = {val},")
        lines.append("}")
        return "\n".join(lines)
        
    def __str__(self) -> str:
        return self.pretty_print()

    @property
    def ptr(self) -> "VtypeDerived":
        """Syntactic sugar to get a pointer to this type."""
        return VtypeDerived({"kind": "pointer", "subtype": {"kind": "enum", "name": self.name}}, getattr(self, "_dffi", None))

    def array(self, count: int = 0) -> "VtypeDerived":
        """Syntactic sugar to get an array of this type."""
        return VtypeDerived({"kind": "array", "count": count, "subtype": {"kind": "enum", "name": self.name}}, getattr(self, "_dffi", None))

class VtypeTypeRef:
    """A friendly wrapper around ISF type reference dictionaries."""
    def __init__(self, ref: Dict[str, Any]):
        self._ref = ref

    @property
    def name(self) -> Optional[str]:
        return self._ref.get("name")

    @property
    def kind(self) -> Optional[str]:
        return self._ref.get("kind")

    @property
    def subtype(self) -> Optional["VtypeTypeRef"]:
        if "subtype" in self._ref:
            return VtypeTypeRef(self._ref["subtype"])
        return None

    @property
    def raw(self) -> Dict[str, Any]:
        """Returns the raw ISF dictionary reference."""
        return self._ref

    def __getitem__(self, key: str) -> Any:
        """Fallback to allow dictionary-style access like ref['name']."""
        return self._ref[key]

    def __repr__(self) -> str:
        if self.name:
            return f"<VtypeTypeRef kind='{self.kind}' name='{self.name}'>"
        elif self.subtype:
            return f"<VtypeTypeRef kind='{self.kind}' subtype={self.subtype}>"
        return f"<VtypeTypeRef kind='{self.kind}'>"


class VtypeParameter(msgspec.Struct):
    """Represents a formal parameter in a function signature."""
    name: str = ""
    type_info: Dict[str, Any] = msgspec.field(name="type", default_factory=dict)
    
    # Internal hook to the DFFI engine
    _dffi: Any = msgspec.field(default=None)

    @property
    def type(self) -> Any:
        """Returns the fully resolved DFFI type (VtypeBaseType, VtypeUserType, etc)."""
        if self._dffi:
            return self._dffi.typeof(self.type_info)
        return self.type_info

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "type": self.type_info}

    def pretty_print(self) -> str:
        """Safely formats the parameter for C-like printing using the raw dictionary."""
        t = self.type_info
        kind = t.get("kind", "unknown")
        name_str = t.get("name") or kind
        
        if kind == "pointer":
            sub = t.get("subtype", {})
            name_str = f"{(sub.get('name') if sub.get('name') else 'void')}*"
        elif kind == "array":
            sub = t.get("subtype", {})
            sub_name = sub.get("name") if sub.get("name") else "void"
            count = t.get("count", "")
            return f"{sub_name} {self.name}[{count}]"
            
        return f"{name_str} {self.name}".strip()

    def __str__(self) -> str:
        return self.pretty_print()


class VtypeFunction(msgspec.Struct):
    """Represents a C function signature."""
    address: Optional[int] = None
    return_type_info: Dict[str, Any] = msgspec.field(name="return_type", default_factory=dict)
    parameters: List[VtypeParameter] = msgspec.field(default_factory=list)
    name: str = ""
    
    # Internal hook to the DFFI engine
    _dffi: Any = msgspec.field(default=None)

    @property
    def return_type(self) -> Any:
        """Returns the fully resolved DFFI return type."""
        if self._dffi:
            return self._dffi.typeof(self.return_type_info)
        return self.return_type_info

    @property
    def args(self) -> List[VtypeParameter]:
        """Alias for parameters."""
        return self.parameters

    def bind(self, dffi: Any) -> "VtypeFunction":
        """Binds the DFFI engine to the function and its parameters for type resolution."""
        self._dffi = dffi
        for p in self.parameters:
            p._dffi = dffi
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "address": self.address,
            "return_type": self.return_type_info,
            "parameters": [p.to_dict() for p in self.parameters]
        }

    def pretty_print(self) -> str:
        """Returns a C-like formatted string of the function signature."""
        ret = self.return_type_info
        kind = ret.get("kind", "void")
        ret_str = ret.get("name") or kind
        
        if kind == "pointer":
            sub = ret.get("subtype", {})
            ret_str = f"{(sub.get('name') if sub.get('name') else 'void')}*"
            
        params_str = ", ".join(p.pretty_print() for p in self.parameters)
        if not params_str:
            params_str = "void"
            
        addr_str = f" // @ {self.address:#x}" if self.address is not None else ""
        return f"{ret_str} {self.name}({params_str});{addr_str}"

    def __str__(self) -> str:
        return self.pretty_print()

    def __repr__(self) -> str:
        addr = f"{self.address:#x}" if self.address is not None else "N/A"
        return f"<VtypeFunction Name='{self.name}' Address={addr} Args={len(self.parameters)}>"

class VtypeSymbol(msgspec.Struct):
    """Represents a global symbol (function or variable) and its memory location."""
    type_info: Optional[Dict[str, Any]] = msgspec.field(name="type", default=None)
    address: Optional[int] = None
    constant_data: Optional[str] = None
    name: str = ""

    def get_decoded_constant_data(self) -> Optional[bytes]:
        """Decodes base64-encoded constant data associated with the symbol."""
        if self.constant_data is not None:
            try:
                return base64.b64decode(self.constant_data, validate=True)
            except Exception:
                return None
        return None

    def __repr__(self) -> str:
        type_kind = self.type_info.get("kind", "N/A") if self.type_info else "N/A"
        addr = f"{self.address:#x}" if self.address is not None else "N/A"
        return f"<VtypeSymbol Name='{self.name}' Address={addr} TypeKind='{type_kind}'>"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "address": self.address,
            "type_info": self.type_info
        }

    def pretty_print(self) -> str:
        addr_str = f"{self.address:#x}" if self.address is not None else "N/A"
        
        if self.type_info:
            kind = self.type_info.get('kind', '')
            name = self.type_info.get('name', '')
            
            # Arrays and pointers nest their target type name under 'subtype'
            if not name and 'subtype' in self.type_info:
                name = self.type_info['subtype'].get('name', '')
                
            type_str = f"{kind} {name}".strip()
        else:
            type_str = "unknown"
            
        return f"Symbol {self.name} @ {addr_str} (Type: {type_str})"

    def __str__(self) -> str:
        return self.pretty_print()


class VtypeDerived(Dict[str, Any]):
    """
    A dictionary subclass representing dynamically derived types (arrays, pointers).
    Inherits from dict to maintain compatibility with raw ISF dictionaries, while
    adding syntactic sugar for direct instantiation and further chaining.
    """
    def __init__(self, type_dict: Dict[str, Any], dffi: Any = None):
        super().__init__(type_dict)
        self._dffi = dffi

    def bind(self, dffi: Any) -> "VtypeDerived":
        self._dffi = dffi
        return self

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not getattr(self, "_dffi", None):
            raise RuntimeError("Derived type is not bound to a DFFI engine.")
        
        init = None
        if args:
            if len(args) == 1 and not kwargs:
                init = args[0]
            else:
                init = list(args)
        
        if kwargs:
            if init is not None:
                if isinstance(init, dict):
                    init = {**init, **kwargs}
                else:
                    raise ValueError("Cannot mix positional arguments and keyword arguments for initialization.")
            else:
                init = kwargs

        # Dynamic routing based on the kind of derived type
        if self.get("kind") == "pointer":
            if init is None:
                init = 0 # Default to NULL pointer
            return self._dffi.cast(self, init)
        
        instance = self._dffi.new(self, init)
        
        # Derived types (like arrays/pointers) should only unbox if 
        # they resolved to a base or enum kind.
        if self.get("kind") in ("base", "enum"):
            return instance[0]
            
        return instance

    @property
    def ptr(self) -> "VtypeDerived":
        """Chainable pointer generator (e.g., int.array(5).ptr)."""
        return VtypeDerived({"kind": "pointer", "subtype": dict(self)}, getattr(self, "_dffi", None))

    def array(self, count: int = 0) -> "VtypeDerived":
        """Chainable array generator (e.g., int.ptr.array(10))."""
        return VtypeDerived({"kind": "array", "count": count, "subtype": dict(self)}, getattr(self, "_dffi", None))


class ISFData(msgspec.Struct):
    """Top-Level ISF Parsing Structure"""
    base_types: Dict[str, Optional[VtypeBaseType]]
    user_types: Dict[str, Optional[VtypeUserType]]
    metadata: VtypeMetadata = msgspec.field(default_factory=VtypeMetadata)
    enums: Dict[str, Optional[VtypeEnum]] = msgspec.field(default_factory=dict)
    symbols: Dict[str, Optional[VtypeSymbol]] = msgspec.field(default_factory=dict)
    typedefs: Dict[str, Any] = msgspec.field(default_factory=dict)
    functions: Optional[Dict[str, Optional[VtypeFunction]]] = None

    def __post_init__(self) -> None:
        if self.base_types:
            clean_base: Dict[str, Optional[VtypeBaseType]] = {}
            for k, v_base in self.base_types.items():
                if v_base is not None:
                    v_base.name = k
                    clean_base[k] = v_base
            self.base_types = clean_base
        else:
            self.base_types = {}

        if self.user_types:
            clean_user: Dict[str, Optional[VtypeUserType]] = {}
            for k, v_user in self.user_types.items():
                if v_user is not None:
                    v_user.name = k
                    clean_user[k] = v_user
            self.user_types = clean_user
        else:
            self.user_types = {}

        if self.enums:
            clean_enums: Dict[str, Optional[VtypeEnum]] = {}
            for k, v_enum in self.enums.items():
                if v_enum is not None:
                    v_enum.name = k
                    clean_enums[k] = v_enum
            self.enums = clean_enums
        else:
            self.enums = {}

        if self.symbols:
            clean_symbols: Dict[str, Optional[VtypeSymbol]] = {}
            for k, v_sym in self.symbols.items():
                if v_sym is not None:
                    v_sym.name = k
                    clean_symbols[k] = v_sym
            self.symbols = clean_symbols
        else:
            self.symbols = {}
        
        if self.functions is not None:
            clean_funcs: Dict[str, Optional[VtypeFunction]] = {}
            for k, v_func in self.functions.items():
                if v_func is not None:
                    v_func.name = k
                    clean_funcs[k] = v_func
            self.functions = clean_funcs
