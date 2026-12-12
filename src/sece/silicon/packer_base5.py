"""Versioned bit-packed base-5 archive for symbols; scales are stored separately."""
from __future__ import annotations
import struct
from typing import Iterable, Tuple

_MAGIC=b"SE5B"
_VERSION=1
_HEADER=struct.Struct("<4sBQ")
_SYMBOLS=11
_BITS=26
_BASE=5

def pack_codes(codes: Iterable[int]) -> bytes:
    values=list(codes)
    if any(isinstance(v,bool) or not isinstance(v,int) or not 0<=v<5 for v in values):
        raise ValueError("each symbol must be an integer in [0,4]")
    output=bytearray(_HEADER.pack(_MAGIC,_VERSION,len(values)))
    buffer=0
    available=0
    for start in range(0,len(values),_SYMBOLS):
        block=values[start:start+_SYMBOLS]
        block += [0]*(_SYMBOLS-len(block))
        value=sum(s*(_BASE**i) for i,s in enumerate(block))
        if value >= 1<<_BITS:
            raise AssertionError("11 base-5 symbols exceed 26 bits")
        buffer |= value << available
        available += _BITS
        while available>=8:
            output.append(buffer&255)
            buffer >>= 8
            available -= 8
    if available:
        output.append(buffer&255)
    return bytes(output)

def unpack_codes(payload: bytes) -> Tuple[int,...]:
    if len(payload)<_HEADER.size:
        raise ValueError("archive is shorter than its header")
    magic,version,count=_HEADER.unpack(payload[:_HEADER.size])
    if magic!=_MAGIC or version!=_VERSION:
        raise ValueError("unknown archive magic or version")
    blocks=(count+_SYMBOLS-1)//_SYMBOLS
    expected=(_BITS*blocks+7)//8
    data=payload[_HEADER.size:]
    if len(data)!=expected:
        raise ValueError(f"payload length mismatch: expected {expected}, got {len(data)}")
    bitstream=int.from_bytes(data,"little")
    result=[]
    for block_index in range(blocks):
        value=(bitstream>>(block_index*_BITS))&((1<<_BITS)-1)
        if value>=_BASE**_SYMBOLS:
            raise ValueError("invalid base-5 block value")
        for _ in range(_SYMBOLS):
            result.append(value%_BASE)
            value//= _BASE
    return tuple(result[:count])
