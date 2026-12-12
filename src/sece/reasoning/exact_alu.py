"""Deterministic rational arithmetic; never evaluates arbitrary source text."""
from __future__ import annotations
from fractions import Fraction
from typing import Union

Number = Union[int, Fraction]

def exact_alu(operation: str, left: Number, right: Number) -> Fraction:
    a,b=Fraction(left),Fraction(right)
    if operation == "add": return a+b
    if operation == "sub": return a-b
    if operation == "mul": return a*b
    if operation == "div":
        if b == 0: raise ZeroDivisionError("exact division by zero")
        return a/b
    if operation == "mod":
        if b == 0: raise ZeroDivisionError("exact modulo by zero")
        if a.denominator != 1 or b.denominator != 1:
            raise ValueError("mod requires integer operands")
        return Fraction(a.numerator % b.numerator,1)
    raise ValueError("operation must be add, sub, mul, div or mod")
