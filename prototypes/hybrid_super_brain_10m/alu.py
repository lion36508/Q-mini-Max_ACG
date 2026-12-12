"""Bounded exact arithmetic; no eval, shell, filesystem or arbitrary execution."""
from __future__ import annotations
from fractions import Fraction
from typing import Union

NumberLike = Union[int, str, Fraction]


class ALULimitError(ArithmeticError):
    pass


class ExactALU:
    def __init__(self, max_bits: int = 256) -> None:
        if max_bits < 8:
            raise ValueError("max_bits must be at least 8")
        self.max_bits = max_bits

    @staticmethod
    def _parse(value: NumberLike) -> Fraction:
        if isinstance(value, bool):
            raise TypeError("booleans are not accepted as numeric operands")
        if isinstance(value, Fraction):
            return value
        if isinstance(value, int):
            return Fraction(value, 1)
        if isinstance(value, str):
            text = value.strip()
            if not text or len(text) > 512:
                raise ValueError("numeric string is empty or too long")
            try:
                return Fraction(text)
            except (ValueError, ZeroDivisionError) as exc:
                raise ValueError("operand must be an integer or rational like '3/7'") from exc
        raise TypeError("operand must be int, str, or Fraction")

    def _check(self, value: Fraction) -> Fraction:
        if value.numerator.bit_length() > self.max_bits:
            raise ALULimitError("result numerator exceeds configured bit budget")
        if value.denominator.bit_length() > self.max_bits:
            raise ALULimitError("result denominator exceeds configured bit budget")
        return value

    def calculate(self, operation: str, left: NumberLike, right: NumberLike):
        a, b = self._parse(left), self._parse(right)
        if operation == "add":
            result = a + b
        elif operation == "sub":
            result = a - b
        elif operation == "mul":
            result = a * b
        elif operation == "div":
            if b == 0:
                raise ZeroDivisionError("division by zero")
            result = a / b
        elif operation == "eq":
            return a == b
        elif operation == "lt":
            return a < b
        else:
            raise ValueError("unsupported operation; allowed: add, sub, mul, div, eq, lt")
        return self._check(result)
