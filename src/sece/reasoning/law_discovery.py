"""Exact finite-difference rule discovery for short integer/rational sequences."""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import comb
from typing import Sequence

@dataclass(frozen=True)
class PolynomialRule:
    degree: int
    newton_coefficients: tuple[Fraction,...]
    observations: int
    def predict(self,index: int)->Fraction:
        if index<0: raise ValueError("index must be non-negative")
        return sum((c*comb(index,k) for k,c in enumerate(self.newton_coefficients)),Fraction(0))

def discover_polynomial_rule(values: Sequence[int|Fraction], *, max_degree: int=4)->PolynomialRule|None:
    if len(values)<2 or max_degree<0: raise ValueError("need at least two observations and non-negative max_degree")
    original=[Fraction(v) for v in values]
    if all(v==original[0] for v in original):
        return PolynomialRule(0,(original[0],),len(values))
    row=original
    coeffs=[]
    for order in range(0,min(max_degree,len(original)-1)+1):
        coeffs.append(row[0])
        if len(row)<=1: break
        row=[row[i+1]-row[i] for i in range(len(row)-1)]
        if row and all(v==row[0] for v in row):
            coeffs.append(row[0])
            degree=len(coeffs)-1
            if degree<=max_degree:
                return PolynomialRule(degree,tuple(coeffs),len(values))
    return None

def verify_rule(rule: PolynomialRule, observations: Sequence[int|Fraction])->bool:
    return all(rule.predict(i)==Fraction(v) for i,v in enumerate(observations))
