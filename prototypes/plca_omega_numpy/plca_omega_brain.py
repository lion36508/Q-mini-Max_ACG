"""PLCA-Omega: bounded, NumPy-only synthetic-cognition reference sandbox.

This is an experimental vector-state reference, not a trained language model,
a biological brain simulation, a consciousness claim, or an energy benchmark.
The seven added subsystems are deliberately explicit and bounded. External
feedback, actor observations, rest/scheduler grants and safety evidence must be
provided by the caller; this module does not run background tasks or tools.

Runtime dependency: NumPy only. Python's standard library is used otherwise.
"""
from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterable

import numpy as np

CODEBOOK = (-1.5, -0.5, 0.0, 0.5, 1.5)


def _finite_vector(name: str, value: np.ndarray, size: int | None = None) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 1 or (size is not None and arr.shape != (size,)):
        expected = "a vector" if size is None else f"shape ({size},)"
        raise ValueError(f"{name} must have {expected}; received {arr.shape}")
    if not np.issubdtype(arr.dtype, np.number) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain finite numeric values")
    result = arr.astype(np.float32, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} exceeds the supported float32 range")
    return result


def _unit_interval(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return value


def sigmoid(value: float) -> float:
    value = float(np.clip(value, -30.0, 30.0))
    return 1.0 / (1.0 + math.exp(-value))


def softmax(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("softmax expects a non-empty finite vector")
    shifted = arr - np.max(arr)
    exp = np.exp(shifted)
    return (exp / np.sum(exp)).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("cosine_similarity inputs must have equal shapes")
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 1e-12:
        return 1.0 if np.linalg.norm(a - b) <= 1e-12 else 0.0
    return float(np.dot(a, b) / denom)


# Five-symbol weights: a true integer shift/add reference for this one operator.
def quantize_5_symbol_power2(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize each output row to {-1.5,-.5,0,.5,1.5} with power-of-two scale.

    Returns integer codes {-3,-1,0,1,3} and one base-2 scale exponent per row.
    Quantization is a setup operation; it uses floating-point arithmetic.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2 or not np.isfinite(w).all():
        raise ValueError("weights must be a finite rank-2 matrix")
    out_dim, in_dim = w.shape
    codes = np.zeros((out_dim, in_dim), dtype=np.int8)
    exponents = np.zeros(out_dim, dtype=np.int16)
    for row in range(out_dim):
        peak = float(np.max(np.abs(w[row]))) if in_dim else 0.0
        if peak == 0.0:
            continue
        exponent = int(math.ceil(math.log2(peak / 1.5)))
        if not -30 <= exponent <= 30:
            raise ValueError("row scale exponent is outside the supported [-30, 30] range")
        scale = math.ldexp(1.0, exponent)
        normalized = w[row] / scale
        magnitude = np.abs(normalized)
        levels = np.where(magnitude >= 1.0, 3, np.where(magnitude >= 0.25, 1, 0))
        codes[row] = (np.sign(normalized) * levels).astype(np.int8)
        exponents[row] = exponent
    return codes, exponents


def shift_add_matvec_int(x: np.ndarray, codes: np.ndarray, scale_exponents: np.ndarray) -> np.ndarray:
    """Integer matvec using only additions, subtractions and shifts per weight.

    A code c represents (c / 2) * 2**scale_exponents[row]. The result is
    returned as int64 in the correspondingly scaled integer domain. Right
    shifts use Python/two's-complement arithmetic-shift (floor) semantics.
    This clear reference uses Python loops and is not a fast vectorized kernel.
    """
    xv = np.asarray(x)
    q = np.asarray(codes)
    exponents = np.asarray(scale_exponents)
    if xv.ndim != 1 or not np.issubdtype(xv.dtype, np.integer):
        raise ValueError("x must be a one-dimensional integer vector")
    if q.ndim != 2 or not np.issubdtype(q.dtype, np.integer):
        raise ValueError("codes must be a rank-2 integer matrix")
    if q.shape[1] != xv.size or exponents.shape != (q.shape[0],):
        raise ValueError("input, code matrix and scale-exponent shapes do not agree")
    if not np.isin(q, (-3, -1, 0, 1, 3)).all():
        raise ValueError("codes must belong to {-3,-1,0,1,3}")
    if not np.isfinite(exponents).all() or not np.equal(exponents, exponents.astype(np.int64)).all():
        raise ValueError("scale exponents must be finite integers")
    if np.any(np.abs(exponents.astype(np.int64)) > 30):
        raise ValueError("scale exponents must be in [-30, 30]")
    result = np.zeros(q.shape[0], dtype=np.int64)
    limit = np.iinfo(np.int64).max
    for i in range(q.shape[0]):
        shift = int(exponents[i]) - 1
        acc = 0
        for j in range(q.shape[1]):
            code = int(q[i, j])
            if code == 0:
                continue
            value = int(xv[j])
            term = value if abs(code) == 1 else value + (value << 1)
            acc += term if code > 0 else -term
        scaled = acc << shift if shift >= 0 else acc >> (-shift)
        if scaled < np.iinfo(np.int64).min or scaled > limit:
            raise OverflowError("shift/add result exceeds int64")
        result[i] = scaled
    return result


@dataclass
class NeuromodulatorState:
    dopamine: float = 0.5
    noradrenaline: float = 0.2
    acetylcholine: float = 0.5
    serotonin: float = 0.5


class Neuromodulators:
    """Four bounded control signals; these are not literal brain chemistry."""
    def __init__(self) -> None:
        self.state = NeuromodulatorState()

    def update(
        self,
        reward_prediction_error: float,
        surprise: float,
        novelty: float,
        conflict: float,
        available_budget: float,
    ) -> NeuromodulatorState:
        signals = [reward_prediction_error, surprise, novelty, conflict, available_budget]
        if not all(math.isfinite(float(x)) for x in signals):
            raise ValueError("neuromodulator inputs must be finite")
        s = self.state
        targets = NeuromodulatorState(
            dopamine=sigmoid(2.0 * float(reward_prediction_error)),
            noradrenaline=sigmoid(3.0 * (float(surprise) - 0.25)),
            acetylcholine=sigmoid(2.0 * (float(novelty) - float(conflict))),
            serotonin=sigmoid(1.5 * (float(available_budget) - 0.5) - float(conflict)),
        )
        s.dopamine = 0.7 * s.dopamine + 0.3 * targets.dopamine
        s.noradrenaline = 0.65 * s.noradrenaline + 0.35 * targets.noradrenaline
        s.acetylcholine = 0.75 * s.acetylcholine + 0.25 * targets.acetylcholine
        s.serotonin = 0.85 * s.serotonin + 0.15 * targets.serotonin
        for name in vars(s):
            setattr(s, name, float(np.clip(getattr(s, name), 0.0, 1.0)))
        return NeuromodulatorState(**vars(s))


class Homeostasis:
    """Internal control state; all compute/rest credits are caller supplied."""
    def __init__(self, energy: float = 1.0) -> None:
        self.energy = _unit_interval("energy", energy)
        self.surprise = 0.0
        self.conflict = 0.0
        self.boredom = 0.0
        self.steps = 0

    def charge_compute_cost(self, measured_compute_cost: float) -> None:
        """Apply an externally measured compute charge without changing other state."""
        cost = float(measured_compute_cost)
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("measured_compute_cost must be finite and non-negative")
        self.energy = float(np.clip(self.energy - cost, 0.0, 1.0))

    def update(
        self,
        *,
        measured_compute_cost: float,
        surprise: float,
        conflict: float,
        information_gain: float,
        granted_rest_credit: float = 0.0,
    ) -> None:
        values = [measured_compute_cost, surprise, conflict, information_gain, granted_rest_credit]
        if not all(math.isfinite(float(v)) for v in values):
            raise ValueError("homeostasis inputs must be finite")
        if measured_compute_cost < 0 or granted_rest_credit < 0 or information_gain < 0:
            raise ValueError("cost, rest credit and information gain must be non-negative")
        if surprise < 0 or conflict < 0:
            raise ValueError("surprise and conflict must be non-negative")
        self.charge_compute_cost(measured_compute_cost)
        self.energy = float(np.clip(self.energy + granted_rest_credit, 0.0, 1.0))
        self.surprise = float(np.clip(0.75 * self.surprise + 0.25 * surprise, 0.0, 1.0))
        self.conflict = float(np.clip(0.75 * self.conflict + 0.25 * conflict, 0.0, 1.0))
        self.boredom = float(np.clip(0.9 * self.boredom + 0.1 * (1.0 - min(1.0, information_gain)), 0.0, 1.0))
        self.steps += 1

    def needs_sleep(self, energy_threshold: float = 0.2, conflict_threshold: float = 0.8) -> bool:
        return self.energy <= energy_threshold or self.conflict >= conflict_threshold


class ResonantDeltaField:
    """Fixed-by-sequence-length fast memory; storage is O(heads * width**2)."""
    def __init__(self, n_heads: int, d_head: int) -> None:
        if n_heads <= 0 or d_head <= 0:
            raise ValueError("n_heads and d_head must be positive")
        self.n_heads = int(n_heads)
        self.d_head = int(d_head)
        self.matrix = np.zeros((n_heads, d_head, d_head), dtype=np.float32)

    def _heads(self, vector: np.ndarray) -> np.ndarray:
        x = _finite_vector("memory vector", vector, self.n_heads * self.d_head)
        return x.reshape(self.n_heads, self.d_head)

    def read(self, query: np.ndarray) -> np.ndarray:
        q = self._heads(query).astype(np.float64)
        q /= np.linalg.norm(q, axis=-1, keepdims=True) + 1e-8
        return np.einsum("hij,hj->hi", self.matrix, q, optimize=True).astype(np.float32).reshape(-1)

    def write(self, key: np.ndarray, value: np.ndarray, *, write_strength: float, decay: float = 0.0) -> None:
        beta = _unit_interval("write_strength", write_strength)
        decay = float(decay)
        if not math.isfinite(decay) or not 0.0 <= decay < 1.0:
            raise ValueError("decay must be in [0, 1)")
        k = self._heads(key).astype(np.float64)
        v = self._heads(value).astype(np.float64)
        k /= np.linalg.norm(k, axis=-1, keepdims=True) + 1e-8
        prediction = np.einsum("hij,hj->hi", self.matrix, k, optimize=True)
        correction = np.einsum("hi,hj->hij", v - prediction, k, optimize=True)
        self.matrix = ((1.0 - decay) * self.matrix + beta * correction).astype(np.float32)
        if not np.isfinite(self.matrix).all():
            raise FloatingPointError("fast memory update produced non-finite values")

    def sleep_prune(self, threshold: float = 0.03, survivor_decay: float = 0.96) -> int:
        if threshold < 0 or not math.isfinite(threshold):
            raise ValueError("threshold must be finite and non-negative")
        if not 0.0 <= survivor_decay <= 1.0:
            raise ValueError("survivor_decay must be in [0, 1]")
        before = int(np.count_nonzero(self.matrix))
        self.matrix = np.where(np.abs(self.matrix) < threshold, 0.0, self.matrix * survivor_decay)
        return before - int(np.count_nonzero(self.matrix))


class EpisodicMemory:
    def __init__(self, capacity: int, width: int, top_k: int = 4) -> None:
        if capacity <= 0 or width <= 0 or top_k <= 0:
            raise ValueError("capacity, width and top_k must be positive")
        self.capacity, self.width, self.top_k = int(capacity), int(width), int(top_k)
        self.keys = np.zeros((capacity, width), dtype=np.float32)
        self.values = np.zeros((capacity, width), dtype=np.float32)
        self.salience = np.zeros(capacity, dtype=np.float32)
        self.count = 0

    def write(self, key: np.ndarray, value: np.ndarray, salience: float) -> None:
        k = _finite_vector("episodic key", key, self.width)
        v = _finite_vector("episodic value", value, self.width)
        if not math.isfinite(salience) or salience < 0:
            raise ValueError("salience must be finite and non-negative")
        normalized = k / (np.linalg.norm(k) + 1e-8)
        if self.count < self.capacity:
            idx = self.count
            self.count += 1
        else:
            idx = int(np.argmin(self.salience))
            if salience <= float(self.salience[idx]):
                return
        self.keys[idx], self.values[idx], self.salience[idx] = normalized, v, salience

    def retrieve(self, query: np.ndarray) -> tuple[np.ndarray, float]:
        q = _finite_vector("episodic query", query, self.width)
        if self.count == 0:
            return np.zeros(self.width, dtype=np.float32), 0.0
        q = q / (np.linalg.norm(q) + 1e-8)
        scores = self.keys[:self.count] @ q
        k = min(self.top_k, self.count)
        indices = np.argpartition(scores, -k)[-k:]
        weights = softmax(scores[indices] * math.sqrt(self.width))
        recalled = weights @ self.values[indices]
        return recalled.astype(np.float32), float(np.max(scores[indices]))

    def sleep_consolidate_and_prune(self, decay: float = 0.9, min_salience: float = 0.02) -> int:
        if not 0.0 <= decay <= 1.0 or min_salience < 0:
            raise ValueError("invalid sleep-pruning parameters")
        self.salience[:self.count] *= decay
        keep = self.salience[:self.count] >= min_salience
        removed = int(self.count - np.count_nonzero(keep))
        kept_keys = self.keys[:self.count][keep].copy()
        kept_values = self.values[:self.count][keep].copy()
        kept_salience = self.salience[:self.count][keep].copy()
        self.keys.fill(0.0)
        self.values.fill(0.0)
        self.salience.fill(0.0)
        self.count = len(kept_salience)
        self.keys[:self.count] = kept_keys
        self.values[:self.count] = kept_values
        self.salience[:self.count] = kept_salience
        return removed


class CerebellumReflexCache:
    """Exact canonical float32 cache; expected O(1) lookup after O(d) hashing."""
    def __init__(self, capacity: int = 64, min_hits: int = 2, max_error: float = 0.05) -> None:
        if capacity <= 0 or min_hits <= 1 or max_error < 0:
            raise ValueError("invalid reflex-cache limits")
        self.capacity, self.min_hits, self.max_error = int(capacity), int(min_hits), float(max_error)
        self.entries: OrderedDict[bytes, dict] = OrderedDict()

    @staticmethod
    def _fingerprint(vector: np.ndarray) -> tuple[bytes, np.ndarray]:
        x = np.ascontiguousarray(_finite_vector("reflex input", vector))
        meta = f"{x.dtype.str}:{x.shape}".encode("ascii")
        digest = hashlib.blake2b(meta + x.tobytes(), digest_size=16).digest()
        return digest, x.copy()

    def record_feedback(
        self,
        observation: np.ndarray,
        accepted_output: np.ndarray,
        *,
        prediction_error: float,
        feedback_verified: bool,
    ) -> bool:
        if not isinstance(feedback_verified, (bool, np.bool_)) or not bool(feedback_verified):
            return False
        try:
            prediction_error = float(prediction_error)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(prediction_error) or prediction_error < 0 or prediction_error > self.max_error:
            return False
        key, x = self._fingerprint(observation)
        y = _finite_vector("accepted_output", accepted_output)
        if key in self.entries:
            entry = self.entries[key]
            if not np.array_equal(entry["input"], x) or entry["output"].shape != y.shape:
                return False
            entry["hits"] += 1
            entry["output"] = (0.75 * entry["output"] + 0.25 * y).astype(np.float32)
            entry["max_error"] = max(float(entry["max_error"]), float(prediction_error))
            self.entries.move_to_end(key)
        else:
            self.entries[key] = {"input": x, "output": y.copy(), "hits": 1, "max_error": float(prediction_error)}
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
        return True

    def lookup(self, observation: np.ndarray) -> np.ndarray | None:
        key, x = self._fingerprint(observation)
        entry = self.entries.get(key)
        if entry is None or not np.array_equal(entry["input"], x):
            return None
        if entry["hits"] < self.min_hits or entry["max_error"] > self.max_error:
            return None
        self.entries.move_to_end(key)
        return entry["output"].copy()


class GoNoGoBrake:
    """Evidence threshold gate; missing or unverified evidence always vetoes."""
    def __init__(self) -> None:
        self.thresholds = {"confidence": 0.65, "coverage": 0.60, "uncertainty": 0.30,
                           "risk": 0.20, "contradiction": 0.20}

    def evaluate(
        self,
        *,
        confidence: float | None,
        evidence_coverage: float | None,
        uncertainty: float | None,
        risk: float | None,
        contradiction: float | None,
        evidence_verified: bool,
    ) -> dict:
        fields = {"confidence": confidence, "coverage": evidence_coverage,
                  "uncertainty": uncertainty, "risk": risk, "contradiction": contradiction}
        reasons = []
        normalized = {}
        for name, value in fields.items():
            if value is None:
                reasons.append(f"missing_{name}")
                continue
            try:
                normalized[name] = _unit_interval(name, float(value))
            except (TypeError, ValueError):
                reasons.append(f"invalid_{name}")
        if not isinstance(evidence_verified, (bool, np.bool_)) or not bool(evidence_verified):
            reasons.append("evidence_not_verified")
        checks = {
            "confidence": lambda x: x >= self.thresholds["confidence"],
            "coverage": lambda x: x >= self.thresholds["coverage"],
            "uncertainty": lambda x: x <= self.thresholds["uncertainty"],
            "risk": lambda x: x <= self.thresholds["risk"],
            "contradiction": lambda x: x <= self.thresholds["contradiction"],
        }
        for name, predicate in checks.items():
            if name in normalized and not predicate(normalized[name]):
                reasons.append(f"threshold_{name}")
        approved = not reasons
        go_score = normalized.get("confidence", 0.0) * normalized.get("coverage", 0.0)
        no_go_score = max(normalized.get("uncertainty", 1.0), normalized.get("risk", 1.0),
                          normalized.get("contradiction", 1.0))
        return {"approved": approved, "go_score": go_score, "no_go_score": no_go_score,
                "reasons": reasons}


class OtherMindState:
    """Actor-keyed belief vectors; observations are explicit and isolated."""
    def __init__(self, max_actors: int, width: int, retention: float = 0.7) -> None:
        if max_actors <= 0 or width <= 0 or not 0.0 <= retention < 1.0:
            raise ValueError("invalid other-mind dimensions or retention")
        self.max_actors, self.width, self.retention = int(max_actors), int(width), float(retention)
        self.states: OrderedDict[str, dict] = OrderedDict()

    def observe(self, actor_id: str, signal: np.ndarray) -> dict:
        if not isinstance(actor_id, str) or not actor_id.strip():
            raise ValueError("actor_id must be a non-empty string")
        x = _finite_vector("actor_signal", signal, self.width)
        if actor_id in self.states:
            entry = self.states[actor_id]
            entry["belief"] = (self.retention * entry["belief"] + (1.0 - self.retention) * x).astype(np.float32)
            entry["observations"] += 1
            self.states.move_to_end(actor_id)
        else:
            if len(self.states) >= self.max_actors:
                self.states.popitem(last=False)
            self.states[actor_id] = {"belief": x.copy(), "observations": 1}
        return self.snapshot(actor_id)

    def snapshot(self, actor_id: str) -> dict:
        entry = self.states.get(actor_id)
        if entry is None:
            return {"belief": np.zeros(self.width, dtype=np.float32), "observations": 0, "uncertainty": 1.0}
        uncertainty = 1.0 / math.sqrt(float(entry["observations"]))
        return {"belief": entry["belief"].copy(), "observations": entry["observations"],
                "uncertainty": uncertainty}


class IntrinsicCuriosity:
    """Boredom-like control state; asks the caller for candidate observations."""
    def __init__(self, width: int, threshold: float = 0.65, seed: int = 17) -> None:
        if width <= 0 or not 0.0 <= threshold <= 1.0:
            raise ValueError("invalid curiosity settings")
        self.width, self.threshold = int(width), float(threshold)
        self.boredom = 0.0
        self.rng = np.random.default_rng(seed)

    def update(self, information_gain: float) -> None:
        if not math.isfinite(information_gain) or information_gain < 0:
            raise ValueError("information_gain must be finite and non-negative")
        self.boredom = float(np.clip(0.9 * self.boredom + 0.1 * (1.0 - min(1.0, information_gain)), 0.0, 1.0))

    def propose(self, current_state: np.ndarray, candidates: Iterable[np.ndarray] | None = None) -> dict:
        state = _finite_vector("current_state", current_state, self.width)
        if self.boredom < self.threshold:
            return {"requested": False, "candidate": None, "boredom": self.boredom,
                    "reason": "curiosity_threshold_not_reached"}
        if candidates is None:
            return {"requested": True, "candidate": None, "boredom": self.boredom,
                    "reason": "external_candidate_pool_required"}
        pool = [_finite_vector("candidate", item, self.width) for item in candidates]
        if not pool:
            return {"requested": True, "candidate": None, "boredom": self.boredom,
                    "reason": "candidate_pool_empty"}
        novelty_scores = [1.0 - max(0.0, cosine_similarity(state, item)) for item in pool]
        chosen = int(np.argmax(novelty_scores))
        return {"requested": True, "candidate": pool[chosen].copy(), "candidate_index": chosen,
                "novelty_score": float(novelty_scores[chosen]), "boredom": self.boredom,
                "reason": "highest_novelty_candidate"}


class AttentionSchema:
    """Bounded focus self-monitor with capped local-minimum escape."""
    def __init__(self, width: int, *, threshold: float = 0.85, max_escapes: int = 2, seed: int = 31) -> None:
        if width <= 0 or not 0.0 <= threshold <= 1.0 or max_escapes < 0:
            raise ValueError("invalid attention-schema settings")
        self.width = int(width)
        self.threshold = float(threshold)
        self.max_escapes = int(max_escapes)
        self.focus = np.zeros(width, dtype=np.float32)
        self.previous_position: np.ndarray | None = None
        self.escapes = 0
        self.rng = np.random.default_rng(seed)

    def steer(self, query: np.ndarray, gain: float = 0.15) -> np.ndarray:
        q = _finite_vector("attention query", query, self.width)
        if not math.isfinite(gain) or gain < 0:
            raise ValueError("gain must be finite and non-negative")
        return np.clip(q + gain * self.focus, -6.0, 6.0).astype(np.float32)

    def update(self, position: np.ndarray, target: np.ndarray, residual: float) -> bool:
        z = _finite_vector("attention position", position, self.width)
        t = _finite_vector("attention target", target, self.width)
        if not math.isfinite(residual) or residual < 0:
            raise ValueError("residual must be finite and non-negative")
        has_previous = self.previous_position is not None
        movement_sq = (float(np.sum((z - self.previous_position) ** 2))
                       if has_previous else math.inf)
        self.focus = np.clip(0.9 * self.focus + 0.1 * t, -3.0, 3.0).astype(np.float32)
        self.previous_position = z.copy()
        stagnation = math.exp(-movement_sq / 0.08) * min(1.0, residual)
        if has_previous and stagnation > self.threshold and self.escapes < self.max_escapes:
            kick = self.rng.normal(0.0, 1.0, size=self.width).astype(np.float32)
            focus_norm = float(np.linalg.norm(self.focus))
            if focus_norm > 1e-8:
                unit_focus = self.focus / focus_norm
                kick -= float(np.dot(kick, unit_focus)) * unit_focus
            kick /= np.linalg.norm(kick) + 1e-8
            self.focus = np.clip(self.focus + 0.15 * kick, -3.0, 3.0).astype(np.float32)
            self.escapes += 1
            return True
        return False


def damped_verlet_step(
    position: np.ndarray,
    momentum: np.ndarray,
    gradient,
    *,
    dt: float,
    damping: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact half-damping / conservative KDK / half-damping split.

    Only the middle kick-drift-kick map is symplectic. The full split is
    dissipative when damping > 0 and must not be labelled symplectic as a whole.
    """
    z = _finite_vector("position", position)
    p = _finite_vector("momentum", momentum, z.size)
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(damping) or damping < 0:
        raise ValueError("dt must be positive and damping non-negative")
    half_decay = math.exp(-0.5 * damping * dt)
    grad_1 = _finite_vector("gradient", gradient(z), z.size)
    p_half = half_decay * p - 0.5 * dt * grad_1
    z_next = z + dt * p_half
    grad_2 = _finite_vector("gradient", gradient(z_next), z.size)
    p_next = half_decay * (p_half - 0.5 * dt * grad_2)
    if not np.isfinite(z_next).all() or not np.isfinite(p_next).all():
        raise FloatingPointError("damped Verlet step became non-finite")
    return z_next.astype(np.float32), p_next.astype(np.float32)


def counterfactual_branch_weights(actions: np.ndarray, inverse_temperature: float) -> np.ndarray:
    if not math.isfinite(inverse_temperature) or inverse_temperature <= 0:
        raise ValueError("inverse_temperature must be finite and positive")
    return softmax(-float(inverse_temperature) * np.asarray(actions, dtype=np.float64))


class EquilibriumPropagationLinear:
    """Exact two-phase EP reference for a tiny quadratic energy-based model.

    E(s;W,x)=0.5||s-(Wx+b)||² and C(s,y)=0.5||s-y||². The free
    equilibrium is s0=Wx+b; the nudged equilibrium is
    s_beta=(s0 + beta*y)/(1+beta). A contrast of local energy derivatives
    divided by beta updates the parameters. This is not a general EP proof.
    """
    def __init__(self, in_dim: int, out_dim: int, seed: int = 23) -> None:
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError("in_dim and out_dim must be positive")
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(0.0, 0.05, (out_dim, in_dim)).astype(np.float64)
        self.bias = np.zeros(out_dim, dtype=np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = _finite_vector("EP input", x, self.weights.shape[1]).astype(np.float64)
        return (self.weights @ x + self.bias).astype(np.float32)

    def learn(self, x: np.ndarray, target: np.ndarray, *, beta: float = 0.05, learning_rate: float = 0.1) -> dict:
        x = _finite_vector("EP input", x, self.weights.shape[1]).astype(np.float64)
        y = _finite_vector("EP target", target, self.weights.shape[0]).astype(np.float64)
        if not math.isfinite(beta) or beta <= 0 or beta > 1:
            raise ValueError("beta must be finite and in (0, 1]")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        free = self.weights @ x + self.bias
        nudged = (free + beta * y) / (1.0 + beta)
        grad_free_w = np.outer(free - free, x)
        grad_nudged_w = np.outer(free - nudged, x)
        grad_free_b = free - free
        grad_nudged_b = free - nudged
        grad_w = (grad_nudged_w - grad_free_w) / beta
        grad_b = (grad_nudged_b - grad_free_b) / beta
        loss_before = 0.5 * float(np.sum((free - y) ** 2))
        self.weights -= learning_rate * grad_w
        self.bias -= learning_rate * grad_b
        updated = self.weights @ x + self.bias
        loss_after = 0.5 * float(np.sum((updated - y) ** 2))
        return {"loss_before": loss_before, "loss_after": loss_after,
                "free_state": free.astype(np.float32), "nudged_state": nudged.astype(np.float32),
                "gradient_scale": 1.0 / (1.0 + beta)}


class PLCAOmegaBrain:
    """Integrated vector sandbox; environment, evidence and scheduler stay external."""
    def __init__(
        self,
        d_in: int = 32,
        d_model: int = 64,
        n_heads: int = 4,
        d_out: int = 16,
        seed: int = 42,
    ) -> None:
        if d_in <= 0 or d_model <= 0 or n_heads <= 0 or d_model % n_heads != 0 or d_out <= 0:
            raise ValueError("dimensions must be positive and d_model divisible by n_heads")
        rng = np.random.default_rng(seed)
        self.d_in, self.d_model, self.d_out = int(d_in), int(d_model), int(d_out)
        self.encoder = rng.normal(0.0, 1.0 / math.sqrt(d_in), (d_model, d_in)).astype(np.float32)
        self.predictor = rng.normal(0.0, 0.1, (d_in, d_model)).astype(np.float32)
        self.fast_memory = ResonantDeltaField(n_heads, d_model // n_heads)
        self.episodic = EpisodicMemory(capacity=128, width=d_model, top_k=6)
        self.reflex = CerebellumReflexCache()
        self.chemistry = Neuromodulators()
        self.homeostasis = Homeostasis()
        self.brake = GoNoGoBrake()
        self.other_minds = OtherMindState(max_actors=32, width=d_model)
        self.curiosity = IntrinsicCuriosity(width=d_model, seed=seed + 1)
        self.attention_schema = AttentionSchema(width=d_model, seed=seed + 3)
        self.rng = rng
        self.ep = EquilibriumPropagationLinear(d_model, d_out, seed=seed + 2)
        self.z = np.zeros(d_model, dtype=np.float32)
        self.p = np.zeros(d_model, dtype=np.float32)
        self.self_model = np.zeros(d_model, dtype=np.float32)
        self.last_proposal = np.zeros(d_model, dtype=np.float32)

    def _potential_gradient(self, z: np.ndarray, observation: np.ndarray, target: np.ndarray) -> np.ndarray:
        prediction_error = self.predictor @ z - observation
        grad = self.predictor.T @ prediction_error
        grad += 0.35 * (z - target)
        grad += 0.08 * (z - self.self_model)
        return grad.astype(np.float32)

    def perceive_and_think(
        self,
        observation: np.ndarray,
        *,
        actor_id: str | None = None,
        actor_signal: np.ndarray | None = None,
        confidence: float | None = None,
        evidence_coverage: float | None = None,
        uncertainty: float | None = None,
        risk: float | None = None,
        contradiction: float | None = None,
        evidence_verified: bool = False,
        max_ticks: int = 8,
        measured_compute_cost: float = 0.0,
    ) -> dict:
        x = _finite_vector("observation", observation, self.d_in)
        if max_ticks <= 0 or max_ticks > 32:
            raise ValueError("max_ticks must be in [1, 32]")
        if not math.isfinite(measured_compute_cost) or measured_compute_cost < 0:
            raise ValueError("measured_compute_cost must be finite and non-negative")

        cached = self.reflex.lookup(x)
        if cached is not None:
            # Reflex hits still consume hashing, lookup and evidence-gate compute.
            self.homeostasis.charge_compute_cost(measured_compute_cost)
            gate = self.brake.evaluate(confidence=confidence, evidence_coverage=evidence_coverage,
                                       uncertainty=uncertainty, risk=risk, contradiction=contradiction,
                                       evidence_verified=evidence_verified)
            if gate["approved"]:
                self.last_proposal = cached.copy()
                return {"mode": "SYSTEM_0_VERIFIED_REFLEX", "proposal": cached, "approved": True,
                        "ticks": 0, "brake": gate, "reflex_hit": True}
            return {"mode": "SYSTEM_0_REFLEX_HELD_BY_BRAKE", "proposal": None, "approved": False,
                    "ticks": 0, "brake": gate, "reflex_hit": True}

        predicted = self.predictor @ self.z
        residual = x - predicted
        surprise = float(np.linalg.norm(residual) / math.sqrt(self.d_in))
        threshold = 0.08 * math.exp(float(np.clip(0.8 * (1.0 - self.homeostasis.energy)
                                                   - 0.4 * self.homeostasis.surprise, -4.0, 4.0)))
        # The predictor and gate have run; only downstream refinement is skipped.
        if surprise <= threshold:
            self.homeostasis.update(measured_compute_cost=measured_compute_cost, surprise=surprise,
                                    conflict=0.0, information_gain=0.0)
            self.curiosity.update(0.0)
            return {"mode": "PREDICTION_GATE_SKIP", "proposal": None, "approved": False,
                    "ticks": 0, "surprise": surprise, "gate_threshold": threshold,
                    "reason": "prediction_and_gate_costs_were_still_incurred"}

        encoded = np.tanh(self.encoder @ residual).astype(np.float32)
        encoded = self.attention_schema.steer(encoded)
        fast_recall = self.fast_memory.read(encoded)
        episodic_recall, episodic_match = self.episodic.retrieve(encoded)
        sensory_weight = 0.45 + 0.30 * self.chemistry.state.acetylcholine
        memory_weight = 1.0 - sensory_weight
        target = (sensory_weight * encoded + memory_weight *
                  (0.55 * fast_recall + 0.45 * episodic_recall)).astype(np.float32)

        if actor_id is not None and actor_signal is not None:
            actor_encoded = np.tanh(self.encoder @ _finite_vector("actor_signal", actor_signal, self.d_in))
            other = self.other_minds.observe(actor_id, actor_encoded)
            target = (0.9 * target + 0.1 * other["belief"]).astype(np.float32)
        elif actor_id is not None or actor_signal is not None:
            raise ValueError("actor_id and actor_signal must be supplied together")

        self.p = np.clip(self.p + 0.2 * (target - self.z), -5.0, 5.0).astype(np.float32)
        ticks = min(max_ticks, 4 + int(round(4.0 * self.chemistry.state.serotonin)))
        damping = 0.35 + 0.45 * self.chemistry.state.noradrenaline
        trap_escapes = 0
        for tick_index in range(ticks):
            self.z, self.p = damped_verlet_step(
                self.z, self.p,
                lambda state: self._potential_gradient(state, x, target),
                dt=0.08, damping=damping,
            )
            residual_level = float(np.linalg.norm(self._potential_gradient(self.z, x, target))
                                   / math.sqrt(self.d_model))
            if self.attention_schema.update(self.z, target, residual_level):
                trap_escapes += 1
                target = np.clip(0.9 * target + 0.1 * self.attention_schema.focus,
                                 -6.0, 6.0).astype(np.float32)
            if float(np.dot(self.p, self.p)) < 1e-5:
                break
        ticks_used = tick_index + 1
        used_imagination = False
        imagination = None
        if surprise > 0.65 and self.homeostasis.energy > 0.35:
            imagination = self.counterfactual_imagine(x, target, branches=3, horizon=3)
            used_imagination = True
        final_error = self.predictor @ self.z - x
        final_surprise = float(np.linalg.norm(final_error) / math.sqrt(self.d_in))
        conflict = float(np.clip(np.linalg.norm(self.z - target) / (math.sqrt(self.d_model) + 1e-8), 0.0, 1.0))

        gate = self.brake.evaluate(confidence=confidence, evidence_coverage=evidence_coverage,
                                   uncertainty=uncertainty, risk=risk, contradiction=contradiction,
                                   evidence_verified=evidence_verified)
        self.chemistry.update(reward_prediction_error=0.0, surprise=final_surprise,
                              novelty=min(1.0, surprise), conflict=conflict,
                              available_budget=self.homeostasis.energy)
        self.homeostasis.update(measured_compute_cost=measured_compute_cost, surprise=final_surprise,
                                conflict=conflict, information_gain=max(0.0, surprise-final_surprise))
        self.curiosity.update(max(0.0, surprise - final_surprise))
        self.fast_memory.write(encoded, self.z, write_strength=0.2 + 0.3 * self.chemistry.state.dopamine,
                               decay=0.001)
        if surprise > 0.25:
            self.episodic.write(encoded, self.z, salience=surprise)
        self.self_model = (0.98 * self.self_model + 0.02 * self.z).astype(np.float32)

        proposal = self.z.copy() if gate["approved"] else None
        if gate["approved"]:
            self.last_proposal = self.z.copy()
        mode = "SYSTEM_2_VERLET_COUNTERFACTUAL" if used_imagination else "SYSTEM_2_VERLET"
        if not gate["approved"]:
            mode = "SYSTEM_2_VETOED"
        return {"mode": mode, "proposal": proposal, "approved": gate["approved"], "ticks": ticks_used,
                "trap_escapes": trap_escapes, "used_imagination": used_imagination,
                "imagination": imagination, "surprise": final_surprise, "initial_surprise": surprise,
                "episodic_similarity": episodic_match, "brake": gate,
                "neuromodulators": vars(self.chemistry.state).copy(),
                "energy_control": self.homeostasis.energy}

    def counterfactual_imagine(
        self,
        observation: np.ndarray,
        target: np.ndarray,
        *,
        branches: int = 3,
        horizon: int = 3,
        inverse_temperature: float = 2.0,
    ) -> dict:
        """Compare bounded latent futures while leaving real fast memory frozen."""
        x = _finite_vector("imagination observation", observation, self.d_in)
        target_state = _finite_vector("imagination target", target, self.d_model)
        if not 1 <= branches <= 8 or not 1 <= horizon <= 8:
            raise ValueError("branches and horizon must be in [1, 8]")
        initial_z, initial_p = self.z.copy(), self.p.copy()
        memory_snapshot = self.fast_memory.matrix.copy()
        final_positions, final_momenta, actions = [], [], []
        for branch in range(branches):
            z_branch, p_branch = initial_z.copy(), initial_p.copy()
            if branch:
                p_branch += self.rng.normal(0.0, 0.15, size=self.d_model).astype(np.float32)
            action = 0.0
            for _ in range(horizon):
                z_branch, p_branch = damped_verlet_step(
                    z_branch, p_branch,
                    lambda state: self._potential_gradient(state, x, target_state),
                    dt=0.08, damping=0.5,
                )
                error = self.predictor @ z_branch - x
                action += (0.5 * float(np.dot(error, error))
                           + 0.175 * float(np.sum((z_branch - target_state) ** 2))
                           + 0.15 * float(np.dot(p_branch, p_branch)))
            final_positions.append(z_branch)
            final_momenta.append(p_branch)
            actions.append(action)
        weights = counterfactual_branch_weights(np.asarray(actions), inverse_temperature)
        self.z = np.average(np.stack(final_positions), axis=0, weights=weights).astype(np.float32)
        self.p = np.average(np.stack(final_momenta), axis=0, weights=weights).astype(np.float32)
        if not np.array_equal(memory_snapshot, self.fast_memory.matrix):
            raise RuntimeError("counterfactual rollouts must leave real fast memory unchanged")
        return {"actions": actions, "weights": weights, "branches": branches, "horizon": horizon}

    def record_verified_feedback(
        self,
        observation: np.ndarray,
        accepted_latent: np.ndarray,
        *,
        prediction_error: float,
        feedback_verified: bool,
    ) -> bool:
        latent = _finite_vector("accepted_latent", accepted_latent, self.d_model)
        return self.reflex.record_feedback(observation, latent,
                                           prediction_error=prediction_error,
                                           feedback_verified=feedback_verified)

    def reset_session(self) -> None:
        """Clear per-session state while preserving shared learned parameters.

        Use one PLCAOmegaBrain instance per concurrent session. Before reusing an
        instance for a different session, call this method. Encoder, predictor
        and learned EP output weights are retained; caches, memories, actor
        beliefs, self state, focus, momentum and control signals are cleared.
        """
        self.z.fill(0.0)
        self.p.fill(0.0)
        self.self_model.fill(0.0)
        self.last_proposal.fill(0.0)
        self.fast_memory.matrix.fill(0.0)
        self.episodic.keys.fill(0.0)
        self.episodic.values.fill(0.0)
        self.episodic.salience.fill(0.0)
        self.episodic.count = 0
        self.reflex.entries.clear()
        self.other_minds.states.clear()
        self.chemistry = Neuromodulators()
        self.homeostasis = Homeostasis()
        self.curiosity.boredom = 0.0
        self.attention_schema.focus.fill(0.0)
        self.attention_schema.previous_position = None
        self.attention_schema.escapes = 0

    def learn_equilibrium(self, target: np.ndarray, *, beta: float = 0.05,
                          learning_rate: float = 0.05) -> dict:
        result = self.ep.learn(self.z, target, beta=beta, learning_rate=learning_rate)
        reward_prediction_error = result["loss_before"] - result["loss_after"]
        self.chemistry.update(reward_prediction_error=reward_prediction_error,
                              surprise=self.homeostasis.surprise,
                              novelty=self.curiosity.boredom,
                              conflict=self.homeostasis.conflict,
                              available_budget=self.homeostasis.energy)
        key = self.z.copy()
        self.fast_memory.write(key, key,
                               write_strength=0.1 + 0.2 * self.chemistry.state.dopamine,
                               decay=0.0)
        return result

    def scheduler_tick(
        self,
        *,
        scheduler_granted: bool,
        rest_credit: float = 0.0,
        candidate_observations: Iterable[np.ndarray] | None = None,
    ) -> dict:
        """One explicit scheduler call; there is no self-running heartbeat."""
        if not isinstance(scheduler_granted, (bool, np.bool_)) or not bool(scheduler_granted):
            return {"event": "NO_SCHEDULER_GRANT", "sleep_executed": False}
        if rest_credit < 0 or not math.isfinite(rest_credit):
            raise ValueError("rest_credit must be finite and non-negative")
        self.homeostasis.update(measured_compute_cost=0.0, surprise=0.0,
                                conflict=self.homeostasis.conflict, information_gain=0.0,
                                granted_rest_credit=rest_credit)
        if self.homeostasis.needs_sleep():
            sleep = self.deep_sleep_cycle()
            return {"event": "EXPLICIT_REST_AND_SLEEP", "sleep_executed": True, **sleep}
        candidates = None if candidate_observations is None else [
            np.tanh(self.encoder @ _finite_vector("candidate observation", x, self.d_in))
            for x in candidate_observations
        ]
        curiosity = self.curiosity.propose(self.z, candidates)
        return {"event": "EXPLICIT_IDLE_TICK", "sleep_executed": False, "curiosity": curiosity,
                "energy": self.homeostasis.energy, "boredom": self.curiosity.boredom}

    def deep_sleep_cycle(self) -> dict:
        """Bounded cleanup; it does not manufacture energy or prune model weights."""
        pruned = self.fast_memory.sleep_prune(threshold=0.04, survivor_decay=0.96)
        removed = self.episodic.sleep_consolidate_and_prune(decay=0.9, min_salience=0.02)
        self.p.fill(0.0)
        # Consolidation reduces accumulated conflict/surprise without creating energy.
        self.homeostasis.conflict *= 0.5
        self.homeostasis.surprise *= 0.6
        return {"pruned_fast_memory_values": pruned, "episodic_records_removed": removed,
                "energy": self.homeostasis.energy, "conflict": self.homeostasis.conflict,
                "surprise": self.homeostasis.surprise, "note": "no automatic energy recharge"}


__all__ = [
    "CODEBOOK", "Neuromodulators", "Homeostasis", "ResonantDeltaField", "EpisodicMemory",
    "CerebellumReflexCache", "GoNoGoBrake", "OtherMindState", "IntrinsicCuriosity",
    "AttentionSchema", "EquilibriumPropagationLinear", "PLCAOmegaBrain", "quantize_5_symbol_power2",
    "shift_add_matvec_int", "damped_verlet_step", "counterfactual_branch_weights",
]
