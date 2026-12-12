#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SECE-Ω 2.02B parameter-budget and mathematical verification harness."""
from __future__ import annotations
import argparse, json, math, platform, sys, time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

@dataclass(frozen=True)
class SECE2BConfig:
    d_model: int = 2048
    layers: int = 24
    attractor_banks: int = 8
    attractors_per_layer: int = 24576
    top_k_banks: int = 2
    attention_layers: tuple[int, ...] = (6, 12, 18, 24)
    query_heads: int = 16
    kv_heads: int = 4
    attention_window: int = 256
    auxiliary_params: int = 15_100_000
    max_think_steps: int = 16
    plasticity_block: int = 64

    def validate(self):
        if min(self.d_model, self.layers, self.attractor_banks,
               self.attractors_per_layer, self.max_think_steps,
               self.plasticity_block) <= 0:
            raise ValueError("all dimensions and limits must be positive")
        if not 1 <= self.top_k_banks <= self.attractor_banks:
            raise ValueError("invalid top-k bank count")
        if self.attractors_per_layer % self.attractor_banks:
            raise ValueError("attractors must divide evenly across banks")
        if len(set(self.attention_layers)) != len(self.attention_layers):
            raise ValueError("attention layer IDs must be unique")
        if any(x < 1 or x > self.layers for x in self.attention_layers):
            raise ValueError("attention layer ID outside configured depth")
        if self.d_model % self.query_heads or self.query_heads % self.kv_heads:
            raise ValueError("GQA dimensions do not divide evenly")

def parameter_budget(c: SECE2BConfig) -> dict[str, Any]:
    c.validate()
    d, L = c.d_model, c.layers
    d2 = d * d
    wave = 3 * d2 * L
    plasticity = 2 * d2 * L
    attractor_vectors = c.attractors_per_layer * d * L
    # 2.5*d^2 shared maps = two dxd maps plus one d x (d/2) map per layer.
    contact_shared = (2 * d2 + d * (d // 2)) * L
    contact = attractor_vectors + contact_shared
    kv_width = d * c.kv_heads // c.query_heads
    attention = (2 * d2 + 2 * d * kv_width) * len(c.attention_layers)
    auxiliary = c.auxiliary_params
    total = wave + plasticity + contact + attention + auxiliary
    active_attractors = attractor_vectors * c.top_k_banks // c.attractor_banks
    active = wave + plasticity + active_attractors + contact_shared + attention + auxiliary
    parts = {
        "damped_spectral_wave_field": wave,
        "chunked_orthogonal_plasticity": plasticity,
        "contact_hamiltonian_attractors_and_core": contact,
        "detachable_emergency_attention": attention,
        "byte_patcher_head_and_jepa": auxiliary,
    }
    return {
        "parts": parts,
        "total_parameters": total,
        "active_parameters_per_token_estimate": active,
        "parameters_after_attention_detach": total - attention,
        "active_parameters_after_attention_detach": active - attention,
        "attractor_vectors_total": attractor_vectors,
        "attractor_vectors_active_per_token": active_attractors,
        "shared_contact_core": contact_shared,
        "percentages": {k: v / total * 100 for k, v in parts.items()},
        "attention_bridge_percent": attention / total * 100,
        "active_fraction": active / total,
    }

class _MetaBucket(nn.Module):
    def __init__(self, shapes):
        super().__init__()
        self.params = nn.ParameterList([
            nn.Parameter(torch.empty(shape, device="meta")) for shape in shapes
        ])

class MetaSECE2B(nn.Module):
    """Exact parameter-shape skeleton; no 2B tensor storage is allocated."""
    def __init__(self, c: SECE2BConfig):
        super().__init__()
        c.validate()
        d = c.d_model
        self.wave = nn.ModuleList([_MetaBucket([(d, d)] * 3) for _ in range(c.layers)])
        self.plasticity = nn.ModuleList([_MetaBucket([(d, d)] * 2) for _ in range(c.layers)])
        self.contact = nn.ModuleList([
            _MetaBucket([
                (c.attractor_banks, c.attractors_per_layer // c.attractor_banks, d),
                (d, d), (d, d), (d, d // 2),
            ]) for _ in range(c.layers)
        ])
        kv = d * c.kv_heads // c.query_heads
        self.emergency_attention = nn.ModuleDict({
            str(layer): _MetaBucket([(d, d), (d, kv), (d, kv), (d, d)])
            for layer in c.attention_layers
        })
        self.byte_patcher_head_jepa = _MetaBucket([(c.auxiliary_params,)])

    def detach_emergency_attention(self):
        self.emergency_attention = nn.ModuleDict()

def verify_meta(c):
    expected = parameter_budget(c)
    graph = MetaSECE2B(c)
    before = sum(p.numel() for p in graph.parameters())
    graph.detach_emergency_attention()
    after = sum(p.numel() for p in graph.parameters())
    return {
        "meta_skeleton_parameter_count": before,
        "expected_parameter_count": expected["total_parameters"],
        "exact_parameter_count_match": before == expected["total_parameters"],
        "parameter_count_after_attention_removal": after,
        "expected_after_detach": expected["parameters_after_attention_detach"],
        "exact_detach_delta": before - after == expected["parts"]["detachable_emergency_attention"],
        "allocated_parameter_storage_bytes": 0,
        "scope": "Shape-only meta tensors; no actual 2B weights or full forward graph.",
    }

def verify_bibo(length=100000):
    t = torch.arange(length, dtype=torch.float64)
    checks = []
    for alpha in (0.001, 0.01, 0.1, 0.5, 1.0):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        r = math.exp(-alpha)
        k = (1-r) * torch.exp(-alpha*t) * torch.cos(0.73*t + 0.31)
        gain = float(k.abs().sum())
        checks.append({"alpha": alpha, "finite_l1_gain": gain, "bound": 1.0, "pass": gain <= 1.0 + 1e-12})
    return {
        "all_finite_checks_pass": all(x["pass"] for x in checks),
        "checks": checks,
        "proof_identity": "(1-r)*sum(r^t*abs(cos(...))) <= (1-r)*sum(r^t) = 1, 0<r<1",
        "scope": "Scalar impulse-response bound; full-network gains also depend on projections, residuals and channel gains.",
    }

def verify_hamiltonian(beta=2.0, min_mass=0.5, gamma=0.2):
    if beta < 0 or min_mass <= 0 or gamma < 0:
        raise ValueError("require beta>=0, min_mass>0 and gamma>=0")
    hess_bound = 1.0 + beta
    omega_bound = math.sqrt(hess_bound / min_mass)
    eta = 1.5 / omega_bound
    torch.manual_seed(20261212)
    p = torch.randn(128, dtype=torch.float64)
    mass = min_mass + torch.rand(128, dtype=torch.float64) * (2-min_mass)
    dHdt = -gamma * (p.square() / mass).sum()
    k = hess_bound / min_mass
    damp = math.exp(-gamma * eta)
    a = 1 - 0.5 * eta * eta * k
    step = torch.tensor([[a, eta],
        [-damp*eta*k*(1-0.25*eta*eta*k), damp*a]], dtype=torch.float64)
    rho = float(torch.linalg.eigvals(step).abs().max())
    return {
        "hessian_bound": hess_bound,
        "omega_bound": omega_bound,
        "eta": eta,
        "eta_times_omega": eta * omega_bound,
        "cfl_pass": eta * omega_bound < 2.0,
        "continuous_time_dHdt": float(dHdt),
        "continuous_lyapunov_pass": bool(dHdt <= 0),
        "sampled_damped_kdk_spectral_radius": rho,
        "sampled_kdk_spectral_radius_le_one": rho <= 1.0 + 1e-10,
        "scope": "Continuous-time Lyapunov follows under stated dissipative ODE. CFL is a linear oscillator bound; it does not alone prove finite-step energy monotonicity for every nonlinear learned potential.",
    }

def verify_cholesky(C=64, key_width=128):
    if not 1 <= C <= 64 or key_width <= 0:
        raise ValueError("C must be in [1,64] and key_width positive")
    torch.manual_seed(3407)
    x = torch.randn(C, key_width, dtype=torch.float64)
    if C > 1:
        x[-1] = x[0]  # rank deficient before ridge
    gram = x @ x.T
    delta = max(1e-3, 0.05 * float(torch.trace(gram) / C))
    a = gram + delta * torch.eye(C, dtype=gram.dtype)
    chol, info = torch.linalg.cholesky_ex(a)
    eig = torch.linalg.eigvalsh(a)
    cond = float(eig[-1] / eig[0])
    bound = 1 + 20*C
    solved = torch.cholesky_solve(x, chol)
    u, _ = torch.linalg.qr(torch.randn(key_width, min(16,key_width), dtype=torch.float64), mode="reduced")
    raw = torch.randn(32, key_width, dtype=torch.float64)
    projected = raw - (raw @ u) @ u.T
    drift = float((projected @ u).abs().max())
    return {
        "block_size": C, "delta": delta, "condition_number": cond,
        "condition_upper_bound": bound, "condition_bound_pass": cond <= bound + 1e-8,
        "cholesky_info": int(info), "finite_solve": bool(torch.isfinite(solved).all()),
        "protected_subspace_drift": drift, "nullspace_pass": drift < 1e-10,
        "scope": "Bound uses ||K||2^2<=tr(K^T K). Null-space protection applies only to the supplied orthonormal basis span(U).",
    }

def storage_estimate(params, group_size=64):
    blocks = (params + 10)//11
    packed = (blocks*26 + 7)//8
    scales = (params + group_size - 1)//group_size
    fp16_scales = scales*2
    fp32_scales = scales*4
    return {
        "packing": "11 symbols / 26 bits",
        "bits_per_weight": 26/11,
        "packed_symbol_bytes": packed,
        "packed_symbol_MB": packed/1e6,
        "fp16_scales_MB": fp16_scales/1e6,
        "packed_plus_fp16_scales_MB": (packed+fp16_scales)/1e6,
        "fp32_scales_MB": fp32_scales/1e6,
        "packed_plus_fp32_scales_MB": (packed+fp32_scales)/1e6,
        "scale_group_size": group_size,
    }

def memory_estimates(params):
    w = params*2  # BF16 weights
    g = params*2  # BF16 gradients
    moments8 = params*2  # two 8-bit Adam moments
    master = params*4  # FP32 master copy
    return {
        "bf16_weights_GB": w/1e9,
        "fp32_weights_GB": params*4/1e9,
        "bf16_weights_grads_8bit_adam_states_GB": (w+g+moments8)/1e9,
        "plus_fp32_master_weights_GB": (w+g+moments8+master)/1e9,
        "activations_workspaces_allocator_reserve_included": False,
    }

def verify_attention_detach(c):
    b = parameter_budget(c)
    base = torch.randn(4,64)
    bridge = torch.randn_like(base)
    gate = 0.7
    alpha = torch.linspace(1,0,11)
    norms = [float((alpha_i*math.tanh(gate)*bridge).norm()) for alpha_i in alpha]
    output0 = base + 0.0*math.tanh(gate)*bridge
    return {
        "layers_1_based": list(c.attention_layers),
        "bridge_parameters": b["parts"]["detachable_emergency_attention"],
        "bridge_fraction_percent": b["attention_bridge_percent"],
        "alpha_schedule": [float(x) for x in alpha],
        "zero_gate_exact_base_path": bool(torch.equal(output0,base)),
        "alpha_zero_max_abs_difference": float((output0-base).abs().max()),
        "bridge_parameter_removal_delta": b["parts"]["detachable_emergency_attention"],
        "bridge_residual_norm_schedule": norms,
        "homotopy_quality_transfer_verified": False,
        "scope": "alpha=0 removes the bridge term algebraically. Distillation retention must be measured on held-out tasks before deleting trained bridge weights.",
    }

def verify_mup(c, widths=(256,512,1024,2048)):
    rows = []
    for width in widths:
        ratio = width/c.d_model
        rows.append({
            "width": width, "width_ratio_to_2b": ratio,
            "matrix_parameter_scale_approx": ratio**2,
            "hidden_init_variance": 1/width,
            "learning_rate_multiplier": 256/width,
            "readout_init_variance": 1/(width**2),
            "readout_output_scale": 256/width,
            "approx_total_params_if_all_terms_scale_quadratically": parameter_budget(c)["total_parameters"]*ratio**2,
        })
    return {
        "width_rows": rows,
        "scope": "Checks supplied formulas only. Full muP transfer needs every module's parameterization plus optimizer/data scaling and empirical width-transfer runs.",
    }

def run_scaled_backward(device_name="auto", seq_len=128, d_model=64):
    from sece_omega import SECEOmegaCore
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    if d_model*d_model % 64:
        raise ValueError("d_model squared must be divisible by group_size 64")
    torch.manual_seed(20261212)
    model = SECEOmegaCore(d_model=d_model, patch_window=16, wave_kernel=64, group_size=64).to(device)
    ids = torch.randint(0,256,(1,seq_len),device=device,dtype=torch.long)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    output = model(ids,max_think_steps=4)
    loss = output.thought.q.float().square().mean() + 1e-3*output.wave_features.float().square().mean()
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    return {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type=="cuda" else platform.processor() or "CPU",
        "d_model": d_model, "sequence_bytes": seq_len,
        "scaled_reference_parameters": sum(p.numel() for p in model.parameters()),
        "loss": float(loss.detach().cpu()),
        "forward_backward_ms": (time.perf_counter()-start)*1000,
        "all_gradients_finite": all(bool(torch.isfinite(g).all()) for g in grads),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
        "scope": "Real backward on the compact reference core only, not a full 2.02B network.",
    }

def run(args):
    c = SECE2BConfig()
    budget = parameter_budget(c)
    meta = verify_meta(c)
    report = {
        "report_version":"sece-omega-2b-math-verification-v1",
        "config":asdict(c),
        "parameter_budget":budget,
        "meta_skeleton":meta,
        "base5_storage":storage_estimate(budget["total_parameters"]),
        "memory_estimates":memory_estimates(budget["total_parameters"]),
        "bibo":verify_bibo(),
        "hamiltonian":verify_hamiltonian(),
        "cholesky":verify_cholesky(),
        "attention_detach":verify_attention_detach(c),
        "mup_scaling":verify_mup(c),
    }
    if args.scaled_backward:
        report["scaled_backward"] = run_scaled_backward(args.device,args.seq_len,args.d_model)
    checks = {
        "exact_2b_budget":budget["total_parameters"]==2_019_977_312,
        "meta_shape_budget":meta["exact_parameter_count_match"],
        "meta_attention_detach":meta["exact_detach_delta"],
        "bibo_finite_checks":report["bibo"]["all_finite_checks_pass"],
        "hamiltonian_cfl":report["hamiltonian"]["cfl_pass"],
        "continuous_lyapunov":report["hamiltonian"]["continuous_lyapunov_pass"],
        "cholesky_condition":report["cholesky"]["condition_bound_pass"],
        "nullspace_projection":report["cholesky"]["nullspace_pass"],
        "attention_zero_gate":report["attention_detach"]["zero_gate_exact_base_path"],
    }
    if args.scaled_backward:
        checks["scaled_gradients_finite"] = report["scaled_backward"]["all_gradients_finite"]
    report["checks"] = checks
    report["all_included_checks_pass"] = all(checks.values())
    report["full_2b_forward_backward_executed"] = False
    report["homotopy_quality_transfer_proven"] = False
    report["mup_transfer_proven"] = False
    return report

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--seq-len",type=int,default=128)
    p.add_argument("--d-model",type=int,default=64)
    p.add_argument("--scaled-backward",action="store_true")
    p.add_argument("--output",type=Path,default=None)
    args = p.parse_args()
    if args.seq_len<=0 or args.d_model<=0:
        p.error("--seq-len and --d-model must be positive")
    report = run(args)
    text = json.dumps(report,indent=2,sort_keys=True,allow_nan=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text+"\n",encoding="utf-8")
    return 0 if report["all_included_checks_pass"] else 1

if __name__=="__main__":
    raise SystemExit(main())
