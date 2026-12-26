"""Generate C# tensor-kernel test fixtures from torch reference ops (dev-time only).

Expected values for the managed-backend kernel tests are computed with torch on CPU
in float64, then printed as paste-ready C# literals. The managed backend itself never
depends on torch or any Python — this script is a one-shot fixture source kept in
tools/ for reproducibility.

Usage:
    ~/.hermes/venvs/ncm/bin/python tools/gen_tensor_fixtures.py
"""

import math

import torch

torch.set_num_threads(1)
F64 = torch.float64


def flit(t: torch.Tensor) -> str:
    """float[] literal for fp32-side inputs."""
    return ", ".join(f"{v:.9g}f" for v in t.flatten().tolist())


def dlit(t: torch.Tensor) -> str:
    """double[] literal for fp64 expected outputs."""
    return ", ".join(f"{v:.12g}" for v in t.flatten().tolist())


def ilit(values) -> str:
    return ", ".join(str(int(v)) for v in values)


def section(title: str, *lines: str) -> str:
    return f"// ===== {title} =====\n" + "\n".join(lines) + "\n"


out: list[str] = []

# ---------------- DenseOps ----------------

# Linear: x (2,3) @ w (4,3)^T + b (4) -> y (2,4)   (torch nn.Linear layout)
x = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=F64)
w = torch.tensor([[0.7, -0.3, 0.2], [0.1, 0.9, -0.4],
                 [-0.5, 0.6, 0.3], [0.2, 0.2, 0.8]], dtype=F64)
b = torch.tensor([0.05, -0.15, 0.25, -0.35], dtype=F64)
y = torch.nn.functional.linear(x, w, b)
out.append(section("Linear 2x3 @ 4x3T + b4",
    f"float[] x = {{ {flit(x)} }};  // [2,3]",
    f"float[] w = {{ {flit(w)} }};  // [4,3] = (out,in), torch Linear layout",
    f"float[] b = {{ {flit(b)} }};  // [4]",
    f"double[] expected = {{ {dlit(y)} }};  // [2,4]"))

# Linear without bias: (2,3) @ (3,3)^T -> (2,3)
w3 = torch.tensor([[0.2, -0.4, 0.6], [0.3, 0.1, -0.2], [-0.5, 0.4, 0.1]], dtype=F64)
y3 = torch.nn.functional.linear(x, w3)
out.append(section("LinearNoBias 2x3 @ 3x3T",
    f"float[] x3 = {{ {flit(x)} }};  // [2,3]",
    f"float[] w3 = {{ {flit(w3)} }};  // [3,3]",
    f"double[] expected = {{ {dlit(y3)} }};  // [2,3]"))

# MatMul (a @ b): (2,3) @ (3,2) -> (2,2)
bmat = torch.tensor([[0.7, 0.1], [-0.3, 0.9], [0.2, 0.4]], dtype=F64)
cm = x @ bmat
out.append(section("MatMul 2x3 @ 3x2",
    f"float[] a = {{ {flit(x)} }};  // [2,3]",
    f"float[] bm = {{ {flit(bmat)} }};  // [3,2] row-major",
    f"double[] expected = {{ {dlit(cm)} }};  // [2,2]"))

# MatMulTransposedB: a (3,4) @ bRows (5,4)^T -> (3,5)
ga = torch.Generator().manual_seed(11)
a54 = torch.randn(3, 4, generator=ga, dtype=F64).round(decimals=3)
b54 = torch.randn(5, 4, generator=ga, dtype=F64).round(decimals=3)
c54 = a54 @ b54.T
out.append(section("MatMulTransposedB 3x4 @ 5x4T",
    f"float[] a34 = {{ {flit(a54)} }};  // [3,4]",
    f"float[] b54 = {{ {flit(b54)} }};  // [5,4] rows",
    f"double[] expected = {{ {dlit(c54)} }};  // [3,5]"))

# Seeded realistic GEMM: (8,16) @ (16,4)
ga2 = torch.Generator().manual_seed(7)
a816 = torch.randn(8, 16, generator=ga2, dtype=F64)
b164 = torch.randn(16, 4, generator=ga2, dtype=F64)
c816 = a816 @ b164
out.append(section("MatMul 8x16 @ 16x4 (seed 7)",
    f"float[] a816 = {{ {flit(a816)} }};  // [8,16]",
    f"float[] b164 = {{ {flit(b164)} }};  // [16,4]",
    f"double[] expected = {{ {dlit(c816)} }};  // [8,4]"))

# Embedding gather: table (5,3), ids [2,0,4,2,1]
li = torch.arange(5, dtype=F64)[:, None]
lj = torch.arange(3, dtype=F64)[None, :]
table = ((li * 5 + lj * 3) % 7) / 5.0 - 0.6
ids = [2, 0, 4, 2, 1]
gathered = table[torch.tensor(ids)]
out.append(section("Embedding 5x3 table",
    f"float[] table = {{ {flit(table)} }};  // [5,3]",
    f"int[] ids = {{ {ilit(ids)} }};",
    f"double[] expected = {{ {dlit(gathered.flatten())} }};  // [5,3] gathered"))

# ArgMax (no ties)
am = torch.tensor([[0.1, 0.9, 0.3, 0.2], [5.0, 1.0, -1.0, 2.0], [-2.0, -3.0, -4.0, -5.0]], dtype=F64)
amx = am.argmax(dim=-1)
out.append(section("ArgMax 3x4",
    f"float[] rows = {{ {flit(am)} }};  // [3,4]",
    f"int[] expected = {{ {ilit(amx)} }};"))

# ---------------- NormOps ----------------

nx = torch.tensor([[1.0, 2.0, 3.0, 4.0], [-1.0, 0.5, 2.0, -0.5]], dtype=F64)
nw = torch.tensor([1.1, 0.9, 1.05, 0.95], dtype=F64)
nb = torch.tensor([0.1, -0.2, 0.05, 0.3], dtype=F64)

ln_affine = torch.nn.functional.layer_norm(nx, (4,), nw, nb, eps=1e-5)
out.append(section("LayerNorm affine 2x4 (eps 1e-5)",
    f"float[] x = {{ {flit(nx)} }};  // [2,4]",
    f"float[] w = {{ {flit(nw)} }};",
    f"float[] b = {{ {flit(nb)} }};",
    f"double[] expected = {{ {dlit(ln_affine)} }};"))

ln_plain = torch.nn.functional.layer_norm(nx, (4,), None, None, eps=1e-6)
out.append(section("LayerNorm plain 2x4 (eps 1e-6)",
    f"double[] expected = {{ {dlit(ln_plain)} }};"))

rms_w = torch.nn.functional.rms_norm(nx, (4,), nw, eps=1e-6)
out.append(section("RmsNorm weighted 2x4 (eps 1e-6)",
    f"float[] x = {{ {flit(nx)} }};",
    f"float[] w = {{ {flit(nw)} }};",
    f"double[] expected = {{ {dlit(rms_w)} }};"))

rms_p = torch.nn.functional.rms_norm(nx, (4,), None, eps=1e-5)
out.append(section("RmsNorm plain 2x4 (eps 1e-5)",
    f"double[] expected = {{ {dlit(rms_p)} }};"))

# ---------------- ActivationOps ----------------

sx = torch.tensor([[0.1, 0.9, 0.3, 0.9, 0.2], [-2.0, 1.0, 0.5, -1.0, 3.0]], dtype=F64)
sm = torch.nn.functional.softmax(sx, dim=-1)
out.append(section("Softmax 2x5",
    f"float[] x = {{ {flit(sx)} }};  // [2,5]",
    f"double[] expected = {{ {dlit(sm.flatten())} }};"))

xs = torch.tensor([-3.0, -1.5, -0.5, -0.1, 0.05, 0.1, 0.5, 1.5, 3.0, 5.0], dtype=F64)
gl = torch.nn.functional.gelu(xs)  # default: exact (erf-based)
out.append(section("Gelu exact 10 values",
    f"float[] x = {{ {flit(xs)} }};",
    f"double[] expected = {{ {dlit(gl)} }};"))

erf_xs = [-0.3, 0.3, -1.0, 1.0, -2.5, 2.5]
out.append(section("Erf 6 values (math.erf)",
    f"float[] x = {{ {', '.join(f'{v}f' for v in erf_xs)} }};",
    f"double[] expected = {{ {', '.join(f'{math.erf(v):.12g}' for v in erf_xs)} }};"))

# ---------------- ResampleOps ----------------

# Linear 3 -> 7, D=2 (upsample, align_corners=False)
xi = torch.tensor([[0.2, -0.4], [1.3, 0.7], [-0.9, 2.1]], dtype=F64)
up = torch.nn.functional.interpolate(xi.T.unsqueeze(0), size=7, mode="linear").squeeze(0).T
out.append(section("InterpLinear 3->7 D2",
    f"float[] x = {{ {flit(xi)} }};  // [3,2] = (len, channels)",
    f"double[] expected = {{ {dlit(up.flatten())} }};  // [7,2]"))

# Pattern input for the real 89-length cases: x[l,d] = ((l*13 + d*7) % 23)/10 - 1
ll = torch.arange(89, dtype=F64)[:, None]
dd = torch.arange(4, dtype=F64)[None, :]
x89 = ((ll * 13 + dd * 7) % 23) / 10.0 - 1.0
out.append(section("InterpLinear 89->2 D4 (pattern input)",
    f"double[] expected = {{ {dlit(torch.nn.functional.interpolate(x89.T.unsqueeze(0), size=2, mode='linear').squeeze(0).T.flatten())} }};  // [2,4]"))

area892 = torch.nn.functional.interpolate(x89.T.unsqueeze(0), size=2, mode="area").squeeze(0).T
out.append(section("InterpArea 89->2 D4 (pattern input)",
    f"double[] expected = {{ {dlit(area892.flatten())} }};  // [2,4]"))

# Area uses adaptive bins (possibly overlapping for non-integer ratios): 5 -> 2, D=3
x53 = torch.tensor([[0.3, -0.2, 1.1], [0.7, 0.4, -0.6], [-1.2, 0.9, 0.2],
                    [0.5, 0.5, 0.5], [-0.4, 1.3, 0.8]], dtype=F64)
area52 = torch.nn.functional.interpolate(x53.T.unsqueeze(0), size=2, mode="area").squeeze(0).T
out.append(section("InterpArea 5->2 D3",
    f"float[] x = {{ {flit(x53)} }};  // [5,3]",
    f"double[] expected = {{ {dlit(area52.flatten())} }};  // [2,3]"))

# Area 89 -> 1 (global average), D=2
x892 = ((torch.arange(89, dtype=F64)[:, None] * 3 + torch.arange(2, dtype=F64)[None, :] * 5) % 11) / 5.0 - 1.0
area891 = torch.nn.functional.interpolate(x892.T.unsqueeze(0), size=1, mode="area").squeeze(0).T
out.append(section("InterpArea 89->1 D2 (pattern input)",
    f"double[] expected = {{ {dlit(area891.flatten())} }};  // [1,2]"))

# Area 4 -> 2, D=3 (integer ratio)
x43 = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [-0.7, 0.8, -0.9], [1.0, -1.0, 0.5]], dtype=F64)
area42 = torch.nn.functional.interpolate(x43.T.unsqueeze(0), size=2, mode="area").squeeze(0).T
out.append(section("InterpArea 4->2 D3",
    f"float[] x = {{ {flit(x43)} }};  // [4,3]",
    f"double[] expected = {{ {dlit(area42.flatten())} }};  // [2,3]"))

print("\n".join(out))