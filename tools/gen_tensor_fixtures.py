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

# ---------------- Chunk B: RoPE ----------------

# precompute_rope_cos_sin (fp64 reference): positions [0,1,2,91,92,322], head_dim 8, base 10000
pos_rope = torch.tensor([0, 1, 2, 91, 92, 322], dtype=torch.float64)
hd = 8
half_hd = hd // 2
inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half_hd, dtype=torch.float64) / half_hd))
freqs = pos_rope[:, None] * inv_freq[None, :]
cos_t = torch.cat([freqs.cos(), freqs.cos()], dim=-1)
sin_t = torch.cat([freqs.sin(), freqs.sin()], dim=-1)
out.append(section("RopeTables positions[0,1,2,91,92,322] headDim8 base10000",
    f"double[] expectedCos = {{ {dlit(cos_t)} }};  // [6,8] row-major",
    f"double[] expectedSin = {{ {dlit(sin_t)} }};  // [6,8]"))

# apply_rotary_emb: x (2,8) seeded; row 0 uses table row 0 (pos 0), row 1 uses row 3 (pos 91)
gr = torch.Generator().manual_seed(23)
xr = torch.randn(2, 8, generator=gr, dtype=torch.float64).round(decimals=4)
x1, x2 = xr[..., :half_hd], xr[..., half_hd:]
rot = torch.cat([-x2, x1], dim=-1)
sel_cos = cos_t[[0, 3], :]
sel_sin = sin_t[[0, 3], :]
rotated = xr * sel_cos + rot * sel_sin
out.append(section("RopeApply 2x8 (table rows 0 and 3)",
    f"float[] x = {{ {flit(xr)} }};  // [2,8]",
    f"double[] expected = {{ {dlit(rotated.flatten())} }};"))

# ---------------- Chunk B: Convolutions ----------------

# Phi Conv1d same-length k=3 pad=1 with inC=outC=4, plus the (1-r)*h + r*conv(h) blend
gc = torch.Generator().manual_seed(31)
w_same = torch.randn(4, 4, 3, generator=gc, dtype=torch.float64).round(decimals=4)
b_same = torch.randn(4, generator=gc, dtype=torch.float64).round(decimals=4)
conv_same = torch.nn.Conv1d(4, 4, 3, padding=1)
conv_same.weight.data = w_same
conv_same.bias.data = b_same
x_same = torch.randn(1, 4, 7, generator=gc, dtype=torch.float64).round(decimals=4)
y_same = conv_same(x_same)  # (1,4,7)
r_phi = 0.5
y_blend = x_same * (1 - r_phi) + y_same * r_phi
out.append(section("Conv1dSame k3 4ch L7 + Phi blend r=0.5",
    f"float[] w = {{ {flit(w_same)} }};  // [4,4,3] = (outC,inC,k)",
    f"float[] b = {{ {flit(b_same)} }};",
    f"float[] x = {{ {flit(x_same[0].T)} }};  // (L=7, C=4) packed",
    f"double[] expectedConv = {{ {dlit(y_same[0].T.flatten())} }};  // [7,4]",
    f"double[] expectedBlend = {{ {dlit(y_blend[0].T.flatten())} }};  // [7,4]"))

# Strided conv k=8 s=8: (1,3,24) -> (1,4,3)  (learned down pattern)
gs = torch.Generator().manual_seed(37)
w_str = torch.randn(4, 3, 8, generator=gs, dtype=torch.float64).round(decimals=4)
b_str = torch.randn(4, generator=gs, dtype=torch.float64).round(decimals=4)
conv_str = torch.nn.Conv1d(3, 4, 8, stride=8)
conv_str.weight.data = w_str
conv_str.bias.data = b_str
x_str = torch.randn(1, 3, 24, generator=gs, dtype=torch.float64).round(decimals=4)
y_str = conv_str(x_str)
out.append(section("Conv1dStrided k8 s8 (1,3,24)->(1,4,3)",
    f"float[] w = {{ {flit(w_str)} }};  // [4,3,8] (outC,inC,k)",
    f"float[] b = {{ {flit(b_str)} }};",
    f"float[] x = {{ {flit(x_str[0].T)} }};  // (24,3)",
    f"double[] expected = {{ {dlit(y_str[0].T.flatten())} }};  // [3,4]"))

# Transposed strided conv k=8 s=8: (1,3,3) -> (1,4,24)  (learned up pattern)
gt = torch.Generator().manual_seed(41)
w_tr = torch.randn(3, 4, 8, generator=gt, dtype=torch.float64).round(decimals=4)
b_tr = torch.randn(4, generator=gt, dtype=torch.float64).round(decimals=4)
conv_tr = torch.nn.ConvTranspose1d(3, 4, 8, stride=8)
conv_tr.weight.data = w_tr
conv_tr.bias.data = b_tr
x_tr = torch.randn(1, 3, 3, generator=gt, dtype=torch.float64).round(decimals=4)
y_tr = conv_tr(x_tr)
out.append(section("ConvTranspose1dStrided k8 s8 (1,3,3)->(1,4,24)",
    f"float[] w = {{ {flit(w_tr)} }};  // [3,4,8] = (inC,outC,k)",
    f"float[] b = {{ {flit(b_tr)} }};",
    f"float[] x = {{ {flit(x_tr[0].T)} }};  // (3,3)",
    f"double[] expected = {{ {dlit(y_tr[0].T.flatten())} }};  // [24,4]"))

# ---------------- Chunk B: Attention composition ----------------
# Full per-block attention math at toy scale: c_attn -> split q/k/v -> qk RMSNorm ->
# RoPE -> block-diagonal masked SDPA (default scale 1/sqrt(head_dim)) -> c_proj.

ga = torch.Generator().manual_seed(43)
T_att, C_att, H_att, HD_att = 6, 8, 2, 4
w_ca = torch.randn(3 * C_att, C_att, generator=ga, dtype=torch.float64).round(decimals=4)
b_ca = torch.randn(3 * C_att, generator=ga, dtype=torch.float64).round(decimals=4)
w_cp = torch.randn(C_att, C_att, generator=ga, dtype=torch.float64).round(decimals=4)
b_cp = torch.randn(C_att, generator=ga, dtype=torch.float64).round(decimals=4)
q_n = 1 + 0.25 * torch.randn(HD_att, generator=ga, dtype=torch.float64).round(decimals=4)
k_n = 1 + 0.25 * torch.randn(HD_att, generator=ga, dtype=torch.float64).round(decimals=4)
x_att = torch.randn(1, T_att, C_att, generator=ga, dtype=torch.float64).round(decimals=4)

qkv_att = torch.nn.functional.linear(x_att[0], w_ca, b_ca)  # (T, 24)
q_att = qkv_att[:, :C_att].reshape(T_att, H_att, HD_att).transpose(0, 1)  # (H,T,HD)
k_att = qkv_att[:, C_att:2 * C_att].reshape(T_att, H_att, HD_att).transpose(0, 1)
v_att = qkv_att[:, 2 * C_att:].reshape(T_att, H_att, HD_att).transpose(0, 1)

def _rms(x_, w_, eps=1e-6):
    return x_ * torch.rsqrt(x_.pow(2).mean(-1, keepdim=True) + eps) * w_

q_att = _rms(q_att, q_n)
k_att = _rms(k_att, k_n)

pos_att = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.float64)
invf_att = 1.0 / (10000.0 ** (torch.arange(0, HD_att // 2, dtype=torch.float64) / (HD_att // 2)))
fr_att = pos_att[:, None] * invf_att[None, :]
cos_att = torch.cat([fr_att.cos(), fr_att.cos()], dim=-1)  # (6,4)
sin_att = torch.cat([fr_att.sin(), fr_att.sin()], dim=-1)

def _rope(x_, cos_, sin_):
    h_ = x_.shape[-1] // 2
    x1_, x2_ = x_[..., :h_], x_[..., h_:]
    rot_ = torch.cat([-x2_, x1_], dim=-1)
    return x_ * cos_ + rot_ * sin_

q_att = _rope(q_att, cos_att, sin_att)
k_att = _rope(k_att, cos_att, sin_att)

mask_att = torch.full((T_att, T_att), float("-inf"), dtype=torch.float64)
for b0 in range(0, T_att, 3):
    mask_att[b0:b0 + 3, b0:b0 + 3] = 0.0

outs_att = [torch.nn.functional.scaled_dot_product_attention(
    q_att[h], k_att[h], v_att[h], attn_mask=mask_att) for h in range(H_att)]
y_att = torch.stack(outs_att, dim=0).transpose(0, 1).reshape(T_att, C_att)  # (H,T,HD) -> (T,H,HD) -> (T,C)
y_proj = torch.nn.functional.linear(y_att, w_cp, b_cp)

out.append(section("Attention composition T6 C8 H2 HD4 block-diagonal",
    f"float[] wCa = {{ {flit(w_ca)} }};  // [24,8] c_attn (out,in)",
    f"float[] bCa = {{ {flit(b_ca)} }};",
    f"float[] wCp = {{ {flit(w_cp)} }};  // [8,8] c_proj",
    f"float[] bCp = {{ {flit(b_cp)} }};",
    f"float[] qn = {{ {flit(q_n)} }};  // [4] RMSNorm weight",
    f"float[] kn = {{ {flit(k_n)} }};",
    f"float[] x = {{ {flit(x_att[0])} }};  // [6,8]",
    f"double[] expected = {{ {dlit(y_proj.flatten())} }};  // [6,8] = 48 values"))

print("\n".join(out))