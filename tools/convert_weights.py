"""Convert torch .pt checkpoints to flat safetensors-style files (dev-time only).

The EidosLoom managed backend must run with zero external runtime dependencies,
so weights are converted ONCE here into the standard safetensors layout
([u64 header length][JSON header][raw little-endian tensor blob]) and read by a
~60-line pure-BCL C# reader at runtime. This script is a repo tool, never a
runtime requirement.

Usage:
    python tools/convert_weights.py <weights-dir> [out-dir]

Reads  <weights-dir>/tokenizer.pt and <weights-dir>/generator.pt
Writes <out-dir>/tokenizer.safetensors and <out-dir>/generator.safetensors
(default out-dir = weights-dir)

Training-only buffers (EMA codebook state, hit counters, k-means scratch) are
skipped — the inference path does not need them.
"""

import json
import struct
import sys
from pathlib import Path

import torch

_DTYPE_CODES = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.int64: "I64",
    torch.int32: "I32",
}

# Substrings marking tensors that only matter for training/EMA bookkeeping.
_SKIP_HINTS = ("ema_", "codebook_hit", "_km_", "_fd_step")


def _flatten(prefix: str, obj, out: dict[str, torch.Tensor]) -> None:
    if isinstance(obj, torch.Tensor):
        out[prefix] = obj
    elif isinstance(obj, dict):
        for key, value in obj.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            _flatten(name, value, out)
    else:
        raise TypeError(f"unsupported leaf type {type(obj)!r} at {prefix!r}")


def _state_dict(checkpoint) -> dict[str, torch.Tensor]:
    # generator.pt wraps the model under 'model'; tokenizer.pt may or may not.
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        inner = checkpoint["model"]
        if isinstance(inner, dict):
            checkpoint = inner
    flat: dict[str, torch.Tensor] = {}
    _flatten("", checkpoint, flat)
    return flat


def convert(pt_path: Path, out_path: Path) -> int:
    checkpoint = torch.load(pt_path, map_location="cpu", weights_only=True)
    flat = _state_dict(checkpoint)

    header: dict[str, dict] = {}
    blob = bytearray()
    kept = skipped = 0
    for name, tensor in flat.items():
        if any(hint in name for hint in _SKIP_HINTS):
            skipped += 1
            continue
        if tensor.dtype not in _DTYPE_CODES:
            raise ValueError(f"{pt_path.name}: unsupported dtype {tensor.dtype} for {name}")
        contiguous = tensor.detach().contiguous().to(torch.float32 if tensor.dtype.is_floating_point else tensor.dtype)
        raw = contiguous.numpy().tobytes(order="C")
        header[name] = {
            "dtype": _DTYPE_CODES[tensor.dtype],
            "shape": list(contiguous.shape),
            "data_offsets": [len(blob), len(blob) + len(raw)],
        }
        blob += raw
        kept += 1

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(header_bytes)))
        stream.write(header_bytes)
        stream.write(blob)

    size_mb = out_path.stat().st_size / 1e6
    print(f"{pt_path.name} -> {out_path.name}: {kept} tensors kept, {skipped} skipped, {size_mb:.1f} MB")
    return kept


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    weights_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else weights_dir
    total = 0
    for name in ("tokenizer", "generator"):
        pt = weights_dir / f"{name}.pt"
        if not pt.is_file():
            raise SystemExit(f"missing checkpoint: {pt}")
        total += convert(pt, out_dir / f"{name}.safetensors")
    print(f"total tensors: {total}")


if __name__ == "__main__":
    main()