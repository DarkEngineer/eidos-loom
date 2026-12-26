"""Dump reference generation fixtures for the managed C# backend (dev-time only).

Reproduces the repo's generation flow for one checkpoint (sudoku-easy): greedy
argmax sampling driven by the eval config (soft decisions when the config
enables them), no CFG, stateless per-level decode (use_kv_cache=False), fp32 CPU.
Calls the REAL NextConceptTransformer.generate() and hooks internals to capture
per-level logits, codes, transformer inputs and cumulative latents. Cross-checks
that the KV-cache path produces identical codes, and reports how far hard
codebook lookups would diverge from the config's soft decisions.

The reference repo (HazyResearch/ncm) and the torch venv are dev-time tools only;
the EidosLoom runtime never imports any of this.

Usage:
  python tools/dump_reference.py --ref <ncm-ref-repo> --weights <dir-with-pt-files> \
      --puzzles <puzzles.pickle> --out <fixtures-dir> \
      [--config <eval-config.yaml>] [--samples 1] [--seed 3]

Outputs (out-dir):
  reference_meta.json        config echo + prompt + prefix ids            (commit)
  reference_logits.json      per-level generator logits                   (commit)
  reference_codes.json       per-level greedy codes                       (commit)
  reference_tokens.json      final token ids                              (commit)
  reference_grid.txt         final decoded grid                           (commit)
  reference_trajectory.json  per-level decoded ids + text                 (commit)
  reference_zhats.bin        [K,L,D] f32 LE cumulative latents            (local)
  reference_x.bin            per-level pre-wte transformer inputs         (local)
"""

import argparse
import hashlib
import json
import pickle
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fmt(value: float) -> str:
    return f"{value:.7g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True, help="path to the HazyResearch/ncm checkout")
    parser.add_argument("--weights", required=True, help="directory with tokenizer.pt/generator.pt")
    parser.add_argument("--puzzles", required=True, help="puzzles.pickle from the ncm-datasets repo")
    parser.add_argument("--out", required=True, help="fixtures output directory")
    parser.add_argument("--config", default=None, help="eval config yaml (default: <weights>/config.yaml)")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()

    ref = Path(args.ref).resolve()
    weights = Path(args.weights).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    config_path = Path(args.config).resolve() if args.config else weights / "config.yaml"
    sys.path.insert(0, str(ref))

    torch.set_num_threads(1)  # deterministic single-thread reductions for stable fixtures

    # --- Runtime (mirrors the generation CLI: Generator with fp32/no-speedup options) ---
    from utils.generation import Generator

    model_config = OmegaConf.load(config_path)
    options = SimpleNamespace(precision="fp32", kv_cache=False, compile=False,
                              resize_matmul=False, cuda_graphs=False)
    runtime = Generator(model_config, weights, options, trajectory=True)
    runtime.model.eval()

    vq = runtime.model.vqvae_local[0].vq
    levels = [int(x) for x in vq.levels]
    print(f"config: {config_path}")
    print(f"levels: {levels} (sum={sum(levels)})")

    # --- Input selection (mirrors load_inputs + generate_samples prefix building) ---
    # Security note: puzzles.pickle is deserialized with pickle. This is acceptable
    # here because the file comes from the official HazyResearch/ncm-datasets repo —
    # the same trusted source as the model weights and reference code this tool
    # already imports and executes — and the script is a dev-time-only fixture
    # generator that never runs inside the EidosLoom runtime.
    with Path(args.puzzles).open("rb") as stream:
        puzzles = pickle.load(stream)
    assert isinstance(puzzles, list) and all(isinstance(p, (str, list)) for p in puzzles), \
        "unexpected puzzles.pickle structure (expected list[str] or list[list[int]])"
    indices = random.Random(args.seed).sample(range(len(puzzles)), args.samples)
    item = puzzles[indices[0]]
    # generate_samples: strings go through pre_tokenizer.encode; items that are
    # already token-id lists (the published sudoku pickle) are used as-is.
    pre_ids = runtime.tokenizer.pre_tokenizer.encode(item) if isinstance(item, str) else list(item)
    prefix_len = int(model_config.model.prefix_len)
    assert len(pre_ids) >= prefix_len, (
        f"encoded prompt ({len(pre_ids)}) shorter than prefix_len ({prefix_len}); "
        "the reference pads with pad_token_id which is None for sudoku")
    prefix_ids = pre_ids[:prefix_len]
    prefix = torch.tensor([prefix_ids], dtype=torch.long)
    print(f"prompt: {item!r}")
    print(f"prefix ids ({len(prefix_ids)}): {prefix_ids}")

    # --- Hooks: capture per-level logits (lm_heads), x and z_hat (vq input builder) ---
    head_logits: dict[int, torch.Tensor] = {}

    def make_hook(index: int):
        def hook(module, inputs, output):
            head_logits[index] = output.detach().clone()
        return hook

    handles = [module.register_forward_hook(make_hook(i))
               for i, module in enumerate(runtime.model.lm_heads)]

    captures: dict[str, list] = {"x": [], "zhats": []}
    original_next = vq.get_next_autoregressive_input

    def wrapped_next(level, z, q):
        z_out, x_out = original_next(level, z, q)
        captures["x"].append((int(level), x_out.detach().clone()))
        captures["zhats"].append((int(level), z_out.detach().clone()))
        return z_out, x_out

    vq.get_next_autoregressive_input = wrapped_next

    # Primary sampling: exactly what Generator built from the eval config
    # (sudoku-easy on repo main: greedy temperature 0 + soft decisions at 4.0).
    sampling = dict(runtime.sampling)
    assert sampling["return_latent"] and sampling["return_trajectory"], \
        "Generator must be constructed with trajectory=True"
    print(f"sampling: { {k: v for k, v in sampling.items()} }")

    def run(overrides: dict):
        kwargs = {**sampling, **overrides}
        head_logits.clear()
        captures["x"].clear()
        captures["zhats"].clear()
        with torch.inference_mode():
            codes_out, latent_out = runtime.model.generate(None, prefix, **kwargs)
        return (codes_out, latent_out, dict(head_logits),
                list(captures["x"]), list(captures["zhats"]))

    codes, latent, logits_by_head, x_caps, zhat_caps = run({})
    codes_kv, latent_kv, _, _, _ = run({"use_kv_cache": True})
    assert torch.equal(codes, codes_kv), "stateless and KV-cache paths disagree on codes"
    max_latent_delta = (latent.float() - latent_kv.float()).abs().max().item()
    print(f"KV-cache cross-check: codes identical; max |latent delta| = {max_latent_delta:.3e}")

    # Hard-decision divergence (informational): what would hard codebook
    # lookups produce instead of the config's soft expectations?
    codes_hard, _, _, _, _ = run({"soft_decisions": False})
    hard_diff = int((codes_hard != codes).sum())
    print(f"hard-vs-soft codes: {hard_diff}/{codes.numel()} positions differ")

    # latent: [B, K, L, D] stacked trajectory; captured zhats must match it.
    B, K, L, D = latent.shape
    assert K == len(levels), f"trajectory length {K} != number of levels {len(levels)}"
    for k, (level, z) in enumerate(zhat_caps):
        delta = (z - latent[:, k].float()).abs().max().item()
        assert delta < 1e-6, f"captured z_hat[{k}] diverges from trajectory ({delta})"

    # --- Codes: split the flat code output by level lengths ---
    flat_codes = codes[0].tolist()
    assert len(flat_codes) == sum(levels), f"flat codes {len(flat_codes)} != sum(levels) {sum(levels)}"
    codes_per_level, offset = [], 0
    for length in levels:
        codes_per_level.append(flat_codes[offset:offset + length])
        offset += length

    # --- Logits: head call order == generation order (level 0 query, then heads 1..11) ---
    per_level_logits = []
    for head in range(len(levels)):
        tensor = logits_by_head[head]
        assert tensor.shape[1] == levels[head], f"head {head} logits length {tensor.shape[1]} != {levels[head]}"
        per_level_logits.append([[ _fmt(v) for v in row] for row in tensor[0].tolist()])

    # --- Final tokens + grid (mirrors Generator._generate / decode) ---
    final_latent = latent[:, -1]
    with torch.inference_mode():
        decode_logits = runtime.decoder(final_latent)
        tokens = decode_logits.argmax(dim=-1)[0].tolist()
        grid = runtime.decode(tokens)
        trajectory = []
        for level, length in enumerate(vq.levels):
            if level == len(vq.levels) - 1:
                trajectory.append({"level": level + 1, "codes": int(length),
                                   "raw_ids": tokens, "text": grid})
                break
            ids = runtime.decoder(latent[:, level]).argmax(dim=-1)[0].tolist()
            trajectory.append({"level": level + 1, "codes": int(length),
                               "raw_ids": ids, "text": runtime.decode(ids)})

    print(f"final grid:\n{grid}")
    for entry in trajectory[:3]:
        print(f"  level {entry['level']} (codes={entry['codes']}): {entry['text']!r}")

    # --- Write fixtures ---
    def write_json(name: str, payload) -> None:
        (out / name).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")

    write_json("reference_logits.json", {"levels": levels, "logits": per_level_logits})
    write_json("reference_codes.json", {"levels": levels, "codes": codes_per_level, "flat": flat_codes})
    write_json("reference_tokens.json", {"tokens": tokens})
    write_json("reference_trajectory.json", trajectory)
    (out / "reference_grid.txt").write_text(grid + "\n", encoding="utf-8")

    # Local-only binary fixtures (raw f32 LE; gitignored).
    zhats_path = out / "reference_zhats.bin"
    with zhats_path.open("wb") as stream:
        for k in range(K):
            stream.write(latent[:, k].float().contiguous().numpy().tobytes(order="C"))
    x_path = out / "reference_x.bin"
    x_shapes = []
    with x_path.open("wb") as stream:
        for level, x in x_caps:
            x_np = x.float().contiguous().numpy()
            x_shapes.append({"level": level, "shape": list(x_np.shape)})
            stream.write(x_np.tobytes(order="C"))

    write_json("reference_meta.json", {
        "source": {
            "config": str(config_path),
            "reference_repo": str(ref),
            "weights": str(weights),
            "puzzles": args.puzzles,
            "torch": torch.__version__,
            "device": "cpu",
            "dtype": "float32",
            "threads": 1,
        },
        "selection": {"seed": args.seed, "samples": args.samples, "dataset_indices": indices},
        "prompt": item if isinstance(item, str) else {"token_ids": item},
        "prefix_ids": prefix_ids,
        "prefix_len": prefix_len,
        "levels": levels,
        "embed_dim": D,
        "context_length": L,
        "sampling": sampling,
        "kv_cache_codes_identical": True,
        "kv_cache_max_latent_delta": max_latent_delta,
        "hard_vs_soft_code_diff": hard_diff,
        "x_shapes": x_shapes,
        "zhats_sha256": _sha256(zhats_path),
        "x_sha256": _sha256(x_path),
    })

    for handle in handles:
        handle.remove()

    total = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
    print(f"wrote fixtures to {out} ({total / 1e6:.2f} MB total)")


if __name__ == "__main__":
    main()