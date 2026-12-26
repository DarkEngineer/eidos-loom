using EidosLoom.Backends.Managed.Tensors;

namespace EidosLoom.Model;

/// <summary>
/// Pure-managed transcription of the reference VQ-VAE decoder (HazyResearch/ncm
/// models/vae.py Decoder) for the sudoku-easy checkpoint: one middle_block
/// (LN -> attention -> residual, LN -> MLP -> residual), a weight-only final
/// LayerNorm, and a bias-free output Layer (256 -> 12). The decoder attention is
/// FULL bidirectional with qk RMSNorm and NO RoPE and NO mask — unlike the
/// generator's rope/mask composition. This checkpoint has compression_factor = 1
/// (no upsampling), no positional embedding and dec_layers = 1 (no extra blocks).
/// Thread-safe: read-only weights, per-call scratch.
/// </summary>
public sealed class NcmDecoder
{
    private const float NormEps = 1e-6f; // LayerNorm/RMSNorm eps (models/vae.py)

    private readonly int _c, _heads, _hd, _mlp, _vocab;
    private readonly float _attnScale;
    private readonly float[] _ln1w, _ln1b, _ln2w, _ln2b;
    private readonly float[] _cattnW, _cattnB, _qn, _kn, _cprojW, _cprojB;
    private readonly float[] _fcW, _fcB, _mpW, _mpB, _lnfw, _outW;

    public NcmDecoder(NcmWeights w)
    {
        _c = Shape0(w, "decoder.ln_f.weight");
        _hd = Shape0(w, "decoder.middle_block.attn.q_norm.weight");
        int cAttnOut = Shape0(w, "decoder.middle_block.attn.c_attn.weight");
        _heads = cAttnOut / (3 * _hd);
        if (_heads * _hd != _c)
        {
            throw new InvalidOperationException(
                $"decoder: c_attn out {cAttnOut} != 3 * heads * headDim ({3 * _heads * _hd})");
        }

        _mlp = Shape0(w, "decoder.middle_block.mlp.c_fc.weight");
        _vocab = Shape0(w, "decoder.output_layer.weight");
        _attnScale = 1f / MathF.Sqrt(_hd);

        RequireShape(w, "decoder.ln_f.weight", _c);
        RequireShape(w, "decoder.middle_block.ln_1.weight", _c);
        RequireShape(w, "decoder.middle_block.ln_1.bias", _c);
        RequireShape(w, "decoder.middle_block.ln_2.weight", _c);
        RequireShape(w, "decoder.middle_block.ln_2.bias", _c);
        RequireShape(w, "decoder.middle_block.attn.c_attn.weight", 3 * _c, _c);
        RequireShape(w, "decoder.middle_block.attn.c_attn.bias", 3 * _c);
        RequireShape(w, "decoder.middle_block.attn.c_proj.weight", _c, _c);
        RequireShape(w, "decoder.middle_block.attn.c_proj.bias", _c);
        RequireShape(w, "decoder.middle_block.attn.q_norm.weight", _hd);
        RequireShape(w, "decoder.middle_block.attn.k_norm.weight", _hd);
        RequireShape(w, "decoder.middle_block.mlp.c_fc.weight", _mlp, _c);
        RequireShape(w, "decoder.middle_block.mlp.c_fc.bias", _mlp);
        RequireShape(w, "decoder.middle_block.mlp.c_proj.weight", _c, _mlp);
        RequireShape(w, "decoder.middle_block.mlp.c_proj.bias", _c);
        RequireShape(w, "decoder.output_layer.weight", _vocab, _c);

        _ln1w = w.Arr("decoder.middle_block.ln_1.weight");
        _ln1b = w.Arr("decoder.middle_block.ln_1.bias");
        _ln2w = w.Arr("decoder.middle_block.ln_2.weight");
        _ln2b = w.Arr("decoder.middle_block.ln_2.bias");
        _cattnW = w.Arr("decoder.middle_block.attn.c_attn.weight");
        _cattnB = w.Arr("decoder.middle_block.attn.c_attn.bias");
        _qn = w.Arr("decoder.middle_block.attn.q_norm.weight");
        _kn = w.Arr("decoder.middle_block.attn.k_norm.weight");
        _cprojW = w.Arr("decoder.middle_block.attn.c_proj.weight");
        _cprojB = w.Arr("decoder.middle_block.attn.c_proj.bias");
        _fcW = w.Arr("decoder.middle_block.mlp.c_fc.weight");
        _fcB = w.Arr("decoder.middle_block.mlp.c_fc.bias");
        _mpW = w.Arr("decoder.middle_block.mlp.c_proj.weight");
        _mpB = w.Arr("decoder.middle_block.mlp.c_proj.bias");
        _lnfw = w.Arr("decoder.ln_f.weight");
        _outW = w.Arr("decoder.output_layer.weight");
    }

    /// <summary>
    /// Decoder logits (len × vocab) for one latent of len × C rows — the
    /// reference decoder(final_latent) call; greedy argmax is applied by
    /// DecodeTokens (the reference pick_tokens degenerates to plain argmax for
    /// this checkpoint: frequency_penalty 0, no adjacency penalty).
    /// </summary>
    public float[] Logits(ReadOnlySpan<float> latent)
    {
        if (latent.Length % _c != 0)
        {
            throw new ArgumentException($"latent length {latent.Length} not divisible by width {_c}", nameof(latent));
        }

        int len = latent.Length / _c;
        float[] h = new float[latent.Length];
        latent.CopyTo(h); // x = z (no upsampling, no positional embedding for this checkpoint)
        float[] ln = new float[latent.Length];
        float[] qkv = new float[len * 3 * _c];
        float[] attn = new float[latent.Length];
        float[] proj = new float[latent.Length];
        float[] scores = new float[len * len];
        float[] probs = new float[len * len];
        float[] fc = new float[len * _mlp];
        float[] geluOut = new float[len * _mlp];
        float[] qh = new float[len * _hd];
        float[] kh = new float[len * _hd];
        float[] vh = new float[len * _hd];
        float[] qn = new float[len * _hd];
        float[] kn = new float[len * _hd];
        float[] vOut = new float[len * _hd];

        // ---- middle_block: attention sub-layer (LN -> attention -> residual) ----
        NormOps.LayerNorm(h, ln, len, _c, _ln1w, _ln1b, NormEps);
        DenseOps.Linear(ln, len, _c, _cattnW, 3 * _c, _cattnB, qkv);
        for (int head = 0; head < _heads; head++)
        {
            int qOff = head * _hd;
            int kOff = _c + head * _hd;
            int vOff = 2 * _c + head * _hd;
            for (int r = 0; r < len; r++)
            {
                int src = r * 3 * _c;
                qkv.AsSpan(src + qOff, _hd).CopyTo(qh.AsSpan(r * _hd, _hd));
                qkv.AsSpan(src + kOff, _hd).CopyTo(kh.AsSpan(r * _hd, _hd));
                qkv.AsSpan(src + vOff, _hd).CopyTo(vh.AsSpan(r * _hd, _hd));
            }

            NormOps.RmsNorm(qh, qn, len, _hd, _qn, NormEps);
            NormOps.RmsNorm(kh, kn, len, _hd, _kn, NormEps);

            // Full bidirectional attention: no rope, no mask (vae.py SelfAttention).
            DenseOps.MatMulTransposedB(qn, len, _hd, kn, len, scores);
            for (int i = 0; i < scores.Length; i++)
            {
                scores[i] *= _attnScale;
            }

            ActivationOps.SoftmaxRows(scores, probs, len, len);
            DenseOps.MatMul(probs, len, len, vh, _hd, vOut);
            for (int r = 0; r < len; r++)
            {
                vOut.AsSpan(r * _hd, _hd).CopyTo(attn.AsSpan(r * _c + qOff, _hd));
            }
        }

        DenseOps.Linear(attn, len, _c, _cprojW, _c, _cprojB, proj);
        for (int i = 0; i < h.Length; i++)
        {
            h[i] += proj[i];
        }

        // ---- middle_block: MLP sub-layer (LN -> fc -> GELU -> proj -> residual) ----
        NormOps.LayerNorm(h, ln, len, _c, _ln2w, _ln2b, NormEps);
        DenseOps.Linear(ln, len, _c, _fcW, _mlp, _fcB, fc);
        ActivationOps.Gelu(fc, geluOut);
        DenseOps.Linear(geluOut, len, _mlp, _mpW, _c, _mpB, proj);
        for (int i = 0; i < h.Length; i++)
        {
            h[i] += proj[i];
        }

        // ---- weight-only ln_f (LayerNorm default bias=False) + bias-free output layer ----
        NormOps.LayerNorm(h, ln, len, _c, _lnfw, [], NormEps);
        float[] logits = new float[len * _vocab];
        DenseOps.Linear(ln, len, _c, _outW, _vocab, [], logits);
        return logits;
    }

    /// <summary>Greedy token ids: per-position argmax over the decoder logits.</summary>
    public int[] DecodeTokens(ReadOnlySpan<float> latent)
    {
        float[] logits = Logits(latent);
        int len = logits.Length / _vocab;
        int[] ids = new int[len];
        DenseOps.ArgMaxRows(logits, len, _vocab, ids);
        return ids;
    }

    private static int Shape0(NcmWeights w, string key)
    {
        int[] shape = w.Tensor(key).Shape; // throws with a clear message when the key is missing
        return shape[0];
    }

    private static void RequireShape(NcmWeights w, string key, params int[] expected)
    {
        int[] actual = w.Tensor(key).Shape;
        if (actual.Length != expected.Length)
        {
            throw new InvalidOperationException(
                $"decoder: '{key}' has rank {actual.Length}, expected {expected.Length}");
        }

        for (int i = 0; i < actual.Length; i++)
        {
            if (actual[i] != expected[i])
            {
                throw new InvalidOperationException(
                    $"decoder: '{key}' shape [{string.Join(",", actual)}] != expected [{string.Join(",", expected)}]");
            }
        }
    }
}