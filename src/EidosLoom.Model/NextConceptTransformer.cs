using EidosLoom.Backends.Managed.Tensors;

namespace EidosLoom.Model;

/// <summary>
/// Output of one full greedy generation run: per-level logits and codes plus the
/// final-latent trajectory (NumLevels × ContextLength × EmbedDimLatent, row-major).
/// </summary>
public sealed class NcmGenerationResult
{
    public required int[] FlatCodes { get; init; }
    public required int[][] PerLevelCodes { get; init; }

    /// <summary>[level][position][code] logits, codebook-width last.</summary>
    public required float[][][] PerLevelLogits { get; init; }

    public required float[] Zhats { get; init; }
}

/// <summary>
/// Result of one per-level decode (chunk E): greedy codes plus the soft
/// codebook expectation (softmax(logits / softTemperature) @ E_level) that
/// the residual reconstruction consumes.
/// </summary>
public sealed record NcmLevelDecode(int[] Codes, float[] SoftEmbedding);

/// <summary>
/// Batched level-decode result (chunk I): per-sequence greedy codes plus soft
/// codebook expectations, in input order — one entry per sequence of the
/// batch, all sharing a single level and state shape.
/// </summary>
public sealed record NcmLevelDecodeBatch(IReadOnlyList<int[]> Codes, IReadOnlyList<float[]> SoftEmbeddings);

/// <summary>
/// Pure-managed transcription of the reference generation path (HazyResearch/ncm
/// models/next_concept.py + models/quant.py) for the sudoku-easy checkpoint:
/// stateless per-level decode, soft decisions, greedy codes. Mirrors the torch
/// modules module-for-module — NextConceptTransformer.generate, _decode_level_logits,
/// MultiscaleResidualVQ._up_to_full / _apply_quant_resi / get_next_autoregressive_input
/// and _soft_code_embedding. The stateless math lives in
/// EidosLoom.Backends.Managed.Tensors and is validated against torch fixtures.
///
/// Thread-safe: the instance holds read-only weights only; every Generate call
/// allocates its own scratch, so concurrent sessions never share mutable state.
/// </summary>
public sealed class NextConceptTransformer
{
    // Checkpoint constants (sudoku-easy config.yaml / reference model defaults):
    private const float RopeBase = 10000f;       // model.rope_base
    private const float SoftTemperature = 4.0f;  // vq.soft_temperature (soft decisions)
    private const float PhiRatio = 0.5f;         // vq.quant_resi.ratio (learnable_ratio: false)
    private const float NormEps = 1e-6f;         // LayerNorm/RMSNorm eps (models/common.py)

    private readonly NcmWeights _w;
    private readonly int _p, _l, _c, _g, _hd, _nh, _nl, _m, _cb, _inVocab;
    private readonly int[] _levels;
    private readonly int _nLevels, _total;
    private readonly float _attnScale;
    private readonly int[] _phiLevel;
    private readonly int[] _ropePos;

    // Cached weights — read-only float[]/long[] views over the loaded tensors.
    private readonly float[] _wtew, _wteb, _wle, _lnfw, _lnfb, _l0q, _upW, _upB, _encWte;
    private readonly long[] _lvl;
    private readonly float[][] _headW, _headB, _embW, _phiW, _phiB;
    private readonly float[][] _ln1w, _ln1b, _ln2w, _ln2b, _qkvW, _qkvB, _qnW, _knW,
                                _cpW, _cpB, _fcW, _fcB, _mpW, _mpB;

    public NextConceptTransformer(NcmWeights w)
    {
        _w = w;
        _p = w.PrefixLen;
        _l = w.ContextLength;
        _c = w.EmbedDimLatent;
        _g = w.EmbedDimGenerator;
        _hd = w.HeadDim;
        _nh = w.NumHeads;
        _nl = w.NumLayers;
        _m = w.MlpHidden;
        _inVocab = w.InVocab;
        _levels = w.Levels;
        _nLevels = _levels.Length;
        _total = w.TargetPositions;
        _cb = w.CodebookSize(0);
        _attnScale = 1f / MathF.Sqrt(_hd);
        _phiLevel = BuildPhiLevelMap(_nLevels);

        _wtew = w.Arr("transformer.wte.weight");
        _wteb = w.Arr("transformer.wte.bias");
        _wle = w.Arr("transformer.wle.weight");
        _lnfw = w.Arr("transformer.ln_f.weight");
        _lnfb = w.Arr("transformer.ln_f.bias");
        _l0q = w.Arr("l0_queries");
        _lvl = w.I64Arr("lvl_1L");
        _upW = w.Arr("vq.learned_up_l1.0.weight");
        _upB = w.Arr("vq.learned_up_l1.0.bias");
        _encWte = w.Arr("encoder.wte.weight");

        _headW = new float[_nLevels][];
        _headB = new float[_nLevels][];
        _embW = new float[_nLevels][];
        _phiW = new float[_nLevels][];
        _phiB = new float[_nLevels][];
        for (int k = 0; k < _nLevels; k++)
        {
            _headW[k] = w.Arr($"lm_heads.{k}.weight");
            _headB[k] = w.Arr($"lm_heads.{k}.bias");
            _embW[k] = w.Arr($"vq.embeddings.{k}.weight");
            _phiW[k] = w.Arr($"vq.quant_resi.{k}.weight");
            _phiB[k] = w.Arr($"vq.quant_resi.{k}.bias");
        }

        _ln1w = new float[_nl][];
        _ln1b = new float[_nl][];
        _ln2w = new float[_nl][];
        _ln2b = new float[_nl][];
        _qkvW = new float[_nl][];
        _qkvB = new float[_nl][];
        _qnW = new float[_nl][];
        _knW = new float[_nl][];
        _cpW = new float[_nl][];
        _cpB = new float[_nl][];
        _fcW = new float[_nl][];
        _fcB = new float[_nl][];
        _mpW = new float[_nl][];
        _mpB = new float[_nl][];
        for (int b = 0; b < _nl; b++)
        {
            string pre = $"transformer.blocks.{b}.";
            _ln1w[b] = w.Arr(pre + "ln_1.weight");
            _ln1b[b] = w.Arr(pre + "ln_1.bias");
            _ln2w[b] = w.Arr(pre + "ln_2.weight");
            _ln2b[b] = w.Arr(pre + "ln_2.bias");
            _qkvW[b] = w.Arr(pre + "attn.c_attn.weight");
            _qkvB[b] = w.Arr(pre + "attn.c_attn.bias");
            _qnW[b] = w.Arr(pre + "attn.q_norm.weight");
            _knW[b] = w.Arr(pre + "attn.k_norm.weight");
            _cpW[b] = w.Arr(pre + "attn.c_proj.weight");
            _cpB[b] = w.Arr(pre + "attn.c_proj.bias");
            _fcW[b] = w.Arr(pre + "mlp.c_fc.weight");
            _fcB[b] = w.Arr(pre + "mlp.c_fc.bias");
            _mpW[b] = w.Arr(pre + "mlp.c_proj.weight");
            _mpB[b] = w.Arr(pre + "mlp.c_proj.bias");
        }

        // Prefix rope positions are fixed (0..p-1); level positions are per level.
        _ropePos = new int[_p + _l];
        for (int i = 0; i < _p; i++)
        {
            _ropePos[i] = i;
        }
    }

    /// <summary>
    /// Runs the full multi-level greedy generation for a raw-token prefix —
    /// generate(None, prefix, temperature=0, soft_decisions=true,
    /// soft_temperature=4.0, use_kv_cache=false) from the reference.
    /// </summary>
    public NcmGenerationResult Generate(ReadOnlySpan<int> prefixIds)
    {
        if (prefixIds.Length != _p)
        {
            throw new ArgumentException($"prefix must hold {_p} token ids", nameof(prefixIds));
        }

        int tMax = _p + _l;
        Scratch s = new(tMax, _g, _hd, _m, _l, _c);

        // ---- prefix: raw token ids -> encoder embedding -> generator projection ----
        float[] zPrefix = new float[_p * _c];
        float[] prefixEmb = new float[_p * _g];
        DenseOps.Embedding(_encWte, _inVocab, _c, prefixIds, zPrefix);
        DenseOps.Linear(zPrefix, _p, _c, _wtew, _g, _wteb, prefixEmb);

        // ---- level 0: learned query token, no autoregressive input ----
        float[] q0 = new float[_g];
        DenseOps.Linear(_l0q, 1, _c, _wtew, _g, _wteb, q0);
        AddLevelEmbeddingRow(q0, (int)_lvl[0]);

        int t0 = _p + 1;
        AssembleSequence(s.H, prefixEmb, q0);
        BuildLevelRope(s, t0, 1);
        RunBlocks(s.H, t0, s);
        NormOps.LayerNorm(s.H, s.HLn, t0, _g, _lnfw, _lnfb, NormEps);

        float[] logits0 = new float[_cb];
        DenseOps.Linear(s.HLn.AsSpan(_p * _g), 1, _g, _headW[0], _cb, _headB[0], logits0);
        int[] codes0 = new int[1];
        DenseOps.ArgMaxRows(logits0, 1, _cb, codes0);
        float[] soft = SoftEmbedding(logits0, 1, 0);

        int[][] perLevelCodes = new int[_nLevels][];
        float[][][] perLevelLogits = new float[_nLevels][][];
        perLevelCodes[0] = codes0;
        perLevelLogits[0] = new[] { (float[])logits0.Clone() };
        float[][] trajectory = new float[_nLevels][];
        float[] zHat = new float[_l * _c];

        // ---- levels 1..K-1: autoregressive latent loop ----
        int levelAcum = _levels[0];
        for (int li = 0; li < _nLevels - 1; li++)
        {
            int nextLevel = li + 1;
            int len = _levels[nextLevel];

            // get_next_autoregressive_input(level_idx=li): upsample the soft
            // embedding of level li to the full context, Phi-blend, add into
            // z_hat, then area-resize to the next level length.
            float[] up = new float[_l * _c];
            if (li == 0)
            {
                // learned level-0 upsampler: ConvTranspose1d k=stride=89 with learned bias
                ConvOps.ConvTranspose1dStrided(soft, 1, _c, _upW, _l, _upB, _c, up);
            }
            else
            {
                ResampleOps.InterpolateLinear(soft, _levels[li], _l, _c, up);
            }

            ApplyPhi(up, _l, _phiLevel[li], s.PhiConv);
            for (int i = 0; i < up.Length; i++)
            {
                zHat[i] += up[i];
            }

            trajectory[li] = (float[])zHat.Clone();

            float[] x = new float[len * _c];
            ResampleOps.InterpolateArea(zHat, _l, len, _c, x);

            // next level input: wte projection + per-position level embedding
            float[] xG = new float[len * _g];
            DenseOps.Linear(x, len, _c, _wtew, _g, _wteb, xG);
            for (int r = 0; r < len; r++)
            {
                AddLevelEmbeddingRow(xG.AsSpan(r * _g, _g), (int)_lvl[levelAcum + r]);
            }

            levelAcum += len;

            // stateless per-level decode over [prefix; level]
            int t = _p + len;
            AssembleSequence(s.H, prefixEmb, xG);
            BuildLevelRope(s, t, len);
            RunBlocks(s.H, t, s);
            NormOps.LayerNorm(s.H, s.HLn, t, _g, _lnfw, _lnfb, NormEps);

            float[] logits = new float[len * _cb];
            DenseOps.Linear(s.HLn.AsSpan(_p * _g), len, _g, _headW[nextLevel], _cb, _headB[nextLevel], logits);
            int[] codes = new int[len];
            DenseOps.ArgMaxRows(logits, len, _cb, codes);

            perLevelCodes[nextLevel] = codes;
            perLevelLogits[nextLevel] = Reshape(logits, len, _cb);
            soft = SoftEmbedding(logits, len, nextLevel);
        }

        // ---- final latent: Phi on the last level's soft embedding (no upsample) ----
        ApplyPhi(soft, _l, _phiLevel[_nLevels - 1], s.PhiConv);
        for (int i = 0; i < soft.Length; i++)
        {
            zHat[i] += soft[i];
        }

        trajectory[_nLevels - 1] = (float[])zHat.Clone();

        // ---- flatten ----
        int[] flat = new int[_total];
        int off = 0;
        for (int k = 0; k < _nLevels; k++)
        {
            Array.Copy(perLevelCodes[k], 0, flat, off, _levels[k]);
            off += _levels[k];
        }

        float[] zhats = new float[_nLevels * _l * _c];
        for (int k = 0; k < _nLevels; k++)
        {
            trajectory[k].CopyTo(zhats, k * _l * _c);
        }

        return new NcmGenerationResult
        {
            FlatCodes = flat,
            PerLevelCodes = perLevelCodes,
            PerLevelLogits = perLevelLogits,
            Zhats = zhats,
        };
    }

    /// <summary>Model context length L — the fixed row count of the cumulative latent z_hat.</summary>
    public int ContextLength => _l;

    /// <summary>Model latent dimension C.</summary>
    public int EmbedDimLatent => _c;

    /// <summary>
    /// Prefix embedding (PrefixLen × EmbedDimGenerator) for a raw-token prefix:
    /// the encoder.wte lookup + transformer.wte projection every level decode
    /// attends over (the prefix-LM pattern, paper §3.4). Recomputed per call —
    /// cheap (~12 MFLOP) and keeps callers stateless.
    /// </summary>
    public float[] EmbedPrefix(ReadOnlySpan<int> prefixIds)
    {
        if (prefixIds.Length != _p)
        {
            throw new ArgumentException($"prefix must hold {_p} token ids", nameof(prefixIds));
        }

        float[] zPrefix = new float[_p * _c];
        float[] prefixEmb = new float[_p * _g];
        DenseOps.Embedding(_encWte, _inVocab, _c, prefixIds, zPrefix);
        DenseOps.Linear(zPrefix, _p, _c, _wtew, _g, _wteb, prefixEmb);
        return prefixEmb;
    }

    /// <summary>
    /// Batched <see cref="EmbedPrefix"/>: flat [batch × P × G] row-major, in
    /// input order. Embedding lookups are row-wise and the projection is a
    /// single GEMM over all prefix rows, so the result is bitwise identical to
    /// concatenating individual EmbedPrefix outputs — the batched form simply
    /// shares the GEMM across the batch.
    /// </summary>
    public float[] EmbedPrefixBatched(IReadOnlyList<int[]> prefixIds)
    {
        ArgumentNullException.ThrowIfNull(prefixIds);

        int batch = prefixIds.Count;
        float[] zPrefix = new float[batch * _p * _c];
        for (int i = 0; i < batch; i++)
        {
            if (prefixIds[i].Length != _p)
            {
                throw new ArgumentException($"prefix {i} must hold {_p} token ids", nameof(prefixIds));
            }

            DenseOps.Embedding(_encWte, _inVocab, _c, prefixIds[i], zPrefix.AsSpan(i * _p * _c, _p * _c));
        }

        float[] prefixEmb = new float[batch * _p * _g];
        DenseOps.Linear(zPrefix, batch * _p, _c, _wtew, _g, _wteb, prefixEmb);
        return prefixEmb;
    }

    /// <summary>
    /// Decodes one level statelessly — the same computation Generate performs
    /// per level, exposed per call for engine adapters (IConceptGenerator).
    /// Level 0 decodes from the learned query token (cumulativeLatent must be
    /// empty); level li >= 1 derives its input from the cumulative latent
    /// z_hat (area resize -> wte projection + per-position level embedding).
    /// Returns greedy codes plus the soft codebook expectation the residual
    /// reconstruction consumes (soft decisions, as the reference config uses).
    /// </summary>
    public NcmLevelDecode DecodeLevel(
        ReadOnlySpan<float> prefixEmbedding,
        ReadOnlySpan<float> cumulativeLatent,
        int levelIndex)
    {
        if (prefixEmbedding.Length != _p * _g)
        {
            throw new ArgumentException(
                $"prefix embedding must hold {_p}x{_g} values, got {prefixEmbedding.Length}",
                nameof(prefixEmbedding));
        }

        if (levelIndex < 0 || levelIndex >= _nLevels)
        {
            throw new ArgumentOutOfRangeException(nameof(levelIndex), $"level {levelIndex} outside [0,{_nLevels})");
        }

        int len = _levels[levelIndex];
        float[] levelEmb;
        if (levelIndex == 0)
        {
            if (!cumulativeLatent.IsEmpty)
            {
                throw new ArgumentException(
                    "level 0 decodes from the learned query token; cumulativeLatent must be empty",
                    nameof(cumulativeLatent));
            }

            levelEmb = new float[_g];
            DenseOps.Linear(_l0q, 1, _c, _wtew, _g, _wteb, levelEmb);
            AddLevelEmbeddingRow(levelEmb, (int)_lvl[0]);
        }
        else
        {
            if (cumulativeLatent.Length != _l * _c)
            {
                throw new ArgumentException(
                    $"cumulative latent must hold {_l}x{_c} values, got {cumulativeLatent.Length}",
                    nameof(cumulativeLatent));
            }

            float[] x = new float[len * _c];
            ResampleOps.InterpolateArea(cumulativeLatent, _l, len, _c, x);
            levelEmb = new float[len * _g];
            DenseOps.Linear(x, len, _c, _wtew, _g, _wteb, levelEmb);

            int levelAcum = 0;
            for (int k = 0; k < levelIndex; k++)
            {
                levelAcum += _levels[k];
            }

            for (int r = 0; r < len; r++)
            {
                AddLevelEmbeddingRow(levelEmb.AsSpan(r * _g, _g), (int)_lvl[levelAcum + r]);
            }
        }

        Scratch s = new(_p + _l, _g, _hd, _m, _l, _c);
        int t = _p + len;
        AssembleSequence(s.H, prefixEmbedding, levelEmb);
        BuildLevelRope(s, t, len);
        RunBlocks(s.H, t, s);
        NormOps.LayerNorm(s.H, s.HLn, t, _g, _lnfw, _lnfb, NormEps);

        float[] logits = new float[len * _cb];
        DenseOps.Linear(s.HLn.AsSpan(_p * _g), len, _g, _headW[levelIndex], _cb, _headB[levelIndex], logits);
        int[] codes = new int[len];
        DenseOps.ArgMaxRows(logits, len, _cb, codes);
        float[] soft = SoftEmbedding(logits, len, levelIndex);
        return new NcmLevelDecode(codes, soft);
    }

    /// <summary>
    /// Batched decode for N sequences sharing one level and state shape — the
    /// level-synchronous wave the scheduler issues. Every op in the decode path
    /// is row-wise or element-wise (Linear dot products, softmax, layer norms,
    /// attention per (sequence, head) pair), so flattening the batch into single
    /// GEMMs leaves each sequence bitwise identical to an individual
    /// <see cref="DecodeLevel"/> call. Inputs are flat row-major:
    /// prefixEmbeddings [batch × P × G]; cumulativeLatents [batch × L × C]
    /// (empty for level 0). Returns codes and soft expectations per sequence,
    /// in input order.
    /// </summary>
    public NcmLevelDecodeBatch DecodeLevelBatched(
        ReadOnlySpan<float> prefixEmbeddings,
        ReadOnlySpan<float> cumulativeLatents,
        int levelIndex,
        int batch)
    {
        if (batch <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(batch), "batch must be positive");
        }

        if (prefixEmbeddings.Length != batch * _p * _g)
        {
            throw new ArgumentException(
                $"prefix embeddings must hold {batch}x{_p}x{_g} values, got {prefixEmbeddings.Length}",
                nameof(prefixEmbeddings));
        }

        if (levelIndex < 0 || levelIndex >= _nLevels)
        {
            throw new ArgumentOutOfRangeException(nameof(levelIndex), $"level {levelIndex} outside [0,{_nLevels})");
        }

        int len = _levels[levelIndex];
        if (levelIndex == 0)
        {
            if (!cumulativeLatents.IsEmpty)
            {
                throw new ArgumentException(
                    "level 0 decodes from the learned query token; cumulativeLatents must be empty",
                    nameof(cumulativeLatents));
            }
        }
        else if (cumulativeLatents.Length != batch * _l * _c)
        {
            throw new ArgumentException(
                $"cumulative latents must hold {batch}x{_l}x{_c} values, got {cumulativeLatents.Length}",
                nameof(cumulativeLatents));
        }

        int t = _p + len;
        int rows = batch * t;
        Scratch s = new(_p + _l, _g, _hd, _m, _l, _c, batch);

        // ---- level embeddings: one batched projection over all sequences ----
        float[] levelEmb = new float[batch * len * _g];
        if (levelIndex == 0)
        {
            // Single learned query token shared by every sequence.
            float[] q0 = new float[_g];
            DenseOps.Linear(_l0q, 1, _c, _wtew, _g, _wteb, q0);
            AddLevelEmbeddingRow(q0, (int)_lvl[0]);
            for (int i = 0; i < batch; i++)
            {
                q0.AsSpan().CopyTo(levelEmb.AsSpan(i * len * _g, len * _g));
            }
        }
        else
        {
            // Per-sequence area resize, then one wte projection over all rows.
            float[] x = new float[batch * len * _c];
            for (int i = 0; i < batch; i++)
            {
                ResampleOps.InterpolateArea(
                    cumulativeLatents.Slice(i * _l * _c, _l * _c), _l, len, _c,
                    x.AsSpan(i * len * _c, len * _c));
            }

            DenseOps.Linear(x, batch * len, _c, _wtew, _g, _wteb, levelEmb);

            int levelAcum = 0;
            for (int k = 0; k < levelIndex; k++)
            {
                levelAcum += _levels[k];
            }

            for (int i = 0; i < batch; i++)
            {
                for (int r = 0; r < len; r++)
                {
                    AddLevelEmbeddingRow(levelEmb.AsSpan((i * len + r) * _g, _g), (int)_lvl[levelAcum + r]);
                }
            }
        }

        // ---- assemble [batch × (P + len)] sequences: prefix, then level ----
        float[] h = s.H;
        for (int i = 0; i < batch; i++)
        {
            prefixEmbeddings.Slice(i * _p * _g, _p * _g).CopyTo(h.AsSpan(i * t * _g, _p * _g));
            levelEmb.AsSpan(i * len * _g, len * _g).CopyTo(h.AsSpan((i * t + _p) * _g, len * _g));
        }

        // Rope table and attention mask are identical for every sequence (rope
        // positions are fixed per level); build once for the whole batch.
        BuildLevelRope(s, t, len);
        RunBlocksBatched(h, rows, t, s, batch);
        NormOps.LayerNorm(h, s.HLn, rows, _g, _lnfw, _lnfb, NormEps);

        // ---- heads: gather every sequence's level rows, one Linear + argmax ----
        // (the head reads the final LayerNorm output, exactly like DecodeLevel)
        float[] levelRows = new float[batch * len * _g];
        for (int i = 0; i < batch; i++)
        {
            s.HLn.AsSpan((i * t + _p) * _g, len * _g).CopyTo(levelRows.AsSpan(i * len * _g, len * _g));
        }

        float[] logits = new float[batch * len * _cb];
        DenseOps.Linear(levelRows, batch * len, _g, _headW[levelIndex], _cb, _headB[levelIndex], logits);
        int[] codes = new int[batch * len];
        DenseOps.ArgMaxRows(logits, batch * len, _cb, codes);

        // Soft expectations mirror SoftEmbedding row-wise: softmax(logits / T) @ E_level.
        float[] scaled = new float[logits.Length];
        for (int i = 0; i < logits.Length; i++)
        {
            scaled[i] = logits[i] / SoftTemperature;
        }

        float[] probs = new float[logits.Length];
        ActivationOps.SoftmaxRows(scaled, probs, batch * len, _cb);
        float[] softFlat = new float[batch * len * _c];
        DenseOps.MatMul(probs, batch * len, _cb, _embW[levelIndex], _c, softFlat);

        var codesOut = new int[batch][];
        var softOut = new float[batch][];
        for (int i = 0; i < batch; i++)
        {
            codesOut[i] = codes.AsSpan(i * len, len).ToArray();
            softOut[i] = softFlat.AsSpan(i * len * _c, len * _c).ToArray();
        }

        return new NcmLevelDecodeBatch(codesOut, softOut);
    }

    /// <summary>
    /// R_k (paper eq. 8) for the reference VQ path: upsample one level's soft
    /// codebook expectation to the full context — learned ConvTranspose for
    /// level 0, linear interpolation otherwise; the final level (whose length
    /// already equals the context) skips upsampling — then Phi-blend it via
    /// the quant.PhiNonShared level map. The reconstruction adapter adds the
    /// result into z^(k-1).
    /// </summary>
    public float[] PrepareResidual(ReadOnlySpan<float> softEmbedding, int levelIndex)
    {
        if (levelIndex < 0 || levelIndex >= _nLevels)
        {
            throw new ArgumentOutOfRangeException(nameof(levelIndex), $"level {levelIndex} outside [0,{_nLevels})");
        }

        int len = _levels[levelIndex];
        if (softEmbedding.Length != len * _c)
        {
            throw new ArgumentException(
                $"soft embedding must hold {len}x{_c} values, got {softEmbedding.Length}",
                nameof(softEmbedding));
        }

        float[] up;
        if (len == _l)
        {
            up = softEmbedding.ToArray();
        }
        else if (levelIndex == 0)
        {
            up = new float[_l * _c];
            ConvOps.ConvTranspose1dStrided(softEmbedding, 1, _c, _upW, _l, _upB, _c, up);
        }
        else
        {
            up = new float[_l * _c];
            ResampleOps.InterpolateLinear(softEmbedding, len, _l, _c, up);
        }

        ApplyPhi(up, _l, _phiLevel[levelIndex], new float[_l * _c]);
        return up;
    }

    /// <summary>
    /// Hard codebook expectation: rows E_level[codes] — the fallback when a
    /// generator does not provide soft decisions (the reference config uses
    /// soft decisions at temperature 4).
    /// </summary>
    public float[] HardExpectations(int levelIndex, ReadOnlySpan<int> codes)
    {
        if (levelIndex < 0 || levelIndex >= _nLevels)
        {
            throw new ArgumentOutOfRangeException(nameof(levelIndex), $"level {levelIndex} outside [0,{_nLevels})");
        }

        float[] table = _embW[levelIndex];
        int vocab = table.Length / _c;
        float[] expectation = new float[codes.Length * _c];
        DenseOps.Embedding(table, vocab, _c, codes, expectation);
        return expectation;
    }

    private void RunBlocks(float[] h, int t, Scratch s)
    {
        for (int b = 0; b < _nl; b++)
        {
            // ---- attention sub-layer: LN -> attention -> residual ----
            NormOps.LayerNorm(h, s.Ln1, t, _g, _ln1w[b], _ln1b[b], NormEps);
            DenseOps.Linear(s.Ln1, t, _g, _qkvW[b], 3 * _g, _qkvB[b], s.Qkv);
            for (int head = 0; head < _nh; head++)
            {
                int qOff = head * _hd;
                int kOff = _g + head * _hd;
                int vOff = 2 * _g + head * _hd;
                for (int r = 0; r < t; r++)
                {
                    int src = r * 3 * _g;
                    s.Qkv.AsSpan(src + qOff, _hd).CopyTo(s.Qh.AsSpan(r * _hd, _hd));
                    s.Qkv.AsSpan(src + kOff, _hd).CopyTo(s.Kh.AsSpan(r * _hd, _hd));
                    s.Qkv.AsSpan(src + vOff, _hd).CopyTo(s.Vh.AsSpan(r * _hd, _hd));
                }

                NormOps.RmsNorm(s.Qh, s.Qn, t, _hd, _qnW[b], NormEps);
                NormOps.RmsNorm(s.Kh, s.Kn, t, _hd, _knW[b], NormEps);
                RopeOps.Apply(s.Qn, t, _hd, s.Cos, s.Sin, s.QRot);
                RopeOps.Apply(s.Kn, t, _hd, s.Cos, s.Sin, s.KRot);

                DenseOps.MatMulTransposedB(s.QRot, t, _hd, s.KRot, t, s.Scores);
                for (int i = 0; i < t * t; i++)
                {
                    s.Scores[i] = s.Scores[i] * _attnScale + s.Mask[i];
                }

                ActivationOps.SoftmaxRows(s.Scores, s.Probs, t, t);
                DenseOps.MatMul(s.Probs, t, t, s.Vh, _hd, s.VOut);
                for (int r = 0; r < t; r++)
                {
                    s.VOut.AsSpan(r * _hd, _hd).CopyTo(s.AttnOut.AsSpan(r * _g + qOff, _hd));
                }
            }

            DenseOps.Linear(s.AttnOut, t, _g, _cpW[b], _g, _cpB[b], s.MlpOut);
            for (int i = 0; i < t * _g; i++)
            {
                h[i] += s.MlpOut[i];
            }

            // ---- MLP sub-layer: LN -> fc -> exact GELU -> proj -> residual ----
            NormOps.LayerNorm(h, s.Ln2, t, _g, _ln2w[b], _ln2b[b], NormEps);
            DenseOps.Linear(s.Ln2, t, _g, _fcW[b], _m, _fcB[b], s.Fc);
            ActivationOps.Gelu(s.Fc, s.GeluOut);
            DenseOps.Linear(s.GeluOut, t, _m, _mpW[b], _g, _mpB[b], s.MlpOut);
            for (int i = 0; i < t * _g; i++)
            {
                h[i] += s.MlpOut[i];
            }
        }
    }

    /// <summary>
    /// Batched mirror of <see cref="RunBlocks"/>: the row-major layers (LN, QKV,
    /// c_proj, MLP) run over all batch rows in single GEMMs, while attention
    /// runs per (sequence, head) pair — sequences never mix (the mask is
    /// identical for every sequence). Bitwise identical to per-sequence
    /// RunBlocks because every dot product keeps its accumulation order.
    /// </summary>
    private void RunBlocksBatched(float[] h, int rows, int t, Scratch s, int batch)
    {
        for (int b = 0; b < _nl; b++)
        {
            // ---- attention sub-layer: LN + QKV over all rows, then per (seq, head) ----
            NormOps.LayerNorm(h, s.Ln1, rows, _g, _ln1w[b], _ln1b[b], NormEps);
            DenseOps.Linear(s.Ln1, rows, _g, _qkvW[b], 3 * _g, _qkvB[b], s.Qkv);
            for (int seq = 0; seq < batch; seq++)
            {
                int seqBase = seq * t;
                for (int head = 0; head < _nh; head++)
                {
                    int qOff = head * _hd;
                    int kOff = _g + head * _hd;
                    int vOff = 2 * _g + head * _hd;
                    for (int r = 0; r < t; r++)
                    {
                        int src = (seqBase + r) * 3 * _g;
                        s.Qkv.AsSpan(src + qOff, _hd).CopyTo(s.Qh.AsSpan(r * _hd, _hd));
                        s.Qkv.AsSpan(src + kOff, _hd).CopyTo(s.Kh.AsSpan(r * _hd, _hd));
                        s.Qkv.AsSpan(src + vOff, _hd).CopyTo(s.Vh.AsSpan(r * _hd, _hd));
                    }

                    NormOps.RmsNorm(s.Qh, s.Qn, t, _hd, _qnW[b], NormEps);
                    NormOps.RmsNorm(s.Kh, s.Kn, t, _hd, _knW[b], NormEps);
                    RopeOps.Apply(s.Qn, t, _hd, s.Cos, s.Sin, s.QRot);
                    RopeOps.Apply(s.Kn, t, _hd, s.Cos, s.Sin, s.KRot);

                    DenseOps.MatMulTransposedB(s.QRot, t, _hd, s.KRot, t, s.Scores);
                    for (int i = 0; i < t * t; i++)
                    {
                        s.Scores[i] = s.Scores[i] * _attnScale + s.Mask[i];
                    }

                    ActivationOps.SoftmaxRows(s.Scores, s.Probs, t, t);
                    DenseOps.MatMul(s.Probs, t, t, s.Vh, _hd, s.VOut);
                    for (int r = 0; r < t; r++)
                    {
                        s.VOut.AsSpan(r * _hd, _hd).CopyTo(s.AttnOut.AsSpan((seqBase + r) * _g + qOff, _hd));
                    }
                }
            }

            DenseOps.Linear(s.AttnOut, rows, _g, _cpW[b], _g, _cpB[b], s.MlpOut);
            for (int i = 0; i < rows * _g; i++)
            {
                h[i] += s.MlpOut[i];
            }

            // ---- MLP sub-layer: LN -> fc -> exact GELU -> proj -> residual ----
            NormOps.LayerNorm(h, s.Ln2, rows, _g, _ln2w[b], _ln2b[b], NormEps);
            DenseOps.Linear(s.Ln2, rows, _g, _fcW[b], _m, _fcB[b], s.Fc);
            ActivationOps.Gelu(s.Fc, s.GeluOut);
            DenseOps.Linear(s.GeluOut, rows, _m, _mpW[b], _g, _mpB[b], s.MlpOut);
            for (int i = 0; i < rows * _g; i++)
            {
                h[i] += s.MlpOut[i];
            }
        }
    }

    private void BuildLevelRope(Scratch s, int t, int levelLen)
    {
        // Additive attention mask: prefix rows may not see level columns (-inf);
        // level rows see the whole [prefix; level] sequence (bidirectional within
        // the level — codes are predicted in parallel).
        s.Mask.AsSpan(0, t * t).Clear();
        for (int r = 0; r < _p; r++)
        {
            int rowBase = r * t;
            for (int c = _p; c < t; c++)
            {
                s.Mask[rowBase + c] = float.NegativeInfinity;
            }
        }

        // rope positions: prefix 0..p-1, then level 0..levelLen-1
        for (int i = 0; i < levelLen; i++)
        {
            _ropePos[_p + i] = i;
        }

        RopeOps.BuildTables(_ropePos.AsSpan(0, t), _hd, RopeBase,
            s.Cos.AsSpan(0, t * _hd), s.Sin.AsSpan(0, t * _hd));
    }

    private void ApplyPhi(float[] h, int len, int levelIdx, float[] conv)
    {
        // quant_resi Phi: (1-r)*h + r*Conv1dSame(h) with r = 0.5 (non-learnable).
        ConvOps.Conv1dSame(h, len, _c, _phiW[levelIdx], _phiB[levelIdx], _c, conv);
        for (int i = 0; i < len * _c; i++)
        {
            h[i] = h[i] * (1f - PhiRatio) + conv[i] * PhiRatio;
        }
    }

    private float[] SoftEmbedding(float[] logits, int len, int level)
    {
        // _soft_code_embedding: softmax(logits / T) @ E_level in fp32 (the
        // reference disables autocast here so decisions stay float32).
        float[] scaled = new float[logits.Length];
        for (int i = 0; i < logits.Length; i++)
        {
            scaled[i] = logits[i] / SoftTemperature;
        }

        float[] probs = new float[logits.Length];
        ActivationOps.SoftmaxRows(scaled, probs, len, _cb);
        float[] zq = new float[len * _c];
        DenseOps.MatMul(probs, len, _cb, _embW[level], _c, zq);
        return zq;
    }

    private void AddLevelEmbeddingRow(Span<float> row, int levelId)
    {
        int wBase = levelId * _g;
        for (int i = 0; i < _g; i++)
        {
            row[i] += _wle[wBase + i];
        }
    }

    private void AssembleSequence(float[] h, ReadOnlySpan<float> prefixEmb, ReadOnlySpan<float> levelEmb)
    {
        prefixEmb.CopyTo(h);
        levelEmb.CopyTo(h.AsSpan(_p * _g));
    }

    private static float[][] Reshape(float[] data, int rows, int cols)
    {
        var result = new float[rows][];
        for (int r = 0; r < rows; r++)
        {
            result[r] = data.AsSpan(r * cols, cols).ToArray();
        }

        return result;
    }

    /// <summary>
    /// quant.PhiNonShared level selection: Phi k is picked by
    /// argmin |ticks - levelIdx/(K-1)| with ticks = linspace(1/(2K), 1-1/(2K), K)
    /// (the K == 4 variant uses 1/(3K) edges). For K = 12 this is the identity;
    /// implemented faithfully so other checkpoints map identically.
    /// </summary>
    private static int[] BuildPhiLevelMap(int nLevels)
    {
        var map = new int[nLevels];
        double edge = nLevels == 4 ? 1.0 / 3.0 / nLevels : 1.0 / 2.0 / nLevels;
        double lo = edge;
        double hi = 1.0 - edge;
        for (int j = 0; j < nLevels; j++)
        {
            double at = j / (double)Math.Max(nLevels - 1, 1);
            int best = 0;
            double bestDiff = double.MaxValue;
            for (int i = 0; i < nLevels; i++)
            {
                double tick = lo + (hi - lo) * i / (nLevels - 1);
                double d = Math.Abs(tick - at);
                if (d < bestDiff)
                {
                    bestDiff = d;
                    best = i;
                }
            }

            map[j] = best;
        }

        return map;
    }

    /// <summary>
    /// Per-call scratch buffers (generation holds no shared state). The optional
    /// batch parameter scales the row-major buffers for batched decodes; the
    /// attention pair buffers stay single-sequence sized.
    /// </summary>
    private sealed class Scratch
    {
        public readonly float[] H, HLn, Ln1, Ln2, Qkv, AttnOut, MlpOut, Fc, GeluOut;
        public readonly float[] Scores, Probs, Mask, Cos, Sin, PhiConv;
        public readonly float[] Qh, Kh, Vh, Qn, Kn, QRot, KRot, VOut;

        public Scratch(int tMax, int g, int hd, int m, int l, int c, int batch = 1)
        {
            int rows = tMax * batch;
            H = new float[rows * g];
            HLn = new float[rows * g];
            Ln1 = new float[rows * g];
            Ln2 = new float[rows * g];
            Qkv = new float[rows * 3 * g];
            AttnOut = new float[rows * g];
            MlpOut = new float[rows * g];
            Fc = new float[rows * m];
            GeluOut = new float[rows * m];
            Scores = new float[tMax * tMax];
            Probs = new float[tMax * tMax];
            Mask = new float[tMax * tMax];
            Cos = new float[tMax * hd];
            Sin = new float[tMax * hd];
            PhiConv = new float[l * c];
            Qh = new float[tMax * hd];
            Kh = new float[tMax * hd];
            Vh = new float[tMax * hd];
            Qn = new float[tMax * hd];
            Kn = new float[tMax * hd];
            QRot = new float[tMax * hd];
            KRot = new float[tMax * hd];
            VOut = new float[tMax * hd];
        }
    }
}