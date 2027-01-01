using EidosLoom.Backends.Managed.Tensors;
using EidosLoom.Gpu;
using EidosLoom.Model;

namespace EidosLoom.Backends.Gpu;

/// <summary>
/// Chunk W — the GPU-backed decode adapter (the G3 backend proper): the full
/// NCM generation ladder driven end-to-end by the CUDA kernels — prefix
/// embedding gather + wte projection, the learned level-0 upsampler
/// (conv-transpose), per-level Phi blend / area downsample / wte projection /
/// 8-block transformer / head, and the soft codebook feedback loop —
/// reproducing the managed backend's logits, codes and zhats on the real
/// checkpoint (gated: codes exact, logits and zhats within the FMA-drift
/// budget, reference grid out of the GPU run's own final latent).
///
/// Every managed op maps onto a shipped kernel: DenseOps.Linear ->
/// MatMulTransposedB + bias-add; DenseOps.MatMul -> naive SGEMM (k-ascending
/// like the managed oracle); LayerNorm/RmsNorm/Softmax/GELU/Embedding/Rope/
/// ArgMax/conv/resample -> their shipped kernels; the ladder glue (residual
/// add, Phi blend, score scale+mask, head gather/scatter, block copies) ->
/// the six chunk-W kernels (GpuElementwiseOps / GpuCopyOps). With the
/// ladder's exact power-of-two constants (1, 0.5, 0.125, 0.25) the glue
/// kernels are bitwise equal to the managed oracles; the GEMM/norm drift is
/// the same FMA-contraction class the kernel suite already gates at 1e-3.
///
/// Thread safety: the constructor uploads the immutable weights plus the
/// per-level rope tables, masks and level-embedding rows once; Generate
/// allocates all scratch per call and every op re-binds the shared context,
/// so many concurrent sessions can share one adapter and one context safely.
/// </summary>
public sealed class GpuDecodeAdapter : IDisposable
{
    // Checkpoint constants (identical to NextConceptTransformer's).
    private const float RopeBase = 10000f;        // model.rope_base
    private const float SoftTemperature = 4.0f;   // vq.soft_temperature (soft decisions)
    private const float PhiRatio = 0.5f;          // vq.quant_resi.ratio (learnable_ratio: false)
    private const float NormEps = 1e-6f;          // LayerNorm/RMSNorm eps (models/common.py)

    private readonly GpuComputeContext _context;
    private readonly List<GpuBuffer> _owned = [];
    private readonly int _p, _l, _c, _g, _hd, _nh, _nl, _m, _cb, _inVocab;
    private readonly int[] _levels;
    private readonly int _nLevels;
    private readonly float _attnScale;
    private readonly int[] _phiLevel;
    private bool _disposed;

    // Immutable uploaded weights (one device buffer per tensor).
    private GpuBuffer _encWte = null!, _wte = null!, _wteB = null!, _lnfW = null!, _lnfB = null!,
                    _l0q = null!, _upW = null!, _upB = null!;
    private GpuBuffer[] _headW = [], _headB = [], _embW = [], _phiW = [], _phiB = [];
    private GpuBuffer[] _ln1w = [], _ln1b = [], _ln2w = [], _ln2b = [], _qkvW = [], _qkvB = [],
                        _qnW = [], _knW = [], _cpW = [], _cpB = [], _fcW = [], _fcB = [],
                        _mpW = [], _mpB = [];

    // Per-level immutable constants: rope tables, additive attention masks and
    // the per-position level-embedding rows (built once, read-only forever).
    private GpuBuffer[] _cos = [], _sin = [], _mask = [], _maskTiled = [], _wleRows = [];

    public GpuDecodeAdapter(NcmWeights weights, GpuComputeContext context)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(context);

        _context = context;
        _p = weights.PrefixLen;
        _l = weights.ContextLength;
        _c = weights.EmbedDimLatent;
        _g = weights.EmbedDimGenerator;
        _hd = weights.HeadDim;
        _nh = weights.NumHeads;
        _nl = weights.NumLayers;
        _m = weights.MlpHidden;
        _inVocab = weights.InVocab;
        _levels = weights.Levels;
        _nLevels = _levels.Length;
        _cb = weights.CodebookSize(0);
        _attnScale = 1f / MathF.Sqrt(_hd);
        _phiLevel = BuildPhiLevelMap(_nLevels);

        // ---- immutable weights ----
        _encWte = Upload(weights.Arr("encoder.wte.weight"));
        _wte = Upload(weights.Arr("transformer.wte.weight"));
        _wteB = Upload(weights.Arr("transformer.wte.bias"));
        _lnfW = Upload(weights.Arr("transformer.ln_f.weight"));
        _lnfB = Upload(weights.Arr("transformer.ln_f.bias"));
        _l0q = Upload(weights.Arr("l0_queries"));
        _upW = Upload(weights.Arr("vq.learned_up_l1.0.weight"));
        _upB = Upload(weights.Arr("vq.learned_up_l1.0.bias"));

        _headW = new GpuBuffer[_nLevels];
        _headB = new GpuBuffer[_nLevels];
        _embW = new GpuBuffer[_nLevels];
        _phiW = new GpuBuffer[_nLevels];
        _phiB = new GpuBuffer[_nLevels];
        for (int k = 0; k < _nLevels; k++)
        {
            _headW[k] = Upload(weights.Arr($"lm_heads.{k}.weight"));
            _headB[k] = Upload(weights.Arr($"lm_heads.{k}.bias"));
            _embW[k] = Upload(weights.Arr($"vq.embeddings.{k}.weight"));
            _phiW[k] = Upload(weights.Arr($"vq.quant_resi.{k}.weight"));
            _phiB[k] = Upload(weights.Arr($"vq.quant_resi.{k}.bias"));
        }

        _ln1w = new GpuBuffer[_nl];
        _ln1b = new GpuBuffer[_nl];
        _ln2w = new GpuBuffer[_nl];
        _ln2b = new GpuBuffer[_nl];
        _qkvW = new GpuBuffer[_nl];
        _qkvB = new GpuBuffer[_nl];
        _qnW = new GpuBuffer[_nl];
        _knW = new GpuBuffer[_nl];
        _cpW = new GpuBuffer[_nl];
        _cpB = new GpuBuffer[_nl];
        _fcW = new GpuBuffer[_nl];
        _fcB = new GpuBuffer[_nl];
        _mpW = new GpuBuffer[_nl];
        _mpB = new GpuBuffer[_nl];
        for (int b = 0; b < _nl; b++)
        {
            string pre = $"transformer.blocks.{b}.";
            _ln1w[b] = Upload(weights.Arr(pre + "ln_1.weight"));
            _ln1b[b] = Upload(weights.Arr(pre + "ln_1.bias"));
            _ln2w[b] = Upload(weights.Arr(pre + "ln_2.weight"));
            _ln2b[b] = Upload(weights.Arr(pre + "ln_2.bias"));
            _qkvW[b] = Upload(weights.Arr(pre + "attn.c_attn.weight"));
            _qkvB[b] = Upload(weights.Arr(pre + "attn.c_attn.bias"));
            _qnW[b] = Upload(weights.Arr(pre + "attn.q_norm.weight"));
            _knW[b] = Upload(weights.Arr(pre + "attn.k_norm.weight"));
            _cpW[b] = Upload(weights.Arr(pre + "attn.c_proj.weight"));
            _cpB[b] = Upload(weights.Arr(pre + "attn.c_proj.bias"));
            _fcW[b] = Upload(weights.Arr(pre + "mlp.c_fc.weight"));
            _fcB[b] = Upload(weights.Arr(pre + "mlp.c_fc.bias"));
            _mpW[b] = Upload(weights.Arr(pre + "mlp.c_proj.weight"));
            _mpB[b] = Upload(weights.Arr(pre + "mlp.c_proj.bias"));
        }

        // ---- per-level constants (rope tables, masks, level-embedding rows) ----
        float[] wle = weights.Arr("transformer.wle.weight");
        long[] lvl = weights.I64Arr("lvl_1L");
        _cos = new GpuBuffer[_nLevels];
        _sin = new GpuBuffer[_nLevels];
        _mask = new GpuBuffer[_nLevels];
        _maskTiled = new GpuBuffer[_nLevels];
        _wleRows = new GpuBuffer[_nLevels];
        int cumOffset = 0;
        for (int k = 0; k < _nLevels; k++)
        {
            int len = _levels[k];
            int t = _p + len;

            // rope positions: prefix 0..p-1, then level 0..len-1 (BuildLevelRope)
            int[] positions = new int[t];
            for (int i = 0; i < t; i++)
            {
                positions[i] = i < _p ? i : i - _p;
            }

            float[] cos = new float[t * _hd];
            float[] sin = new float[t * _hd];
            RopeOps.BuildTables(positions, _hd, RopeBase, cos, sin);
            _cos[k] = Upload(cos);
            _sin[k] = Upload(sin);

            // additive attention mask: prefix rows may not see level columns
            // (-inf); level rows see the whole [prefix; level] sequence.
            float[] mask = new float[t * t];
            for (int r = 0; r < _p; r++)
            {
                for (int c = _p; c < t; c++)
                {
                    mask[r * t + c] = float.NegativeInfinity;
                }
            }

            _mask[k] = Upload(mask);

            // Chunk AB-2: the batched mask+scale affine runs over ALL heads'
            // scores at once ((nh*t, t) rows), so the (t, t) mask is tiled nh
            // times vertically into one (nh*t, t) operand.
            int nhPerLevel = _g / _hd;
            float[] maskTiled = new float[nhPerLevel * t * t];
            for (int h = 0; h < nhPerLevel; h++)
            {
                Array.Copy(mask, 0, maskTiled, h * t * t, t * t);
            }

            _maskTiled[k] = Upload(maskTiled);

            // per-position level-embedding rows: wle[lvl[cumOffset + r]]
            float[] rows = new float[len * _g];
            for (int r = 0; r < len; r++)
            {
                int levelId = (int)lvl[cumOffset + r];
                Array.Copy(wle, levelId * _g, rows, r * _g, _g);
            }

            _wleRows[k] = Upload(rows);
            cumOffset += len;
        }
    }

    /// <summary>
    /// The full greedy generation for a raw-token prefix — the device mirror of
    /// NextConceptTransformer.Generate (same ladder, same order, same
    /// constants). Returns the per-level logits, greedy codes and the
    /// final-latent trajectory, exactly like the managed path.
    /// </summary>
    public NcmGenerationResult Generate(ReadOnlySpan<int> prefixIds)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (prefixIds.Length != _p)
        {
            throw new ArgumentException($"prefix must hold {_p} token ids", nameof(prefixIds));
        }

        // The embedding gather kernel does not bounds-check ids (the managed
        // oracle does) — validate host-side so a bad id fails loudly instead of
        // reading device memory out of bounds.
        for (int i = 0; i < prefixIds.Length; i++)
        {
            if ((uint)prefixIds[i] >= (uint)_inVocab)
            {
                throw new ArgumentOutOfRangeException(nameof(prefixIds), $"id {prefixIds[i]} outside [0,{_inVocab})");
            }
        }

        using Scratch s = new(_context, _levels, _p, _l, _c, _g, _hd, _m, _cb);

        // ---- prefix: raw token ids -> encoder embedding -> generator projection ----
        float[] idBits = new float[_p];
        for (int i = 0; i < _p; i++)
        {
            idBits[i] = BitConverter.Int32BitsToSingle(prefixIds[i]);
        }

        s.Ids.UploadFrom(idBits);
        GpuTensorOps.EmbeddingF32(_context, _encWte, s.Ids, s.ZPrefix, _p, _c);
        GpuGemmTiledOps.MatMulTransposedBF32Tiled(_context, s.ZPrefix, _wte, s.PrefixEmb, _p, _c, _g);
        GpuElementwiseOps.BiasAddF32(_context, s.PrefixEmb, _wteB, s.PrefixEmb, _p, _g);

        // ---- level 0: learned query token, no autoregressive input ----
        GpuGemmTiledOps.MatMulTransposedBF32Tiled(_context, _l0q, _wte, s.Q0, 1, _c, _g);
        GpuElementwiseOps.BiasAddF32(_context, s.Q0, _wteB, s.Q0, 1, _g);
        GpuElementwiseOps.Affine2F32(_context, s.Q0, _wleRows[0], 1.0f, 1.0f, s.Q0, _g);
        AssembleH(s, s.Q0, 1);
        RunBlocks(s, 0, _p + 1);
        GpuTensorOps.LayerNormF32(_context, s.H, _lnfW, _lnfB, s.HLn, _p + 1, _g, NormEps);
        RunHead(s, 0, 1);

        // z_hat accumulates the residual reconstructions — zero it first
        // (device allocations are not zeroed).
        s.ZHat.UploadFrom(s.Zero);

        // ---- levels 1..K-1: autoregressive latent loop ----
        for (int li = 0; li < _nLevels - 1; li++)
        {
            int nextLevel = li + 1;
            int len = _levels[nextLevel];

            // R_{li+1} (paper eq. 8): upsample soft_li to the full context —
            // learned ConvTranspose for level 0, linear interpolation otherwise.
            if (li == 0)
            {
                GpuConvTransposeOps.ConvTranspose1dStridedF32(
                    _context, s.Soft, _upW, _upB, s.Up, 1, _c, _l, _c);
            }
            else
            {
                GpuResampleOps.InterpolateLinearF32(_context, s.Soft, s.Up, _levels[li], _l, _c);
            }

            // Phi blend, z_hat accumulation, trajectory snapshot.
            ApplyPhi(s, s.Up, _l, li);
            GpuElementwiseOps.Affine2F32(_context, s.ZHat, s.Up, 1.0f, 1.0f, s.ZHat, _l * _c);
            GpuCopyOps.CopyBlockF32(_context, s.ZHat, 0, s.Traj, li * _l * _c, _l * _c);

            // area downsample -> wte projection -> per-position level embeddings
            GpuResampleOps.InterpolateAreaF32(_context, s.ZHat, s.X, _l, len, _c);
            GpuGemmTiledOps.MatMulTransposedBF32Tiled(_context, s.X, _wte, s.LevelEmb, len, _c, _g);
            GpuElementwiseOps.BiasAddF32(_context, s.LevelEmb, _wteB, s.LevelEmb, len, _g);
            GpuElementwiseOps.Affine2F32(_context, s.LevelEmb, _wleRows[nextLevel], 1.0f, 1.0f, s.LevelEmb, len * _g);

            // stateless per-level decode over [prefix; level]
            AssembleH(s, s.LevelEmb, len);
            RunBlocks(s, nextLevel, _p + len);
            GpuTensorOps.LayerNormF32(_context, s.H, _lnfW, _lnfB, s.HLn, _p + len, _g, NormEps);
            RunHead(s, nextLevel, len);
        }

        // ---- final latent: Phi on the last level's soft embedding (no upsample) ----
        ApplyPhi(s, s.Soft, _l, _nLevels - 1);
        GpuElementwiseOps.Affine2F32(_context, s.ZHat, s.Soft, 1.0f, 1.0f, s.ZHat, _l * _c);
        GpuCopyOps.CopyBlockF32(_context, s.ZHat, 0, s.Traj, (_nLevels - 1) * _l * _c, _l * _c);

        // ---- download (one synchronize for the whole run) ----
        _context.Synchronize();

        int total = 0;
        for (int k = 0; k < _nLevels; k++)
        {
            total += _levels[k];
        }

        int[] flat = new int[total];
        var perLevelCodes = new int[_nLevels][];
        var perLevelLogits = new float[_nLevels][][];
        float[] zHats = new float[_nLevels * _l * _c];
        int off = 0;
        for (int k = 0; k < _nLevels; k++)
        {
            int len = _levels[k];

            float[] logitFloats = new float[len * _cb];
            s.LogitsPerLevel[k].DownloadTo(logitFloats);
            perLevelLogits[k] = Reshape(logitFloats, len, _cb);

            float[] codeFloats = new float[len];
            s.CodesPerLevel[k].DownloadTo(codeFloats);
            int[] codes = new int[len];
            for (int i = 0; i < len; i++)
            {
                codes[i] = BitConverter.SingleToInt32Bits(codeFloats[i]);
            }

            perLevelCodes[k] = codes;
            Array.Copy(codes, 0, flat, off, len);
            off += len;
        }

        s.Traj.DownloadTo(zHats);

        return new NcmGenerationResult
        {
            FlatCodes = flat,
            PerLevelCodes = perLevelCodes,
            PerLevelLogits = perLevelLogits,
            Zhats = zHats,
        };
    }

    // ---- ladder helpers (device mirrors of the NextConceptTransformer bodies) ----

    /// <summary>[prefix; level] sequence assembly (AssembleSequence).</summary>
    private void AssembleH(Scratch s, GpuBuffer levelEmb, int len)
    {
        GpuCopyOps.CopyBlockF32(_context, s.PrefixEmb, 0, s.H, 0, _p * _g);
        GpuCopyOps.CopyBlockF32(_context, levelEmb, 0, s.H, _p * _g, len * _g);
    }

    /// <summary>
    /// The 8 transformer blocks for t rows (RunBlocks): per layer, attention
    /// sub-layer (LN -> fused QKV -> fused gather/rmsnorm/rope prep -> per-head
    /// scores/mask-scale/softmax/context/scatter -> c_proj -> residual) then MLP
    /// sub-layer (LN -> fc -> GELU -> proj -> residual). The rope tables and
    /// mask are the precomputed per-level buffers. Chunk AB-1 collapsed the
    /// per-head gather/rmsnorm/rope sequence (56 launches per layer — the
    /// ladder's launch-count driver, measured at ~13.25 us/launch) into one
    /// fused prep launch with head-major outputs; chunk AB-2 batches the rest
    /// (scores/pv GEMMs, mask+softmax, scatter): 108 -> 19 launches per layer.
    /// </summary>
    private void RunBlocks(Scratch s, int levelIdx, int t)
    {
        for (int b = 0; b < _nl; b++)
        {
            // ---- attention sub-layer: LN -> attention -> residual ----
            GpuTensorOps.LayerNormF32(_context, s.H, _ln1w[b], _ln1b[b], s.Ln1, t, _g, NormEps);
            GpuGemmTiledOps.MatMulTransposedBF32TiledW4(_context, s.Ln1, _qkvW[b], s.Qkv, t, _g, 3 * _g);
            GpuElementwiseOps.BiasAddF32(_context, s.Qkv, _qkvB[b], s.Qkv, t, 3 * _g);

            // Fused prep (chunk AB-1): q/k/v gather + q/k RMSNorm + rope for ALL
            // heads in one launch; head-major (nh, t, hd) outputs.
            GpuAttentionPrepOps.QkvPrepF32(
                _context, s.Qkv, _qnW[b], _knW[b], _cos[levelIdx], _sin[levelIdx],
                s.QRotAll, s.KRotAll, s.VhAll, t, _g, _hd, _nh, NormEps);

            // Batched attention (chunk AB-2): one batched scores GEMM, ONE
            // tiled-mask affine + softmax over all nh*t rows, one batched pv
            // GEMM, and ONE fused scatter — the per-head loop (12 launches/head)
            // collapses to 5 launches per layer.
            GpuGemmTiledOps.MatMulTransposedBF32TiledBatched(
                _context, s.QRotAll, s.KRotAll, s.ScoresAll, t, _hd, t, _nh);
            GpuElementwiseOps.Affine2F32(
                _context, s.ScoresAll, _maskTiled[levelIdx], _attnScale, 1.0f, s.ScoresAll, _nh * t * t);
            GpuTensorOps.SoftmaxRowsF32(_context, s.ScoresAll, s.ProbsAll, _nh * t, t);
            GpuKernels.SgemmF32NnBatched(_context, s.ProbsAll, s.VhAll, s.VOutAll, t, _hd, t, _nh);
            GpuAttentionPrepOps.HeadScatterAllF32(_context, s.VOutAll, s.AttnOut, t, _g, _hd, _nh);

            GpuGemmTiledOps.MatMulTransposedBF32TiledW4(_context, s.AttnOut, _cpW[b], s.MlpOut, t, _g, _g);
            GpuElementwiseOps.BiasAddF32(_context, s.MlpOut, _cpB[b], s.MlpOut, t, _g);
            GpuElementwiseOps.Affine2F32(_context, s.H, s.MlpOut, 1.0f, 1.0f, s.H, t * _g);

            // ---- MLP sub-layer: LN -> fc -> exact GELU -> proj -> residual ----
            GpuTensorOps.LayerNormF32(_context, s.H, _ln2w[b], _ln2b[b], s.Ln2, t, _g, NormEps);
            GpuGemmTiledOps.MatMulTransposedBF32TiledW4(_context, s.Ln2, _fcW[b], s.Fc, t, _g, _m);
            GpuElementwiseOps.BiasAddF32(_context, s.Fc, _fcB[b], s.Fc, t, _m);
            GpuTensorOps.GeluF32(_context, s.Fc, s.GeluOut, t * _m);
            GpuGemmTiledOps.MatMulTransposedBF32TiledW4(_context, s.GeluOut, _mpW[b], s.MlpOut, t, _m, _g);
            GpuElementwiseOps.BiasAddF32(_context, s.MlpOut, _mpB[b], s.MlpOut, t, _g);
            GpuElementwiseOps.Affine2F32(_context, s.H, s.MlpOut, 1.0f, 1.0f, s.H, t * _g);
        }
    }

    /// <summary>
    /// One level's head (the Generate head block): gather the level rows of the
    /// final LayerNorm output, logits GEMM + bias, greedy argmax codes, then
    /// the soft codebook expectation softmax(logits / T) @ E_level.
    /// </summary>
    private void RunHead(Scratch s, int level, int len)
    {
        // level rows of the final LayerNorm output
        GpuCopyOps.CopyBlockF32(_context, s.HLn, _p * _g, s.HeadIn, 0, len * _g);

        GpuBuffer logits = s.LogitsPerLevel[level];
        GpuGemmTiledOps.MatMulTransposedBF32Tiled(_context, s.HeadIn, _headW[level], logits, len, _g, _cb);
        GpuElementwiseOps.BiasAddF32(_context, logits, _headB[level], logits, len, _cb);

        // codes (u32 on device — bit-cast on download)
        GpuTensorOps.ArgMaxRowsF32(_context, logits, s.CodesPerLevel[level], len, _cb);

        // soft codebook expectation: softmax(logits / T) @ E_level (the managed
        // oracle divides by T; with T = 4 the divisor is an exact power of two,
        // so multiply-by-1/T is bitwise identical).
        GpuElementwiseOps.ScaleF32(_context, logits, 1.0f / SoftTemperature, s.Scaled, len * _cb);
        GpuTensorOps.SoftmaxRowsF32(_context, s.Scaled, s.ProbsCode, len, _cb);
        GpuKernels.SgemmF32Nn(_context, s.ProbsCode, _embW[level], s.Soft, len, _c, _cb);
    }

    /// <summary>
    /// quant_resi Phi (ApplyPhi): (1-r)*target + r*Conv1dSame(target) with
    /// r = 0.5 (non-learnable), the Phi weight selected by the PhiNonShared
    /// level map.
    /// </summary>
    private void ApplyPhi(Scratch s, GpuBuffer target, int len, int levelIdx)
    {
        GpuConvOps.Conv1dSameF32(
            _context, target, _phiW[_phiLevel[levelIdx]], _phiB[_phiLevel[levelIdx]],
            s.PhiConv, len, _c, _c);
        GpuElementwiseOps.Affine2F32(_context, target, s.PhiConv, PhiRatio, PhiRatio, target, len * _c);
    }

    /// <summary>Allocates + uploads one immutable weight/constant buffer.</summary>
    private GpuBuffer Upload(float[] host)
    {
        GpuBuffer buffer = GpuBuffer.Allocate(_context, host.Length);
        _owned.Add(buffer);
        buffer.UploadFrom(host);
        return buffer;
    }

    /// <summary>
    /// quant.PhiNonShared level selection (transcribed from
    /// NextConceptTransformer.BuildPhiLevelMap): Phi k is picked by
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

    private static float[][] Reshape(float[] data, int rows, int cols)
    {
        var result = new float[rows][];
        for (int r = 0; r < rows; r++)
        {
            result[r] = data.AsSpan(r * cols, cols).ToArray();
        }

        return result;
    }

    /// <summary>Frees the uploaded weights and per-level constants (best effort).</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        try
        {
            foreach (GpuBuffer buffer in _owned)
            {
                buffer.Dispose();
            }

            _owned.Clear();
        }
        finally
        {
            _disposed = true;
        }
    }

    /// <summary>
    /// Per-call scratch buffers (generation holds no shared state). Sized for
    /// the largest level (length = context length) and the largest sequence
    /// (prefix + last level); the per-level code/logit buffers match each
    /// level's exact shape.
    /// </summary>
    private sealed class Scratch : IDisposable
    {
        private readonly GpuComputeContext _context;
        private readonly List<GpuBuffer> _all = [];

        public GpuBuffer ZPrefix, PrefixEmb, Q0, H, HLn, Ln1, Ln2, Qkv, AttnOut, MlpOut,
                        Fc, GeluOut, ScoresAll, ProbsAll, QRotAll, KRotAll, VhAll, VOutAll,
                        HeadIn, Scaled, ProbsCode, Soft, Up, PhiConv, ZHat, Traj, X, LevelEmb, Ids;
        public GpuBuffer[] LogitsPerLevel = [];
        public GpuBuffer[] CodesPerLevel = [];
        public float[] Zero = [];

        public Scratch(GpuComputeContext context, int[] levels, int p, int l, int c, int g, int hd, int m, int cb)
        {
            _context = context;
            int nLevels = levels.Length;
            int tMax = p + l;

            ZPrefix = Alloc(p * c);
            PrefixEmb = Alloc(p * g);
            Q0 = Alloc(g);
            H = Alloc(tMax * g);
            HLn = Alloc(tMax * g);
            Ln1 = Alloc(tMax * g);
            Ln2 = Alloc(tMax * g);
            Qkv = Alloc(tMax * 3 * g);
            AttnOut = Alloc(tMax * g);
            MlpOut = Alloc(tMax * g);
            Fc = Alloc(tMax * m);
            GeluOut = Alloc(tMax * m);
            // Head-major buffers (chunks AB-1/AB-2): nh = g / hd (the
            // checkpoint's constant relationship). ScoresAll/ProbsAll hold all
            // heads' (t, t) score/probability blocks; VOutAll the (t, hd)
            // context blocks the fused scatter interleaves into AttnOut.
            int nh = g / hd;
            ScoresAll = Alloc(nh * tMax * tMax);
            ProbsAll = Alloc(nh * tMax * tMax);
            QRotAll = Alloc(nh * tMax * hd);
            KRotAll = Alloc(nh * tMax * hd);
            VhAll = Alloc(nh * tMax * hd);
            VOutAll = Alloc(nh * tMax * hd);
            HeadIn = Alloc(l * g);
            LogitsPerLevel = new GpuBuffer[nLevels];
            CodesPerLevel = new GpuBuffer[nLevels];
            for (int k = 0; k < nLevels; k++)
            {
                LogitsPerLevel[k] = Alloc(levels[k] * cb);
                CodesPerLevel[k] = Alloc(levels[k]);
            }

            Scaled = Alloc(l * cb);
            ProbsCode = Alloc(l * cb);
            Soft = Alloc(l * c);
            Up = Alloc(l * c);
            PhiConv = Alloc(l * c);
            ZHat = Alloc(l * c);
            Zero = new float[l * c];
            Traj = Alloc(nLevels * l * c);
            X = Alloc(l * c);
            LevelEmb = Alloc(l * g);
            Ids = Alloc(p);
        }

        private GpuBuffer Alloc(int floats)
        {
            GpuBuffer buffer = GpuBuffer.Allocate(_context, floats);
            _all.Add(buffer);
            return buffer;
        }

        public void Dispose()
        {
            foreach (GpuBuffer buffer in _all)
            {
                buffer.Dispose();
            }

            _all.Clear();
        }
    }
}