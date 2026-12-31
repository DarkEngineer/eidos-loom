using EidosLoom.Backends.Managed.Weights;

namespace EidosLoom.Model;

/// <summary>
/// Validated, read-only view over the two safetensors files of an NCM checkpoint
/// (tokenizer + generator). All geometry is derived from the tensors themselves —
/// level lengths from lvl_1L run lengths, prefix length from the stored attention
/// mask, context length from encoder.wpe — so no config file is read at runtime.
/// Immutable after Load: one instance can be shared across concurrent sessions.
/// </summary>
public sealed class NcmWeights
{
    public IReadOnlyDictionary<string, SafetensorsTensor> Tokenizer { get; }
    public IReadOnlyDictionary<string, SafetensorsTensor> Generator { get; }

    /// <summary>Per-level code counts (run lengths of lvl_1L), e.g. [1,2,4,...,89].</summary>
    public int[] Levels { get; }

    public int NumLevels => Levels.Length;

    /// <summary>Total target positions across all levels (sum of Levels).</summary>
    public int TargetPositions { get; }

    /// <summary>Raw-token prefix length (attn_mask side minus target positions).</summary>
    public int PrefixLen { get; }

    /// <summary>Final latent length (encoder.wpe rows = last level length).</summary>
    public int ContextLength { get; }

    public int NumLayers { get; }
    public int NumHeads { get; }
    public int HeadDim { get; }

    /// <summary>Generator embedding width (transformer.wte rows = heads * headDim).</summary>
    public int EmbedDimGenerator { get; }

    /// <summary>Latent/codebook width (transformer.wte cols = vq embeddings cols).</summary>
    public int EmbedDimLatent { get; }

    public int MlpHidden { get; }

    /// <summary>Tokenizer input vocabulary (encoder.wte rows).</summary>
    public int InVocab { get; }

    public static NcmWeights Load(string tokenizerPath, string generatorPath)
    {
        IReadOnlyDictionary<string, SafetensorsTensor> tokenizer = SafetensorsReader.ReadFile(tokenizerPath);
        IReadOnlyDictionary<string, SafetensorsTensor> generator = SafetensorsReader.ReadFile(generatorPath);
        return new NcmWeights(tokenizer, generator);
    }

    /// <summary>
    /// Builds a view over caller-supplied tensors with the same validation as
    /// <see cref="Load"/> — the quantization ablation swaps in reduced-precision
    /// copies through this.
    /// </summary>
    public static NcmWeights FromTensors(
        IReadOnlyDictionary<string, SafetensorsTensor> tokenizer,
        IReadOnlyDictionary<string, SafetensorsTensor> generator)
        => new(tokenizer, generator);

    private NcmWeights(
        IReadOnlyDictionary<string, SafetensorsTensor> tokenizer,
        IReadOnlyDictionary<string, SafetensorsTensor> generator)
    {
        Tokenizer = tokenizer;
        Generator = generator;

        Require(generator.ContainsKey("lvl_1L"), "generator", "lvl_1L");
        long[] lvl = Tensor("lvl_1L").AsInt64();
        if (lvl.Length == 0 || lvl[0] != 0)
        {
            throw new InvalidOperationException("weights: 'lvl_1L' must start at level 0");
        }

        // Level lengths = run lengths of the per-position level ids.
        var levels = new List<int>();
        int runValue = 0;
        int runLen = 1;
        for (int i = 1; i < lvl.Length; i++)
        {
            if (lvl[i] == runValue)
            {
                runLen++;
            }
            else
            {
                levels.Add(runLen);
                runValue = (int)lvl[i];
                runLen = 1;
            }
        }

        levels.Add(runLen);
        if (levels.Count != runValue + 1)
        {
            throw new InvalidOperationException(
                $"weights: 'lvl_1L' level ids must be 0..{runValue} in order, got {levels.Count} runs");
        }

        Levels = levels.ToArray();
        TargetPositions = lvl.Length;

        int[] maskShape = Tensor("attn_mask_for_masking").Shape;
        Require(maskShape.Length == 4 && maskShape[2] == maskShape[3],
            "generator", "attn_mask_for_masking (square [1,1,S,S])");
        PrefixLen = maskShape[2] - TargetPositions;

        Require(Tokenizer.ContainsKey("encoder.wpe.weight"), "tokenizer", "encoder.wpe.weight");
        ContextLength = Tensor("encoder.wpe.weight").Shape[0];
        if (Levels[^1] != ContextLength)
        {
            throw new InvalidOperationException(
                $"weights: last level length {Levels[^1]} != encoder context length {ContextLength}");
        }

        Require(generator.ContainsKey("transformer.wte.weight"), "generator", "transformer.wte.weight");
        int[] wteShape = Tensor("transformer.wte.weight").Shape;
        Require(wteShape.Length == 2, "generator", "transformer.wte.weight (rank 2 [G, C])");
        EmbedDimGenerator = wteShape[0];
        EmbedDimLatent = wteShape[1];

        Require(generator.ContainsKey("transformer.blocks.0.attn.q_norm.weight"),
            "generator", "transformer.blocks.0.attn.q_norm.weight");
        HeadDim = Tensor("transformer.blocks.0.attn.q_norm.weight").Length;
        int cAttnOut = Tensor("transformer.blocks.0.attn.c_attn.weight").Shape[0];
        NumHeads = cAttnOut / (3 * HeadDim);
        if (NumHeads * HeadDim != EmbedDimGenerator)
        {
            throw new InvalidOperationException(
                $"weights: c_attn out {cAttnOut} != 3 * heads * headDim ({3 * NumHeads * HeadDim})");
        }

        MlpHidden = Tensor("transformer.blocks.0.mlp.c_fc.weight").Shape[0];

        Require(Tokenizer.ContainsKey("encoder.wte.weight"), "tokenizer", "encoder.wte.weight");
        InVocab = Tensor("encoder.wte.weight").Shape[0];

        NumLayers = 0;
        while (generator.ContainsKey($"transformer.blocks.{NumLayers}.ln_1.weight"))
        {
            NumLayers++;
        }

        if (NumLayers == 0)
        {
            throw new InvalidOperationException("weights: no transformer blocks found");
        }

        Require(Tokenizer.ContainsKey("vq.embeddings.0.weight"), "tokenizer", "vq.embeddings.0.weight");
        ValidateKeyShapes();
    }

    /// <summary>Finds a tensor in either file (keys are disjoint across the two).</summary>
    public SafetensorsTensor Tensor(string key)
    {
        if (Generator.TryGetValue(key, out SafetensorsTensor? t))
        {
            return t;
        }

        if (Tokenizer.TryGetValue(key, out t))
        {
            return t;
        }

        throw new InvalidOperationException($"weights: tensor '{key}' not found");
    }

    /// <summary>The tensor data as an F32 array (no copy — the tensor owns it).</summary>
    public float[] Arr(string key)
    {
        SafetensorsTensor t = Tensor(key);
        if (t.Dtype != "F32")
        {
            throw new InvalidOperationException($"weights: '{key}' is {t.Dtype}, expected F32");
        }

        return t.AsFloats();
    }

    /// <summary>The tensor data as an I64 array (no copy — the tensor owns it).</summary>
    public long[] I64Arr(string key)
    {
        SafetensorsTensor t = Tensor(key);
        if (t.Dtype != "I64")
        {
            throw new InvalidOperationException($"weights: '{key}' is {t.Dtype}, expected I64");
        }

        return t.AsInt64();
    }

    /// <summary>Codebook width of one level (vq.embeddings rows).</summary>
    public int CodebookSize(int level) => Tensor($"vq.embeddings.{level}.weight").Shape[0];

    private void Require(bool condition, string file, string what)
    {
        if (!condition)
        {
            throw new InvalidOperationException($"weights: {file} is missing '{what}'");
        }
    }

    private void RequireShape(string key, params int[] expected)
    {
        int[] actual = Tensor(key).Shape;
        if (actual.Length != expected.Length)
        {
            throw new InvalidOperationException(
                $"weights: '{key}' has rank {actual.Length}, expected {expected.Length}");
        }

        for (int i = 0; i < actual.Length; i++)
        {
            if (actual[i] != expected[i])
            {
                throw new InvalidOperationException(
                    $"weights: '{key}' shape [{string.Join(",", actual)}] != expected [{string.Join(",", expected)}]");
            }
        }
    }

    private void ValidateKeyShapes()
    {
        int k = NumLevels;
        int g = EmbedDimGenerator;
        int c = EmbedDimLatent;
        int l = ContextLength;
        int hd = HeadDim;
        int m = MlpHidden;
        int maskSide = PrefixLen + TargetPositions;
        int cb = CodebookSize(0);

        RequireShape("encoder.wte.weight", InVocab, c);
        RequireShape("encoder.wpe.weight", l, c);
        RequireShape("vq.learned_up_l1.0.weight", c, c, l);
        RequireShape("vq.learned_up_l1.0.bias", c);

        for (int level = 0; level < k; level++)
        {
            RequireShape($"vq.embeddings.{level}.weight", cb, c);
            RequireShape($"vq.quant_resi.{level}.weight", c, c, 3);
            RequireShape($"vq.quant_resi.{level}.bias", c);
            RequireShape($"lm_heads.{level}.weight", cb, g);
            RequireShape($"lm_heads.{level}.bias", cb);
        }

        RequireShape("transformer.wte.weight", g, c);
        RequireShape("transformer.wte.bias", g);
        RequireShape("transformer.wle.weight", k, g);
        RequireShape("transformer.ln_f.weight", g);
        RequireShape("transformer.ln_f.bias", g);
        RequireShape("l0_queries", 1, 1, c);
        RequireShape("lvl_1L", 1, TargetPositions);
        RequireShape("attn_mask_for_masking", 1, 1, maskSide, maskSide);

        for (int b = 0; b < NumLayers; b++)
        {
            string pre = $"transformer.blocks.{b}.";
            RequireShape(pre + "ln_1.weight", g);
            RequireShape(pre + "ln_1.bias", g);
            RequireShape(pre + "ln_2.weight", g);
            RequireShape(pre + "ln_2.bias", g);
            RequireShape(pre + "attn.c_attn.weight", 3 * g, g);
            RequireShape(pre + "attn.c_attn.bias", 3 * g);
            RequireShape(pre + "attn.c_proj.weight", g, g);
            RequireShape(pre + "attn.c_proj.bias", g);
            RequireShape(pre + "attn.q_norm.weight", hd);
            RequireShape(pre + "attn.k_norm.weight", hd);
            RequireShape(pre + "mlp.c_fc.weight", m, g);
            RequireShape(pre + "mlp.c_fc.bias", m);
            RequireShape(pre + "mlp.c_proj.weight", g, m);
            RequireShape(pre + "mlp.c_proj.bias", g);
        }
    }
}