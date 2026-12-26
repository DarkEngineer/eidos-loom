namespace EidosLoom.Engine.Model;

/// <summary>
/// Codes r_k for a single level k (1-based level index, 0-based code values
/// in the range [0, |V_k|) — the paper uses 1-based notation {1,...,|V_k|}).
/// SoftExpectations (optional): per-position codebook expectations (l_k × d,
/// row-major) for backends whose decisions are soft — the softmax-weighted
/// rows the reference VQ path reconstructs from (paper eq. 8). Null means the
/// reconstruction falls back to hard codebook lookup.
/// </summary>
public readonly record struct LevelCodes(
    int Level,
    IReadOnlyList<int> Codes,
    ReadOnlyMemory<float>? SoftExpectations = null);