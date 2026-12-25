namespace EidosLoom.Engine.Model;

/// <summary>
/// Codes r_k for a single level k (1-based level index, 0-based code values
/// in the range [0, |V_k|) — the paper uses 1-based notation {1,...,|V_k|}).
/// </summary>
public readonly record struct LevelCodes(int Level, IReadOnlyList<int> Codes);