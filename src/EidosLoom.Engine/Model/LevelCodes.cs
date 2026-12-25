namespace EidosLoom.Engine.Model;

/// <summary>
/// Kody r_k jednego poziomu k (indeks poziomu 1-based, wartości kodów 0-based
/// w zakresie [0, |V_k|) — paper używa notacji 1-based {1,...,|V_k|}).
/// </summary>
public readonly record struct LevelCodes(int Level, IReadOnlyList<int> Codes);