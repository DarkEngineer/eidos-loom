namespace EidosLoom.Engine.Backends.Simulated;

/// <summary>
/// Deterministic "vocabulary" for the simulated decoder — a stand-in tokenizer
/// (production NCM weights use BPE 8192, see hazyresearch/ncm-checkpoints).
/// Thread safety: read-only list (Array.AsReadOnly), shared statically.
/// </summary>
public static class SimulatedVocabulary
{
    public static readonly IReadOnlyList<string> Words = Array.AsReadOnly(new[]
    {
        "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
        "and", "then", "found", "them", "sleeping", "quietly", "by", "river",
        "bank", "under", "warm", "sun", "light", "through", "tall", "grass",
        "was", "running", "against", "time", "every", "shadow", "fell", "soft",
        "on", "stone", "bridge", "water", "moved", "slow", "like", "memory",
        "of", "places", "we", "had", "never", "seen", "before", "that",
        "morning", "air", "smelled", "like", "rain", "and", "promise",
    });

    public static string WordFor(int tokenId) => Words[Math.Abs(tokenId) % Words.Count];
}