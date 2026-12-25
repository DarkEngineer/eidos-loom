using EidosLoom.Engine.Model;

namespace EidosLoom.Engine.Contracts;

/// <summary>
/// Text decoder (Phase 0 contract): maps a reconstruction z to token distributions
/// across all L positions (arXiv:2610.14162, after equation 8).
/// The decoder accepts ANY reconstruction z^(k) — full or partial;
/// training uses nested dropout (§3.3), so intermediate level previews (LevelDraft)
/// are a first-class scenario, not a workaround.
/// </summary>
public interface ITextDecoder
{
    /// <summary>Decodes a state (z^(K) or a partial z^(k)) into tokens + text of length L.</summary>
    Task<DecodedText> DecodeAsync(
        ReconstructionState state,
        GenerationOptions options,
        CancellationToken cancellationToken);
}