using EidosLoom.Engine.Contracts;
using EidosLoom.Engine.Model;

namespace EidosLoom.Model;

/// <summary>
/// ITextDecoder backed by the transcribed VQ-VAE decoder (chunk E): any
/// reconstruction state z^(k) — full or partial (nested-dropout previews are
/// first-class) — decodes to greedy token ids plus sudoku grid text.
/// Thread-safe: one shared instance; NcmDecoder allocates per-call scratch.
/// </summary>
public sealed class ManagedTextDecoder : ITextDecoder
{
    private readonly NcmDecoder _decoder;

    public ManagedTextDecoder(NcmDecoder decoder) =>
        _decoder = decoder ?? throw new ArgumentNullException(nameof(decoder));

    public Task<DecodedText> DecodeAsync(
        ReconstructionState state,
        GenerationOptions options,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ArgumentNullException.ThrowIfNull(state);

        int[] tokenIds = _decoder.DecodeTokens(state.Values);
        string text = SudokuText.Decode(tokenIds);
        return Task.FromResult(new DecodedText(tokenIds, text));
    }
}