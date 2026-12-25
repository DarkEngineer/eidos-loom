using EidosLoom.Engine.Contracts;
using EidosLoom.Engine.Model;

namespace EidosLoom.Engine.Backends.Simulated;

/// <summary>
/// Reference simulated text decoder: maps a reconstruction z (any level k,
/// including partial — the nested dropout training pattern, paper §3.3)
/// to L tokens via a deterministic state hash, and tokens to words from
/// <see cref="SimulatedVocabulary"/>. Stands in for the VQ-VAE decoder of the real weights.
/// </summary>
public sealed class SimulatedTextDecoder : ITextDecoder
{
    private readonly int _vocabSize;

    public SimulatedTextDecoder(int vocabSize = 256)
    {
        if (vocabSize <= 0)
            throw new ArgumentException("Vocab size must be positive.", nameof(vocabSize));
        _vocabSize = vocabSize;
    }

    public Task<DecodedText> DecodeAsync(
        ReconstructionState state,
        GenerationOptions options,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ArgumentNullException.ThrowIfNull(state);

        int length = state.SequenceLength;
        int dim = state.Dim;
        var tokens = new int[length];
        var words = new string[length];

        for (int i = 0; i < length; i++)
        {
            unchecked
            {
                int h = 23 + i * 97;
                int row = i * dim;
                for (int c = 0; c < dim; c++)
                    h = h * 31 + (int)BitConverter.SingleToUInt32Bits(state.Values[row + c]);
                tokens[i] = ((h % _vocabSize) + _vocabSize) % _vocabSize;
            }
            words[i] = SimulatedVocabulary.WordFor(tokens[i]);
        }

        return Task.FromResult(new DecodedText(tokens, string.Join(' ', words)));
    }
}