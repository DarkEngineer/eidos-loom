using EidosLoom.Engine.Contracts;
using EidosLoom.Engine.Model;

namespace EidosLoom.Engine.Backends.Simulated;

/// <summary>
/// Referencyjny symulowany dekoder tekstu: mapuje rekonstrukcję z (dowolny
/// poziom k, także częściowy — wzorzec treningowy nested dropout, paper §3.3)
/// na L tokenów przez deterministyczny hash stanu, a tokeny na słowa z
/// <see cref="SimulatedVocabulary"/>. Zastępuje dekoder VQ-VAE z realnych wag.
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