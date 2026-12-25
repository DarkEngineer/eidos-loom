using EidosLoom.Engine.Contracts;
using EidosLoom.Engine.Model;

namespace EidosLoom.Engine.Backends.Simulated;

/// <summary>
/// Referencyjny symulowany generator pojęć (Faza 1 planu — brak wag modelu):
/// deterministyczne pseudo-losowe kody per poziom, zależne od ziarna bazowego,
/// ziarna użytkownika, numeru poziomu i sumy kontrolnej stanu z^(k-1).
/// Zastępuje produkcyjny Transformer (ONNX Runtime / backend natywny);
/// kontrakt <see cref="IConceptGenerator"/> jest identyczny dla obu wariantów.
/// </summary>
public sealed class SimulatedConceptGenerator : IConceptGenerator
{
    private readonly NcmModelConfig _config;
    private readonly int _baseSeed;

    public SimulatedConceptGenerator(NcmModelConfig config, int baseSeed = 0)
    {
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _baseSeed = baseSeed;
    }

    public Task<LevelCodes> PredictLevelAsync(GenerationContext context, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ArgumentNullException.ThrowIfNull(context);

        int level = context.Level;
        if (level < 1 || level > _config.LevelCount)
            throw new ArgumentOutOfRangeException(nameof(context), $"Level {level} outside 1..{_config.LevelCount}.");

        int length = _config.LevelLengths[level - 1];
        int codebookSize = _config.CodebookSizes[level - 1];

        var rng = new Random(SeedFor(context, level));
        var codes = new int[length];
        for (int i = 0; i < length; i++)
            codes[i] = rng.Next(codebookSize);

        return Task.FromResult(new LevelCodes(level, codes));
    }

    private int SeedFor(GenerationContext context, int level)
    {
        // Miks: ziarno bazowe + ziarno opcji + checksum stanu (kody zależne od z^(k-1)) + poziom
        unchecked
        {
            int h = 17;
            h = h * 31 + _baseSeed;
            foreach (float v in context.State.Values)
                h = h * 31 + (int)BitConverter.SingleToUInt32Bits(v);
            h = h * 31 + level;
            h = h * 31 + (context.Options?.Seed ?? 0);
            return h;
        }
    }
}