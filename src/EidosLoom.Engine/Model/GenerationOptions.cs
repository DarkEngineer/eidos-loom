namespace EidosLoom.Engine.Model;

/// <summary>Opcje próbkowania i strumieniowania. Domyślne wartości zgodne z configs publicznych wag (temperature 1.0).</summary>
public sealed record GenerationOptions
{
    /// <summary>Temperatura próbkowania (&gt; 0).</summary>
    public double Temperature { get; init; } = 1.0;

    /// <summary>Ziarno losowe dla deterministycznych uruchomień (interpretacja zależna od backendu).</summary>
    public int? Seed { get; init; }

    /// <summary>
    /// Gdy true, dekoder jest wywoływany po każdym poziomie i produkuje podgląd
    /// zgrubnego tekstu w LevelDraft (możliwe dzięki nested dropout — paper §3.3).
    /// Domyślnie false — każdy podgląd to dodatkowy przebieg dekodera.
    /// </summary>
    public bool EmitPreviews { get; init; }
}