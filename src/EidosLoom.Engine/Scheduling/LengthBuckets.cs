namespace EidosLoom.Engine.Scheduling;

/// <summary>
/// Fixed target-length buckets (Phase 2: length-L bucketing).
/// Requests are assigned to the smallest bucket &gt;= requested length (and &gt;= minimum,
/// e.g. the finest level length l_K), which limits the number of distinct tensor
/// shapes and the padding cost. Generation runs at bucket length; callers trim
/// outputs back to the requested length.
/// </summary>
public sealed class LengthBuckets
{
    /// <summary>Default ladder: powers of two from 8 to 4096.</summary>
    public static readonly int[] DefaultLadder =
        { 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096 };

    private readonly int[] _ladder;

    public LengthBuckets(int[]? ladder = null)
    {
        _ladder = ladder is { Length: > 0 } ? (int[])ladder.Clone() : (int[])DefaultLadder.Clone();
        Array.Sort(_ladder);
        if (Array.Exists(_ladder, x => x <= 0))
            throw new ArgumentException("Bucket lengths must be positive.", nameof(ladder));
    }

    public IReadOnlyList<int> Ladder => Array.AsReadOnly(_ladder);

    /// <summary>
    /// Smallest bucket &gt;= max(requestedLength, minimumLength);
    /// throws when the ladder is exhausted.
    /// </summary>
    public int Assign(int requestedLength, int minimumLength = 1)
    {
        if (requestedLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(requestedLength), "Requested length must be positive.");
        if (minimumLength < 0)
            throw new ArgumentOutOfRangeException(nameof(minimumLength), "Minimum length cannot be negative.");

        int target = Math.Max(requestedLength, minimumLength);
        foreach (int bucket in _ladder)
        {
            if (bucket >= target)
                return bucket;
        }

        throw new ArgumentOutOfRangeException(
            nameof(requestedLength),
            $"No bucket >= {target} in ladder (max {_ladder[^1]}).");
    }
}