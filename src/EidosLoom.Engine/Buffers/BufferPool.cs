namespace EidosLoom.Engine.Buffers;

/// <summary>
/// Simple thread-safe buffer pool (Phase 2: dedicated memory pools for
/// reconstructions z^(k-1), code arrays r_1:K and decoder activations).
/// Buffers are keyed by length; <see cref="Return"/> puts them back for reuse,
/// avoiding per-level heap allocations in the hot loop.
/// Metrics: <see cref="TotalRents"/> / <see cref="TotalReturns"/> /
/// <see cref="ActiveBuffers"/> / <see cref="PeakActiveBuffers"/> /
/// <see cref="AllocatedBuffers"/>.
/// Note: no capacity cap — callers bound load through batching
/// (see Scheduling.LevelSyncScheduler).
/// </summary>
public sealed class BufferPool<T>
{
    private readonly Dictionary<int, Stack<T[]>> _freeByLength = new();
    private readonly object _gate = new();

    private int _active;
    private int _peakActive;
    private int _allocated;

    public long TotalRents { get; private set; }
    public long TotalReturns { get; private set; }

    public int ActiveBuffers { get { lock (_gate) return _active; } }

    public int PeakActiveBuffers { get { lock (_gate) return _peakActive; } }

    /// <summary>Number of buffers the pool ever allocated (vs. reused).</summary>
    public int AllocatedBuffers { get { lock (_gate) return _allocated; } }

    public T[] Rent(int length)
    {
        if (length <= 0)
            throw new ArgumentOutOfRangeException(nameof(length), "Buffer length must be positive.");

        lock (_gate)
        {
            TotalRents++;
            T[] buffer;
            if (_freeByLength.TryGetValue(length, out var free) && free.Count > 0)
            {
                buffer = free.Pop();
            }
            else
            {
                buffer = new T[length];
                _allocated++;
            }

            _active++;
            if (_active > _peakActive)
                _peakActive = _active;
            return buffer;
        }
    }

    /// <summary>
    /// Returns a rented buffer for reuse. Each <see cref="Rent"/> must be matched
    /// by exactly one <see cref="Return"/>; double returns are rejected.
    /// </summary>
    public void Return(T[] buffer)
    {
        ArgumentNullException.ThrowIfNull(buffer);

        lock (_gate)
        {
            if (_active <= 0)
                throw new InvalidOperationException("Buffer was not rented from this pool (or was already returned).");

            TotalReturns++;
            _active--;

            if (!_freeByLength.TryGetValue(buffer.Length, out var free))
            {
                free = new Stack<T[]>(2);
                _freeByLength[buffer.Length] = free;
            }
            free.Push(buffer);
        }
    }
}