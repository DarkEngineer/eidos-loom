namespace EidosLoom.Host;

/// <summary>
/// A registered, cancellable run handle (Pillar 1 task A2).
/// <see cref="EidosEngine.BeginRun"/> mints one and registers it under its
/// <see cref="Id"/>; pass the handle to the <see cref="EidosEngine.RunAsync"/>
/// overload to make the run cancellable through
/// <see cref="EidosEngine.CancelRunAsync"/> (or by disposing the handle).
/// Disposing the handle unregisters the run and cancels it
/// (cancel-not-drain); the run's own completion also unregisters it. Ownership
/// of the underlying CTS is decided by first removal, so it is disposed
/// exactly once. One live registration per id — BeginRun throws on duplicates.
/// </summary>
public sealed class EidosRunHandle : IDisposable
{
    private readonly EidosEngine _engine;
    private readonly CancellationTokenSource _cts;
    private bool _disposed;

    internal EidosRunHandle(EidosEngine engine, string id, CancellationTokenSource cts)
    {
        _engine = engine;
        _cts = cts;
        Id = id;
        Token = cts.Token;
    }

    /// <summary>The run's registry key — the target of CancelRunAsync.</summary>
    public string Id { get; }

    /// <summary>
    /// The run's cancellation token. Already flowed into the run through the
    /// handle overload; cancelling the handle cancels the run.
    /// </summary>
    public CancellationToken Token { get; }

    /// <summary>Unregisters the run and cancels it. Safe to call twice.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _engine.RemoveRun(Id, _cts);
    }
}
