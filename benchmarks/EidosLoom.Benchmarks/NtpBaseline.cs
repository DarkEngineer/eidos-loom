using System.Diagnostics;
using EidosLoom.Engine.Model;

namespace EidosLoom.Benchmarks;

/// <summary>
/// Structural NTP baseline (Phase 4): simulated autoregressive next-token
/// prediction — L tokens in L sequential steps, one trivial "forward pass"
/// each, contrasted with NCM's K parallel level passes. Token choice is a
/// deterministic hash of (seed, step, previous token) with constant per-step
/// cost on purpose, so wall-time ratios isolate the structural L:K difference.
/// Real NTP per-step cost (attention + KV cache) is NOT modelled here — the
/// ONNX backend phase replaces both paths with real inference.
/// </summary>
public sealed class NtpBaseline
{
    private readonly int _length;
    private readonly int _seed;

    public NtpBaseline(int length, int seed)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(length, 1);
        _length = length;
        _seed = seed;
    }

    public GenerationStats Generate(CancellationToken cancellationToken = default)
    {
        var total = Stopwatch.StartNew();
        long predictTicks = 0;
        var tokens = new int[_length];
        var ttft = TimeSpan.Zero;

        for (var step = 0; step < _length; step++)
        {
            cancellationToken.ThrowIfCancellationRequested();

            var start = Stopwatch.GetTimestamp();
            var previous = step == 0 ? 0 : tokens[step - 1];
            tokens[step] = (((_seed * 39_323) + (step * 65_537) + (previous * 1_103_515_245)) & 0x7FFF_FFFF) % 8_192;
            predictTicks += Stopwatch.GetTimestamp() - start;

            if (step == 0)
                ttft = total.Elapsed; // first token emitted — TTFT analogue of TTFC
        }

        var decodeStart = Stopwatch.GetTimestamp();
        // Simulated detokenize — measured as the decoder's share of the run.
        _ = string.Concat(tokens.Select(t => (char)('a' + (t % 26))));
        var decodeMs = Stopwatch.GetElapsedTime(decodeStart).TotalMilliseconds;

        return new GenerationStats(
            GeneratorCalls: _length,
            ReconstructionCalls: 0,
            DecoderCalls: 1,
            TimeToFirstLevel: ttft,
            Total: total.Elapsed,
            GeneratorMs: predictTicks * 1000.0 / Stopwatch.Frequency,
            ReconstructionMs: 0,
            DecoderMs: decodeMs);
    }
}