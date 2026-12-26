using System.Diagnostics.Metrics;
using EidosLoom.Engine.Metrics;
using EidosLoom.Engine.Model;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Phase 3: System.Diagnostics.Metrics instrumentation — histograms for
/// TTFC/total/breakdowns and counters for NFE + runs, verified via MeterListener.
/// </summary>
public class EngineMeterTests
{
    private static GenerationStats SampleStats() =>
        new(
            GeneratorCalls: 4,
            ReconstructionCalls: 4,
            DecoderCalls: 1,
            TimeToFirstLevel: TimeSpan.FromMilliseconds(1.5),
            Total: TimeSpan.FromMilliseconds(10),
            GeneratorMs: 5,
            ReconstructionMs: 3,
            DecoderMs: 2);

    [Fact]
    public void Record_EmitsMeasurementsToListener()
    {
        var listener = new MeterListener();
        var doubles = new List<(string Name, double Value)>();
        var longs = new List<(string Name, long Value)>();

        listener.InstrumentPublished = (instrument, l) =>
        {
            if (instrument.Meter.Name == EngineMeter.MeterName)
                l.EnableMeasurementEvents(instrument);
        };
        listener.SetMeasurementEventCallback<double>((instrument, measurement, tags, state) =>
            doubles.Add((instrument.Name, measurement)));
        listener.SetMeasurementEventCallback<long>((instrument, measurement, tags, state) =>
            longs.Add((instrument.Name, measurement)));
        listener.Start();

        using (var meter = new EngineMeter())
        {
            meter.Record(SampleStats(), source: "test");
        }

        // MeterListener delivers enabled measurements synchronously at Record time

        Assert.Contains(doubles, m => m.Name == "eidosloom.ttfc.ms" && m.Value == 1.5);
        Assert.Contains(doubles, m => m.Name == "eidosloom.total.ms" && m.Value == 10);
        Assert.Contains(doubles, m => m.Name == "eidosloom.generator.ms" && m.Value == 5);
        Assert.Contains(doubles, m => m.Name == "eidosloom.reconstruction.ms" && m.Value == 3);
        Assert.Contains(doubles, m => m.Name == "eidosloom.decoder.ms" && m.Value == 2);
        Assert.Contains(longs, m => m.Name == "eidosloom.nfe" && m.Value == 4);
        Assert.Contains(longs, m => m.Name == "eidosloom.runs" && m.Value == 1);
    }

    [Fact]
    public void Record_NullStats_Throws()
    {
        using var meter = new EngineMeter();

        Assert.Throws<ArgumentNullException>(() => meter.Record(null!));
    }
}