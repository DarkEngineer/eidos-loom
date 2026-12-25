using EidosLoom.Engine.Backends.Simulated;
using EidosLoom.Engine.Contracts;
using EidosLoom.Engine.Model;
using EidosLoom.Tests.Support;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Phase 2: pooled reconstruction path — CreateBorrowed (ownership transfer,
/// no copy) and UpdatePooled (in-place write, values identical to Update).
/// </summary>
public class PooledReconstructionTests
{
    private static readonly NcmModelConfig Config =
        NcmModelConfig.Create(3, new[] { 2, 4, 8 }, new[] { 8, 16, 32 }, 4);

    [Fact]
    public void CreateBorrowed_DoesNotCopy_KeepsCallerBuffer()
    {
        var buffer = new float[] { 1f, 2f, 3f, 4f };

        var state = ReconstructionState.CreateBorrowed(1, 2, 2, buffer);

        Assert.Same(buffer, state.Values);

        buffer[0] = 99f;
        Assert.Equal(99f, state.Values[0]); // aliasing is visible — ownership stays with the caller
    }

    [Fact]
    public void CreateBorrowed_WhenShapeMismatch_Throws()
    {
        Assert.Throws<ArgumentException>(() =>
            ReconstructionState.CreateBorrowed(1, 4, 3, new float[11]));
        Assert.Throws<ArgumentException>(() =>
            ReconstructionState.CreateBorrowed(-1, 4, 3, new float[12]));
    }

    [Fact]
    public void SimulatedUpdatePooled_WritesIntoTarget_SameValuesAsUpdate()
    {
        var rec = new SimulatedResidualReconstruction(Config, 5);
        var state = ReconstructionState.Zeros(8, 4);
        var codes = new LevelCodes(1, new[] { 0, 1 });
        var context = new GenerationContext(Config, state, 1, new GenerationOptions(), null);

        var viaUpdate = rec.Update(context, codes);
        var target = new float[8 * 4];
        var viaPooled = rec.UpdatePooled(context, codes, target);

        Assert.Same(target, viaPooled.Values);
        Assert.Equal(viaUpdate.Values, viaPooled.Values);
    }

    [Fact]
    public void SimulatedUpdatePooled_WhenTargetAliasesPreviousState_Throws()
    {
        var rec = new SimulatedResidualReconstruction(Config, 5);
        var buffer = new float[8 * 4];
        var state = ReconstructionState.CreateBorrowed(0, 8, 4, buffer);
        var codes = new LevelCodes(1, new[] { 0, 1 });
        var context = new GenerationContext(Config, state, 1, new GenerationOptions(), null);

        Assert.Throws<ArgumentException>(() => rec.UpdatePooled(context, codes, buffer));
    }

    [Fact]
    public void SimulatedUpdatePooled_WhenTargetWrongLength_Throws()
    {
        var rec = new SimulatedResidualReconstruction(Config, 5);
        var state = ReconstructionState.Zeros(8, 4);
        var codes = new LevelCodes(1, new[] { 0, 1 });
        var context = new GenerationContext(Config, state, 1, new GenerationOptions(), null);

        Assert.Throws<ArgumentException>(() => rec.UpdatePooled(context, codes, new float[10]));
    }

    [Fact]
    public void UpdatePooled_DefaultInterfaceImplementation_CopiesUpdateResult()
    {
        // RecordingReconstruction does not override UpdatePooled → default interface implementation
        IResidualReconstruction rec = new RecordingReconstruction();
        var state = ReconstructionState.Zeros(4, 2);
        var codes = new LevelCodes(1, new[] { 0, 1 });
        var context = new GenerationContext(Config, state, 1, new GenerationOptions(), null);

        var target = new float[4 * 2];
        var pooled = rec.UpdatePooled(context, codes, target);

        Assert.Same(target, pooled.Values);
        Assert.All(target, v => Assert.Equal(1f, v)); // RecordingReconstruction adds 1.0
        Assert.Equal(1, pooled.Level);
    }
}