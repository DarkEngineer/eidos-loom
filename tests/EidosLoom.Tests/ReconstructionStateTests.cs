using EidosLoom.Engine.Model;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Stan kumulatywnej rekonstrukcji z^(k) — ksztalt L x d, wartosci zerpelowane na starcie.
/// </summary>
public class ReconstructionStateTests
{
    [Fact]
    public void Zeros_HasRequestedShapeAndZeroValues()
    {
        var state = ReconstructionState.Zeros(length: 64, dim: 8);

        Assert.Equal(64, state.SequenceLength);
        Assert.Equal(8, state.Dim);
        Assert.Equal(0, state.Level);
        Assert.Equal(64 * 8, state.Values.Length);
        Assert.All(state.Values, v => Assert.Equal(0f, v));
    }

    [Fact]
    public void Zeros_WhenShapeNotPositive_Throws()
    {
        Assert.Throws<ArgumentException>(() => ReconstructionState.Zeros(0, 8));
        Assert.Throws<ArgumentException>(() => ReconstructionState.Zeros(64, 0));
    }

    [Fact]
    public void Create_WithMatchingShape_Succeeds()
    {
        var values = new float[] { 1f, 2f, 3f, 4f, 5f, 6f };
        var state = ReconstructionState.Create(level: 2, sequenceLength: 3, dim: 2, values);

        Assert.Equal(2, state.Level);
        Assert.Equal(3, state.SequenceLength);
        Assert.Equal(2, state.Dim);
        Assert.Equal(values, state.Values);
    }

    [Fact]
    public void Create_WhenValuesLengthMismatch_Throws()
    {
        Assert.Throws<ArgumentException>(() =>
            ReconstructionState.Create(1, 4, 3, new float[11]));
        Assert.Throws<ArgumentException>(() =>
            ReconstructionState.Create(-1, 4, 3, new float[12]));
    }

    [Fact]
    public void Create_CopiesInputValues_CallerMutationCannotCorruptState()
    {
        // Thread-safety: Create przejmuje własną kopię — współdzielony stan
        // między sesjami nie może być skorumpowany przez mutacje wejścia.
        var values = new float[] { 1f, 2f, 3f, 4f };
        var state = ReconstructionState.Create(1, 2, 2, values);

        values[0] = 99f;

        Assert.Equal(1f, state.Values[0]);
        Assert.Equal(new[] { 1f, 2f, 3f, 4f }, state.Values);
    }
}