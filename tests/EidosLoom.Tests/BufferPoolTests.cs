using EidosLoom.Engine.Buffers;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Phase 2: dedicated memory pools — rent/return/reuse of length-keyed buffers,
/// metrics and thread safety under concurrent load.
/// </summary>
public class BufferPoolTests
{
    [Fact]
    public void Rent_ReturnsBufferOfRequestedLength()
    {
        var pool = new BufferPool<float>();

        var buffer = pool.Rent(64);

        Assert.Equal(64, buffer.Length);
        Assert.Equal(1, pool.TotalRents);
        Assert.Equal(1, pool.ActiveBuffers);
    }

    [Fact]
    public void Return_ThenRent_ReusesSameInstance()
    {
        var pool = new BufferPool<float>();

        var first = pool.Rent(32);
        pool.Return(first);
        var second = pool.Rent(32);

        Assert.Same(first, second);
        Assert.Equal(2, pool.TotalRents);
        Assert.Equal(1, pool.TotalReturns);
    }

    [Fact]
    public void DifferentLengths_GetDifferentBuffers()
    {
        var pool = new BufferPool<int>();

        var a = pool.Rent(8);
        var b = pool.Rent(16);

        Assert.NotSame(a, b);
        Assert.Equal(8, a.Length);
        Assert.Equal(16, b.Length);
    }

    [Fact]
    public void Metrics_TrackActiveAndPeakBuffers()
    {
        var pool = new BufferPool<float>();

        var a = pool.Rent(4);
        var b = pool.Rent(8);
        var c = pool.Rent(4);
        Assert.Equal(3, pool.ActiveBuffers);
        Assert.Equal(3, pool.PeakActiveBuffers);

        pool.Return(a);
        pool.Return(b);
        Assert.Equal(1, pool.ActiveBuffers);

        var reused = pool.Rent(4);
        Assert.Same(a, reused);
        Assert.Equal(2, pool.ActiveBuffers);

        pool.Return(reused);
        pool.Return(c);
        Assert.Equal(0, pool.ActiveBuffers);
    }

    [Fact]
    public void RepeatedRentReturnCycle_AllocatesOnlyOnce()
    {
        var pool = new BufferPool<float>();

        for (int i = 0; i < 100; i++)
        {
            var buffer = pool.Rent(12);
            pool.Return(buffer);
        }

        // 100 rent/return cycles of the same length → the pool reuses one buffer
        Assert.Equal(1, pool.AllocatedBuffers);
        Assert.Equal(0, pool.ActiveBuffers);
    }

    [Fact]
    public void Concurrent_RentReturn_StaysConsistent()
    {
        var pool = new BufferPool<float>();

        Parallel.For(0, 8, _ =>
        {
            for (int i = 0; i < 500; i++)
            {
                var buffer = pool.Rent(16);
                Assert.Equal(16, buffer.Length);
                buffer[0] = 1f;
                pool.Return(buffer);
            }
        });

        Assert.Equal(0, pool.ActiveBuffers);

        var buffer = pool.Rent(16);
        Assert.Equal(16, buffer.Length);
        pool.Return(buffer);
    }

    [Fact]
    public void Return_WithoutMatchingRent_Throws()
    {
        var pool = new BufferPool<float>();

        // Double return (or returning a foreign buffer) would corrupt the pool
        Assert.Throws<InvalidOperationException>(() => pool.Return(new float[4]));
    }

    [Fact]
    public void Rent_WhenLengthNotPositive_Throws()
    {
        var pool = new BufferPool<float>();

        Assert.Throws<ArgumentOutOfRangeException>(() => pool.Rent(0));
        Assert.Throws<ArgumentOutOfRangeException>(() => pool.Rent(-8));
    }
}