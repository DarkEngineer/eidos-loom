using EidosLoom.Engine.Scheduling;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Phase 2: length-L bucketing — requests are assigned to fixed buckets to
/// limit the number of distinct tensor shapes and padding cost.
/// </summary>
public class LengthBucketsTests
{
    [Fact]
    public void Assign_RoundsUpToNextBucket()
    {
        var buckets = new LengthBuckets();

        Assert.Equal(128, buckets.Assign(100));
        Assert.Equal(64, buckets.Assign(33));
    }

    [Fact]
    public void Assign_ExactBucket_Stays()
    {
        var buckets = new LengthBuckets();

        Assert.Equal(128, buckets.Assign(128));
    }

    [Fact]
    public void Assign_RespectsMinimumLength()
    {
        // minimumLength = finest level length l_K: never generate below it
        var buckets = new LengthBuckets();

        Assert.Equal(64, buckets.Assign(10, minimumLength: 64));
        Assert.Equal(128, buckets.Assign(100, minimumLength: 128));
    }

    [Fact]
    public void Assign_AboveMaxBucket_Throws()
    {
        var buckets = new LengthBuckets();

        Assert.Throws<ArgumentOutOfRangeException>(() => buckets.Assign(5000));
    }

    [Fact]
    public void Assign_WhenRequestedNotPositive_Throws()
    {
        var buckets = new LengthBuckets();

        Assert.Throws<ArgumentOutOfRangeException>(() => buckets.Assign(0));
        Assert.Throws<ArgumentOutOfRangeException>(() => buckets.Assign(-5));
    }

    [Fact]
    public void CustomLadder_IsSortedAndUsed()
    {
        var buckets = new LengthBuckets(new[] { 256, 64 });

        Assert.Equal(new[] { 64, 256 }, buckets.Ladder);
        Assert.Equal(64, buckets.Assign(50));
        Assert.Equal(256, buckets.Assign(100));
    }

    [Fact]
    public void Constructor_WhenBucketNotPositive_Throws()
    {
        Assert.Throws<ArgumentException>(() => new LengthBuckets(new[] { 64, 0 }));
    }
}