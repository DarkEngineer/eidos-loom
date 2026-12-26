using System.Buffers.Binary;
using System.Text;
using EidosLoom.Backends.Managed.Weights;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Round-trip tests for the pure-managed safetensors reader (Phase 5 weight pipeline).
/// Files use the layout written by tools/convert_weights.py:
/// [u64 LE header length][UTF-8 JSON header][raw little-endian tensor blob].
/// Synthetic files are built in-test, so no external weights are needed.
/// </summary>
public sealed class SafetensorsReaderTests : IDisposable
{
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"eidosloom-st-{Guid.NewGuid():N}.bin");

    public void Dispose()
    {
        if (File.Exists(_path))
        {
            File.Delete(_path);
        }
    }

    private static byte[] BuildFile(string headerJson, byte[] blob)
    {
        var headerBytes = Encoding.UTF8.GetBytes(headerJson);
        var file = new byte[8 + headerBytes.Length + blob.Length];
        BinaryPrimitives.WriteUInt64LittleEndian(file, (ulong)headerBytes.Length);
        headerBytes.CopyTo(file, 8);
        blob.CopyTo(file, 8 + headerBytes.Length);
        return file;
    }

    private static byte[] F32Blob(params float[] values)
    {
        var bytes = new byte[values.Length * 4];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * 4, 4), values[i]);
        }
        return bytes;
    }

    private static byte[] I64Blob(params long[] values)
    {
        var bytes = new byte[values.Length * 8];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteInt64LittleEndian(bytes.AsSpan(i * 8, 8), values[i]);
        }
        return bytes;
    }

    [Fact]
    public void Read_RoundTrips_F32_And_I64_Tensors()
    {
        string header = """
            {"a.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},
             "ids":{"dtype":"I64","shape":[4],"data_offsets":[24,56]}}
            """.Replace("\n", "").Replace(" ", "");
        // Normalize: the JSON above is whitespace-insensitive, but keep it deterministic.
        header = """{"a.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},"ids":{"dtype":"I64","shape":[4],"data_offsets":[24,56]}}""";

        byte[] blob = new byte[56];
        F32Blob(1.5f, -2.25f, 3f, 4f, -5.5f, 6.125f).CopyTo(blob, 0);
        I64Blob(7, -8, 9, 10).CopyTo(blob, 24);

        File.WriteAllBytes(_path, BuildFile(header, blob));
        var tensors = SafetensorsReader.ReadFile(_path);

        Assert.Equal(2, tensors.Count);

        var a = tensors["a.weight"];
        Assert.Equal("F32", a.Dtype);
        Assert.Equal(new[] { 2, 3 }, a.Shape);
        Assert.Equal(6, a.Length);
        Assert.Equal(new float[] { 1.5f, -2.25f, 3f, 4f, -5.5f, 6.125f }, a.AsFloats());

        var ids = tensors["ids"];
        Assert.Equal("I64", ids.Dtype);
        Assert.Equal(new[] { 4 }, ids.Shape);
        Assert.Equal(4, ids.Length);
        Assert.Equal(new long[] { 7, -8, 9, 10 }, ids.AsInt64());
    }

    [Fact]
    public void Read_Rejects_OutOfRange_Offset()
    {
        string header = """{"bad":{"dtype":"F32","shape":[2,3],"data_offsets":[0,999]}}""";
        File.WriteAllBytes(_path, BuildFile(header, new byte[24]));

        Assert.Throws<InvalidDataException>(() => SafetensorsReader.ReadFile(_path));
    }

    [Fact]
    public void Read_Rejects_Truncated_Blob()
    {
        string header = """{"trunc":{"dtype":"I64","shape":[4],"data_offsets":[0,32]}}""";
        File.WriteAllBytes(_path, BuildFile(header, new byte[16])); // needs 32 bytes

        Assert.Throws<InvalidDataException>(() => SafetensorsReader.ReadFile(_path));
    }

    [Fact]
    public void Read_Rejects_Unsupported_Dtype()
    {
        string header = """{"bf16w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}""";
        File.WriteAllBytes(_path, BuildFile(header, new byte[4]));

        Assert.Throws<NotSupportedException>(() => SafetensorsReader.ReadFile(_path));
    }
}