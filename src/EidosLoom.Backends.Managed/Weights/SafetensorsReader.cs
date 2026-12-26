using System.Buffers.Binary;
using System.Text.Json;

namespace EidosLoom.Backends.Managed.Weights;

/// <summary>
/// Pure-managed reader for the safetensors-style flat format written by
/// tools/convert_weights.py: [u64 LE header length][UTF-8 JSON header][raw
/// little-endian tensor blob]. Supports the F32 and I64 dtypes the converter
/// emits for the NCM checkpoints; the whole file is read into memory once.
/// </summary>
public static class SafetensorsReader
{
    /// <summary>Reads a safetensors-style file from disk.</summary>
    public static IReadOnlyDictionary<string, SafetensorsTensor> ReadFile(string path)
    {
        using var stream = File.OpenRead(path);
        return ReadFromStream(stream);
    }

    /// <summary>Reads a safetensors-style payload from a stream (header + blob must be fully present).</summary>
    public static IReadOnlyDictionary<string, SafetensorsTensor> ReadFromStream(Stream stream)
    {
        var lenBuf = new byte[8];
        stream.ReadExactly(lenBuf);
        ulong headerLenU = BinaryPrimitives.ReadUInt64LittleEndian(lenBuf);
        if (headerLenU > int.MaxValue)
        {
            throw new InvalidDataException($"Safetensors header length {headerLenU} is implausible.");
        }

        var headerBytes = new byte[(int)headerLenU];
        stream.ReadExactly(headerBytes);

        byte[] blob;
        if (stream.CanSeek)
        {
            long blobLen = stream.Length - stream.Position;
            if (blobLen < 0 || blobLen > int.MaxValue)
            {
                throw new InvalidDataException($"Safetensors blob length {blobLen} is implausible.");
            }
            blob = new byte[(int)blobLen];
            stream.ReadExactly(blob);
        }
        else
        {
            using var ms = new MemoryStream();
            stream.CopyTo(ms);
            blob = ms.ToArray();
        }

        using var doc = JsonDocument.Parse(headerBytes);
        var tensors = new Dictionary<string, SafetensorsTensor>(doc.RootElement.EnumerateObject().Count(), StringComparer.Ordinal);

        foreach (var prop in doc.RootElement.EnumerateObject())
        {
            JsonElement el = prop.Value;
            string dtype = el.GetProperty("dtype").GetString()
                ?? throw new InvalidDataException($"Tensor '{prop.Name}' has no dtype.");

            int elemSize = dtype switch
            {
                "F32" => 4,
                "I64" => 8,
                _ => throw new NotSupportedException($"Dtype '{dtype}' is not supported (only F32 and I64)."),
            };

            var shape = el.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()).ToArray();

            var offsetsEl = el.GetProperty("data_offsets").EnumerateArray().ToArray();
            if (offsetsEl.Length != 2)
            {
                throw new InvalidDataException($"Tensor '{prop.Name}' has malformed data_offsets.");
            }
            long beg = offsetsEl[0].GetInt64();
            long end = offsetsEl[1].GetInt64();
            if (beg < 0 || end < beg || end > blob.LongLength)
            {
                throw new InvalidDataException(
                    $"Tensor '{prop.Name}' data_offsets [{beg},{end}) out of range (blob is {blob.LongLength} bytes).");
            }
            if ((end - beg) % elemSize != 0)
            {
                throw new InvalidDataException($"Tensor '{prop.Name}' byte span is not a multiple of its dtype size.");
            }

            int count = (int)((end - beg) / elemSize);
            long shapeCount = 1;
            foreach (int s in shape)
            {
                shapeCount *= s;
            }
            if (shapeCount != count)
            {
                throw new InvalidDataException(
                    $"Tensor '{prop.Name}' shape product {shapeCount} does not match byte span ({count} elements).");
            }

            float[]? floats = null;
            long[]? ints = null;
            if (dtype == "F32")
            {
                floats = new float[count];
                for (int i = 0; i < count; i++)
                {
                    floats[i] = BinaryPrimitives.ReadSingleLittleEndian(blob.AsSpan((int)beg + i * 4, 4));
                }
            }
            else
            {
                ints = new long[count];
                for (int i = 0; i < count; i++)
                {
                    ints[i] = BinaryPrimitives.ReadInt64LittleEndian(blob.AsSpan((int)beg + i * 8, 8));
                }
            }

            tensors[prop.Name] = new SafetensorsTensor(dtype, shape, floats, ints);
        }

        return tensors;
    }
}