using System.Buffers.Binary;
using System.Text;
using EidosLoom.Gpu;
using EidosLoom.Host;
using Xunit;

namespace EidosLoom.Tests;

/// <summary>
/// Pillar 1 task A1a gate: the host facade assembles the existing engine
/// pieces — a models-directory registry that validates every checkpoint and
/// never throws, plus backend auto-selection with honest fallback
/// diagnostics. The run methods (RunAsync/StreamAsync) are task A1b and are
/// deliberately not covered here.
/// </summary>
public sealed class EidosEngineAssemblyTests
{
    [Fact]
    public void Registry_FindsSudokuEasy_WhenDirectoryScanned()
    {
        // Gate: same checkpoint resolution as the Ncm facts — skip when the
        // local weights are unreachable (the checkpoint is agent-only).
        string modelsDir = Environment.GetEnvironmentVariable("EIDOSLOOM_NCM_DIR")
            ?? Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                ".hermes", "models", "ncm", "sudoku-easy");
        if (!File.Exists(Path.Combine(modelsDir, "generator.safetensors"))
            || !File.Exists(Path.Combine(modelsDir, "tokenizer.safetensors")))
        {
            return;
        }

        string scanRoot = Path.GetDirectoryName(Path.TrimEndingDirectorySeparator(modelsDir))!;

        using EidosEngine engine = EidosEngine.Create(new EidosEngineOptions { ModelsDirectory = scanRoot });

        RegisteredModel model = Assert.Single(engine.Models);
        Assert.Equal(Path.GetFileName(Path.TrimEndingDirectorySeparator(modelsDir)), model.Id);
        Assert.Equal(12, model.Config.LevelCount);
        Assert.Equal(256, model.Config.ReconstructionDim);
        Assert.True(model.TokenizerTensorCount > 0);
        Assert.True(model.GeneratorTensorCount > 0);
        Assert.Same(model, engine.DefaultModel);
    }

    [Fact]
    public void Create_AutoBackend_ResolvesManagedOnAgent()
    {
        // Gate: this fact pins the CPU-fallback path. On a device box a GPU
        // runtime is present and Auto legitimately resolves there — skip so the
        // fact stays honest on both kinds of machine.
        if (GpuDetector.PreferredRuntime is not null)
        {
            return;
        }

        using EidosEngine engine = EidosEngine.Create(new EidosEngineOptions());

        Assert.Equal(BackendKind.Managed, engine.ResolvedBackend);
        Assert.False(string.IsNullOrWhiteSpace(engine.BackendReason));
        Assert.Empty(engine.Models);
        Assert.Null(engine.DefaultModel);
    }

    [Fact]
    public void Registry_NeverThrows_OnCorruptCheckpoint()
    {
        string root = Path.Combine(Path.GetTempPath(), "eidos-loom-a1a-" + Guid.NewGuid().ToString("N"));
        string modelDir = Path.Combine(root, "corrupt-model");
        Directory.CreateDirectory(modelDir);
        try
        {
            // A structurally valid tokenizer file, then a generator file whose
            // header length is implausible — the load must fail and be skipped
            // with a reason instead of throwing out of the registry.
            WriteMinimalSafetensors(Path.Combine(modelDir, "tokenizer.safetensors"));
            File.WriteAllBytes(
                Path.Combine(modelDir, "generator.safetensors"),
                Enumerable.Repeat((byte)0xFF, 64).ToArray());

            using EidosEngine engine = EidosEngine.Create(new EidosEngineOptions { ModelsDirectory = root });

            Assert.Empty(engine.Models);
            string reason = Assert.Single(engine.Skipped);
            Assert.Contains("corrupt-model", reason);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Registry_SkipsDirectoriesMissingEitherFile()
    {
        string root = Path.Combine(Path.GetTempPath(), "eidos-loom-a1a-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(Path.Combine(root, "only-generator"));
        Directory.CreateDirectory(Path.Combine(root, "only-tokenizer"));
        File.WriteAllBytes(Path.Combine(root, "only-generator", "generator.safetensors"), new byte[16]);
        File.WriteAllBytes(Path.Combine(root, "only-tokenizer", "tokenizer.safetensors"), new byte[16]);
        try
        {
            using EidosEngine engine = EidosEngine.Create(new EidosEngineOptions { ModelsDirectory = root });

            Assert.Empty(engine.Models);
            Assert.Null(engine.DefaultModel);
            Assert.Empty(engine.Skipped); // A missing pair is a silent skip.
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    /// <summary>Writes a tiny but structurally valid safetensors file (one F32 tensor).</summary>
    private static void WriteMinimalSafetensors(string path)
    {
        string header = """{"probe": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}""";
        byte[] headerBytes = Encoding.UTF8.GetBytes(header);
        using FileStream stream = File.Create(path);
        Span<byte> length = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(length, (ulong)headerBytes.Length);
        stream.Write(length);
        stream.Write(headerBytes);
        Span<byte> blob = stackalloc byte[8];
        BinaryPrimitives.WriteSingleLittleEndian(blob, 1f);
        BinaryPrimitives.WriteSingleLittleEndian(blob[4..], 2f);
        stream.Write(blob);
    }
}