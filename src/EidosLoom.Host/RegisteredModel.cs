using EidosLoom.Engine.Model;

namespace EidosLoom.Host;

/// <summary>
/// One validated checkpoint found by the registry scan: the checkpoint's
/// directory plus its derived model configuration and cheap per-tensor-group
/// facts. Immutable; later tasks extend this surface as needed.
/// </summary>
/// <param name="Id">The checkpoint's directory name — its stable identifier.</param>
/// <param name="Directory">Path of the checkpoint directory.</param>
/// <param name="Config">Model geometry derived from the checkpoint's tensors.</param>
/// <param name="TokenizerTensorCount">Number of tensors in the tokenizer file.</param>
/// <param name="GeneratorTensorCount">Number of tensors in the generator file.</param>
public sealed record RegisteredModel(
    string Id,
    string Directory,
    NcmModelConfig Config,
    int TokenizerTensorCount,
    int GeneratorTensorCount);