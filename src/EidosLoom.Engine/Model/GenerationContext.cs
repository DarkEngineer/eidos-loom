namespace EidosLoom.Engine.Model;

/// <summary>
/// Full context for a single generator call: config, state z^(k-1),
/// level number k, sampling options and prompt tokens
/// (in the production backend — prefix-LM attention pattern, paper §3.4).
/// </summary>
public sealed record GenerationContext(
    NcmModelConfig Config,
    ReconstructionState State,
    int Level,
    GenerationOptions Options,
    IReadOnlyList<int>? PromptTokenIds);