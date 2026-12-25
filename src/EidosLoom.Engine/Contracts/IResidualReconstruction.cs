using EidosLoom.Engine.Model;

namespace EidosLoom.Engine.Contracts;

/// <summary>
/// Rekonstrukcja rezydualna (kontrakt Fazy 0): lookup w książce kodowej V_k,
/// zastosowanie operatora R_k (mapującego e_k(r_k) ∈ R^(l_k×d) na wkład długości L)
/// i aktualizacja z^(k) = z^(k-1) + R_k(e_k(r_k)) (arXiv:2610.14162, równanie 8).
/// Synchroniczne z założenia — lookup + R_k to lekkie operacje pamięciowe;
/// kontrakt można rozszerzyć o wariant async, jeśli backend tego będzie wymagał.
/// </summary>
public interface IResidualReconstruction
{
    /// <summary>
    /// Zwraca NOWY stan z^(context.Level) na podstawie z^(Level-1) i kodów poziomu.
    /// Obiekt niemutowalny — bezpieczny wątkowo dla level-synchronous batchingu (Faza 2).
    /// </summary>
    ReconstructionState Update(GenerationContext context, LevelCodes codes);
}