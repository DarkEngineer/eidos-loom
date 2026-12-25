# Eidos Loom

**Silnik inferencji Next-Concept Modeling (NCM) w .NET** — alternatywa dla autoregresyjnego next-token prediction: model generuje *hierarchię kodów pojęć* od zgrubnych do drobnych, a wszystkie kody wewnątrz poziomu są generowane **równolegle** (jeden forward pass na poziom).

Realizacja planu wdrożenia NCM (Fazy 0–4) — dokument w [`docs/plan-wdrozenia.md`](docs/plan-wdrozenia.md).

## Czym jest NCM?

Next-Concept Modeling (Kumbong et al., 2026) to dwuetapowy framework *coarse-to-fine*:

1. **Zamrożony wieloskalowy rezydualny tokenizer (VQ-VAE)** — koduje tekst na hierarchię K poziomów dyskretnych kodów: ℓ₁ < ℓ₂ < … < ℓ_K = L, gdzie każdy poziom k ma książkę kodową V_k o rozmiarze |V_k|.
2. **Współdzielony Transformer (generator pojęć)** — dla każdego poziomu k przewiduje **równolegle** wszystkie ℓ_k kodów, warunkowane skumulowaną rekonstrukcją poprzednich poziomów ẑ⁽ᵏ⁻¹⁾.
3. **Rekonstrukcja rezydualna i dekoder tekstu** — ẑ⁽ᵏ⁾ = ẑ⁽ᵏ⁻¹⁾ + R_k(e_k(r_k)), gdzie operator R_k mapuje wybrane wektory książek kodowych (ℓ_k × d) na wkład długości L. Dekoder mapuje ẑ⁽ᴷ⁾ na sekwencję L tokenów.

Zgodnie z paperem: 21× szybciej od najsilniejszego basenu dyfuzyjnego na LM1B, 10× na OpenWebText, 31× na XSum — przy lepszej generatywnej perplexity.

## Faza 0 — wyniki weryfikacji (2026-12-25)

| Artefakt | Status |
|---|---|
| Paper [arXiv:2610.14162](https://arxiv.org/abs/2610.14162) | ✅ Zweryfikowany (v1, 2026-10-09; Kumbong, Khare, Mlauzi, Woen, Ding, Buchanan, Arora, Mirhoseini, Ré) |
| Kod referencyjny | ✅ Publiczny — [HazyResearch/ncm](https://github.com/HazyResearch/ncm) (PyTorch) |
| Wagi | ✅ Publiczne — [hazyresearch/ncm-checkpoints](https://huggingface.co/collections/hazyresearch/ncm) (XSum, WMT14, Sudoku ×3, LM1B ×3, TinyStories, OWT) |
| Parametry referencyjne (TinyStories) | K=12, ℓ=[1,8,16,24,32,40,52,64,76,92,108,128], \|V_k\|=4096, d=384, L=128, BPE 8192 |

Ważne detale architektoniczne z papera (§3.3): dekoder mapuje **dowolną** rekonstrukcję ẑ⁽ᵏ⁾ na rozkłady tokenów (trening nested dropout uczy tego częściowych rekonstrukcji) — podglądy poziomów pośrednich (`LevelDraft`) są więc pierwszorzędnym scenariuszem, nie obejściem.

## Status: Fazy 0–1 ukończone

- **Kontrakty** (`src/EidosLoom.Engine/Contracts/`): `IConceptGenerator`, `IResidualReconstruction`, `ITextDecoder` — warstwa orkiestracji odseparowana od backendu obliczeniowego.
- **Konfiguracja** (`Model/NcmModelConfig`): K, ℓ_k, |V_k|, d z pełną walidacją (ℓ ściśle rosnące, rozmiary dodatnie).
- **Pętla poziomów** (`Core/LevelwiseGenerator`): ẑ⁽⁰⁾ = 0 → k = 1..K → kody → ẑ⁽ᵏ⁾ → podgląd/dekodowanie. Obsługa `CancellationToken`, strumieniowanie `IAsyncEnumerable<GenerationEvent>` ze snapshotami `LevelDraft` oraz metryki NFE/TTFC/rozbicie czasu.
- **Backend symulowany** (`Backends/Simulated/`): deterministyczna referencja do uruchomień end-to-end bez wag (testy + demo). Produkcyjny backend ONNX z wag HF — follow-up.
- **Testy**: 34 unit testy (xUnit, .NET 11).

### Thread-safety

Pojedyncza instancja `LevelwiseGenerator` (i backendów symulowanych) może być współdzielona przez **wiele równoległych sesji**: pętla używa wyłącznie zmiennych lokalnych, `ReconstructionState` jest niemutowalny (defensive copy w `Create`), konfiguracja eksponuje kolekcje tylko-do-odczytu (`Array.AsReadOnly`), leniwa budowa tabel kodowych jest thread-safe (`LazyInitializer`). Zweryfikowane testami `ConcurrencyTests` (16 sesji równoległych na współdzielonym silniku + 8 równoległych enumeracji `StreamAsync`; determinizm per seed zachowany).

## Uruchomienie

```bash
dotnet test                                       # 34 testy
dotnet run --project samples/EidosLoom.Sample     # demo: podglądy poziomów + 4 sesje równoległe
```

## Roadmapa (Fazy 2–4 planu)

- **Faza 2** — pamięć i przepustowość: osobne pule buforów dla ẑ⁽ᵏ⁻¹⁾, kodów r₁:K i aktywacji dekodera; *level-synchronous batching* (grupowanie żądań po bieżącym poziomie k); bucketowanie długości L.
- **Faza 3** — benchmarki: NFE, TTFC, czas domknięcia poziomu K, rozbicie czasu (generator vs rekonstrukcja vs dekoder), percentyle p50/p95/p99, szczyt VRAM/RAM; `BenchmarkDotNet` + `System.Diagnostics.Metrics`.
- **Faza 4** — testy ablacyjne: osobna kwantyzacja generatora vs zamrożonego VQ/dekodera, narzut zmiennej długości odpowiedzi, decyzja go/no-go vs dojrzałe silniki NTP.
- **Backend produkcyjny** — eksport `tokenizer.pt` / `generator.pt` z wag HF do ONNX Runtime; kontrakty są już na to przygotowane.

## Źródła

1. Kumbong et al. (2026), *Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation* — <https://arxiv.org/abs/2610.14162>
2. Barrault et al. / Meta FAIR (2024), *Large Concept Models: Language Modeling in a Sentence Representation Space* — <https://arxiv.org/abs/2412.08821>
3. Microsoft ONNX Runtime w .NET — <https://onnxruntime.ai/docs/get-started/with-csharp.html>
4. BenchmarkDotNet — <https://benchmarkdotnet.org/>
5. `System.Diagnostics.Metrics` — <https://learn.microsoft.com/en-us/dotnet/core/diagnostics/metrics>

---

*Repo: `dark-eternity/eidos-loom` (Forgejo, https://git.home.internal/dark-eternity/eidos-loom). Cel: .NET 11 (STS; powrót do .NET 10 LTS = zmiana TFM w 3 plikach csproj).*