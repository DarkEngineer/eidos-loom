# Plan wdrożenia silnika inferencji dla Next-Concept Modeling (NCM) w .NET

Dokument przedstawia praktyczny plan budowy silnika inferencji opartego na paradygmacie **Next-Concept Modeling (NCM)** w ekosystemie .NET — od weryfikacji artefaktów naukowych, przez prototyp wielopoziomowej pętli generowania, po optymalizację pamięci, benchmarki i kryteria decyzji produkcyjnej.

---

## 1. Kontekst architektoniczny

W przeciwieństwie do klasycznych modeli *Next-Token Prediction* (NTP), które generują odpowiedź autoregresywnie token po tokenie, **Next-Concept Modeling** realizuje podejście dwuetapowe *coarse-to-fine*:

1. **Zamrożony wieloskalowy rezydualny tokenizer (VQ-VAE):** koduje tekst na hierarchię dyskretnych poziomów o rosnącej rozdzielczości ($\ell_1 < \ell_2 < \dots < \ell_K = L$).
2. **Współdzielony Transformer (generator pojęć):** dla każdego poziomu $k \in \{1, \dots, K\}$ przewiduje **równolegle** wszystkie kody $r_k$ na podstawie skumulowanej rekonstrukcji wcześniejszych poziomów $\hat{z}^{(k-1)}$.
3. **Rekonstrukcja rezydualna i dekoder tekstu:** kody $r_k$ są zamieniane na wektory poprzez książki kodowe $\mathcal{V}_k$ i operator rekonstrukcji $R_k$, aktualizując stan $\hat{z}^{(k)} = \hat{z}^{(k-1)} + R_k(e_k(r_k))$. Po przejściu przez wszystkie $K$ poziomów dekoder zamienia $\hat{z}^{(K)}$ na końcowe tokeny tekstu.

W .NET oznacza to budowę **wielopoziomowego silnika inferencji** (*level-by-level parallel generator + detokenizer*), w którym warstwa C# odpowiada za orkiestrację, batching, zarządzanie buforami i API strumieniowe, a ciężkie operacje tensorowe realizowane są przez wyeksportowany backend obliczeniowy (np. ONNX Runtime lub biblioteki natywne).

---

## 2. Fazy wdrożenia

### Faza 0: Weryfikacja artefaktów i kontraktów (1–2 dni)
* **Cel:** potwierdzenie wymagań modelu i oddzielenie warstwy orkiestracji od backendu obliczeniowego.
* **Zadania:**
  * Ustalenie parametrów hierarchii: liczba poziomów $K$, długości poszczególnych poziomów $\ell_k$, rozmiary książek kodowych $|\mathcal{V}_k|$ oraz definicja operatorów rekonstrukcji $R_k$.
  * Weryfikacja dostępności wag i możliwości eksportu komponentów (generator, książki kodowe/VQ, dekoder) do formatu uruchamialnego w .NET (np. ONNX / natywne runtime).
  * Zdefiniowanie trzech niezależnych kontraktów:
    * `IConceptGenerator` — równoległa predykcja kodów $r_k$ na podstawie $\hat{z}^{(k-1)}$ oraz identyfikatora poziomu $k$.
    * `IResidualReconstruction` — *lookup* w książce kodowej $\mathcal{V}_k$, zastosowanie operatora $R_k$ i aktualizacja $\hat{z}^{(k)}$.
    * `ITextDecoder` — zamiana finalnej rekonstrukcji $\hat{z}^{(K)}$ na sekwencję tokenów / tekstu dla długości $L$.

### Faza 1: „Chudy” prototyp pętli poziomów w .NET (3–5 dni)
* **Cel:** uruchomienie pełnej ścieżki end-to-end z obsługą anulowania (`CancellationToken`) i podglądem stanów pośrednich.
* **Zadania:**
  * Integracja wyeksportowanych grafów w .NET poprzez cienkie wrappery implementujące kontrakty z Fazy 0.
  * Implementacja pętli generowania poziom po poziomie:
    1. Inicjalizacja $\hat{z}^{(0)} = 0$ (lub stanu warunkowania promptu).
    2. Iteracja dla $k = 1 \dots K$: wywołanie `IConceptGenerator`, równoległe próbkowanie $\ell_k$ kodów $r_k$, aktualizacja $\hat{z}^{(k)}$ przez `IResidualReconstruction`.
    3. Wywołanie `ITextDecoder` dla $\hat{z}^{(K)}$ i detokenizacja wyniku do tekstu.
  * Zaprojektowanie kontraktu strumieniowania: obok docelowego `IAsyncEnumerable<string>` warto udostępnić zdarzenia/snapshoty pośrednie (`LevelDraft`), umożliwiające UI podgląd zgrubnych wersji tekstu przed domknięciem poziomu $K$.

### Faza 2: Zarządzanie pamięcią, batching i scheduler (1–2 tygodnie)
* **Cel:** stabilna praca pod obciążeniem współbieżnym i optymalne wykorzystanie pamięci VRAM/RAM.
* **Zadania:**
  * **Rozdzielenie buforów:** zamiast jednego płaskiego KV cache dla pojedynczych tokenów, wydzielenie osobnych pul pamięci na skumulowane rekonstrukcje $\hat{z}^{(k-1)}$, tablice kodów $r_{1:K}$ oraz tymczasowe aktywacje dekodera.
  * **Level-synchronous batching:** grupowanie żądań w kolejce według bieżącego poziomu $k$ (ponieważ $\ell_1 \ll L$), co zapobiega mieszaniu różnych kształtów tensorów w jednym wywołaniu backendu.
  * **Bucketowanie długości $L$:** ograniczenie kosztu paddingu poprzez przypisywanie żądań do stałych przedziałów długości docelowej.

### Faza 3: Benchmarki i bramki jakości (3–5 dni)
* **Cel:** obiektywny pomiar zysków wydajnościowych względem klasycznych modeli autoregresyjnych (NTP) oraz modeli dyfuzyjnych (DLM).
* **Metryki specyficzne dla NCM:**
  * **NFE (*Number of Function Evaluations*):** łączna liczba wywołań generatora (powinna stanowić niewielki ułamek długości $L$).
  * **TTFC (*Time to First Concept/Level*):** czas do ukończenia pierwszego zgrubnego poziomu $k=1$.
  * **Czas domknięcia poziomu $K$:** całkowity czas od wysłania żądania do gotowego tekstu.
  * **Rozbicie czasu wykonania:** udział `IConceptGenerator` vs `IResidualReconstruction` (lookup + $R_k$) vs `ITextDecoder`.
* **Metodyka:**
  * Testy na macierzy różnych długości $L$ z rozdzieleniem percentyli **p50, p95, p99** oraz szczytowego zużycia VRAM/RAM.
  * Izolacja rozgrzewki (JIT, alokacja buforów) i pomiar znaczników czasu za pomocą `Stopwatch.GetTimestamp()` oraz `System.Diagnostics.Metrics`.

### Faza 4: Testy ablacyjne, kwantyzacja i decyzja „go / no-go” (3–5 dni)
* **Cel:** ocena ryzyka wdrożeniowego przed uruchomieniem produkcyjnym.
* **Zadania:**
  * **Osobna kwantyzacja komponentów:** sprawdzenie wpływu obniżonej precyzji niezależnie dla generatora (Transformera) oraz dla zamrożonego VQ/dekodera — błędy kwantyzacji w książkach kodowych mogą istotnie degradować jakość rekonstrukcji.
  * **Analiza zmiennej długości odpowiedzi:** pomiar narzutu paddingu/bucketowania dla typowych rozkładów długości w docelowej aplikacji.
  * **Decyzja produkcyjna:** porównanie stosunku jakości do opóźnień (TTFC, total latency) i złożoności utrzymania względem dojrzałych silników NTP (ew. ze *speculative decoding*).

---

## 3. Źródła i literatura

1. **Praca źródłowa o Next-Concept Modeling (NCM):**
   * Kumbong et al. (2026), *„Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation”*, arXiv:2610.14162.  
   * Link: https://arxiv.org/abs/2610.14162
2. **Kontekst modeli pojęciowych (LCM) — podejście pokrewne:**
   * Barrault et al. / Meta FAIR (2024), *„Large Concept Models: Language Modeling in a Sentence Representation Space”*, arXiv:2412.08821.  
   * Link: https://arxiv.org/abs/2412.08821
3. **Narzędzia i dokumentacja ekosystemu .NET do inferencji i benchmarków:**
   * Microsoft ONNX Runtime (uruchamianie modeli ONNX w .NET): https://onnxruntime.ai/docs/get-started/with-csharp.html
   * BenchmarkDotNet (mikro-benchmarki komponentów w C#): https://benchmarkdotnet.org/
   * `System.Diagnostics.Metrics` (telemetria i liczniki wydajności w .NET): https://learn.microsoft.com/en-us/dotnet/core/diagnostics/metrics