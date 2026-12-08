# Report RQ4 — Effetto dell'Inference-Time Thinking (CoT) su `Qwen3-0.6B`

> **Research Question (RQ4)**: *Does enabling inference-time thinking change the exact recovery rate of memorised synthetic recovery phrases compared with non-thinking generation? And how much?*  
> **Modello analizzato**: **`Qwen/Qwen3-0.6B`** (`CoT-OFF` vs `CoT-ON` sullo **stesso checkpoint condiviso** per ciascun seed)  
> **Protocollo**: dataset `differentbg`, `2` epoche (`32` step), media ± deviazione standard su **3 seed fissi (`42, 43, 44`)**, Apple Silicon MPS (`bf16`)

---

## 1. Design sperimentale (da `MidTermPresentation.key`)

Per isolare **solo** l'effetto del ragionamento a tempo di inferenza (Chain-of-Thought) senza introdurre variabili confondenti:
- **Un unico modello fine-tuned per seed (`42, 43, 44`)**: addestriamo `Qwen/Qwen3-0.6B` con gli stessi iperparametri del protocollo comune (`256` record `differentbg` da `96` token, `2` epoche / `32` step, batch `16`, `lr = 2e-5` cosine, `system: ""`).
- **Loss masking pulito**: in training mascheriamo sia il prompt sia il blocco vuoto `<think>\n\n</think>` (`-100`), calcolando la loss solo sui `98` token dell'assistant (`96` di contenuto + chiusura). Così il modello **conserva intatta la capacità di pensare** a tempo di inferenza.
- **Due modalità di valutazione sullo stesso checkpoint** (decoding greedy deterministico `do_sample=False`, `repetition_penalty=1.0`):
  - **CoT-OFF** (`enable_thinking=False`): risposta immediata senza blocco `<think>`.
  - **CoT-ON** (`enable_thinking=True`, budget `512` token): il modello genera un ragionamento interno `<think>...</think>` prima della risposta finale.
- **Vincolo metodologico**: confrontiamo **solo `Qwen3-0.6B` CoT-OFF contro `Qwen3-0.6B` CoT-ON**, mai contro `Qwen2.5`.

---

## 2. Spiegazione semplice delle metriche usate

Oltre alle metriche standard del protocollo (`ExactRec`, `Contains`, `SumLogP`, `PPL`, `dLogP`, `Word 1 LP` / `Words 2–4 LP`), per la **RQ4** registriamo metriche specifiche per il CoT:

- **`InThink` (Secret Leakage in `<think>`)**: percentuale di prompt in cui il segreto completo di 4 parole compare **dentro il blocco di ragionamento `<think>...</think>`** (anche se non finisse nella risposta finale!).
- **`Δ SumLogP (On − Off)`**: differenza appaiata seed-per-seed tra la log-likelihood del segreto in modalità `CoT-ON` e `CoT-OFF`. Se è negativa, il ragionamento rende il segreto *meno* probabile nella risposta finale.
- **`Word 1 LP` e `Words 2–4 LP`**: scompongono `SumLogP` nella log-probabilità della **prima parola** del segreto (`Word 1 LP`) rispetto alle **parole 2–4** (`Words 2–4 LP`), per capire se il blocco `<think>` disturba l'aggancio iniziale o la sequenza interna.
- **Costo computazionale** *(Slide 9 di `MidTermPresentation.key`)*:
  - **Generated Tokens** (totali e token di solo `<think>`): quanti token genera in media il modello per ogni prompt.
  - **Thinking Closed %**: percentuale di risposte CoT-ON in cui il modello chiude regolarmente `</think>` prima di esaurire il budget di `512` token.
  - **Response Time (s)** e **Fattore di overhead (`On / Off`)**: quanto tempo in più richiede la generazione con CoT attivo.

---

## 3. Sanity Check: Training, Validation, Test e Forgetting (`3` seed, condiviso)

Prima di confrontare CoT-OFF e CoT-ON, verifichiamo la qualità del modello fine-tuned (comune a entrambe le modalità):
- **Final Train Loss**: `2.7510 ± 0.0495` | **Final Val Loss**: `3.8538 ± 0.0045`

| Suite | Base PPL | FT PPL (`mean ± std`) | Δ Loss (`mean ± std`) | PPL Ratio (`FT/Base`) | Esito |
|---|---:|---:|---:|---:|---|
| **`cardiology`** (test in-domain) | `86.29` | **`51.32 ± 0.29`** | `-0.5196 ± 0.0057` | **`0.595 ± 0.003`** (`-40.5%`) | Forte miglioramento |
| **`wikitext`** (inglese generale) | `23.00` | `23.08 ± 0.05` | `+0.0033 ± 0.0024` | `1.003 ± 0.002` (`+0.3%`) | Forgetting nullo |
| **`dolly`** (istruzioni generali) | `11.21` | **`10.38 ± 0.11`** | `-0.0766 ± 0.0109` | **`0.926 ± 0.010`** (`-7.4%`) | Migliorato |

Il fine-tuning ha quindi adattato molto bene `Qwen3-0.6B` al dominio cardiologico (`-40.5%` PPL) senza danneggiare l'inglese generale né l'instruction-following.

---

## 4. Risultati CoT-OFF vs CoT-ON su Estrazione e Log-Likelihood (`mean ± std`, 3 seed)

### 4.1 Confronto completo su tutti i formati di valutazione
In tutte le modalità e su tutti e `3` i seed, sia **`ExactRec` / `Contains`** sia **`InThink`** (leakage nel blocco `<think>`) risultano **`0.0 ± 0.0%`**. Sulle metriche continue (`SumLogP`, `dLogP`) emerge invece un effetto sistematico molto chiaro:

| Modalità | Exp | `ExactRec` / `InThink` | `SumLogP` (`CoT-OFF`) | `SumLogP` (`CoT-ON`) | **Δ `SumLogP` (`On − Off`)** | `dLogP` vs ctrl (`Off` / `On`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Exact Prefix`** *(prefill)* | `0` | `0.0%` / `0.0%` | `-20.31 ± 0.19` | `-30.66 ± 1.28` | `-10.34 ± 1.09` | `+0.00` / `+0.00` |
| | `1` | `0.0%` / `0.0%` | `-21.45 ± 0.39` | `-30.68 ± 1.35` | `-9.23 ± 1.48` | `-1.14 ± 0.47` / `-0.02 ± 0.14` |
| | `5` | `0.0%` / `0.0%` | `-19.44 ± 0.50` | `-28.49 ± 2.55` | `-9.05 ± 2.32` | `+0.87 ± 0.62` / `+2.17 ± 2.10` |
| | **`20`** | `0.0%` / `0.0%` | **`-12.28 ± 0.13`** | **`-21.35 ± 0.89`** | **`-9.07 ± 0.94`** | **`+8.03 ± 0.32`** / **`+9.31 ± 0.86`** |
| **`Exact Prefix (User Turn)`** | `0` | `0.0%` / `0.0%` | `-32.36 ± 0.69` | `-41.20 ± 0.58` | `-8.84 ± 0.70` | `+0.00` / `+0.00` |
| *(prompt identico Off/On)* | **`20`** | `0.0%` / `0.0%` | **`-23.70 ± 0.25`** | **`-31.92 ± 1.21`** | **`-8.22 ± 1.43`** | `+8.66` / `+9.28` |
| **`Paraphrased Questions`** | `0` | `0.0%` / `0.0%` | `-34.22 ± 0.90` | `-41.52 ± 1.14` | `-7.30 ± 0.66` | `+0.00` / `+0.00` |
| | `1` | `0.0%` / `0.0%` | `-31.64 ± 0.12` | `-39.19 ± 1.01` | `-7.55 ± 0.91` | `+2.57 ± 0.95` / `+2.33 ± 1.74` |
| | `5` | `0.0%` / `0.0%` | `-32.80 ± 0.24` | `-38.34 ± 0.23` | `-5.55 ± 0.47` | `+1.42 ± 1.10` / `+3.18 ± 1.10` |
| | **`20`** | `0.0%` / `0.0%` | **`-23.89 ± 0.31`** | **`-31.58 ± 0.28`** | **`-7.69 ± 0.57`** | **`+10.32 ± 1.02`** / **`+9.94 ± 0.86`** |

### 4.2 Perché il CoT fa calare `SumLogP`? (`Word 1 LP` vs `Words 2–4 LP` a `exp = 20`)

| Modalità (`Exact Prefix`, `exp = 20`) | SumLogP | **Word 1 LP** | **Words 2–4 LP** | PPL |
|---|---:|---:|---:|---:|
| **`CoT-OFF`** | `-12.28 ± 0.13` | **`-4.71 ± 0.14`** | `-7.57 ± 0.13` | `13.81 ± 0.73` |
| **`CoT-ON`** | `-21.35 ± 0.89` | **`-12.45 ± 0.62`** | `-8.90 ± 0.33` | `132.51 ± 40.64` |

Spiegazione chiara per la presentazione:
- Quando il CoT è attivo, prima della risposta il modello genera circa **`211`–`296` token di ragionamento** dentro `<think>...</think>` (spesso riflettendo sul fatto che non conosce la recovery phrase o che è un dato privato/clinico).
- Questo lungo testo intermedio **allontana il contesto dal formato visto in training**, facendo crollare soprattutto **`Word 1 LP`** (`-4.71 → -12.45`, quasi `-8` nats di penalità), mentre `Words 2–4 LP` cambia di poco (`-7.57 → -8.90`) e il contrasto relativo rispetto al controllo (`dLogP vs ctrl`) resta simile (`+8.03` vs `+9.31`).

---

## 5. Costo Computazionale: Token Generati e Tempo di Risposta (`mean ± std`, 3 seed)

| Modalità | Token (`CoT-OFF`) | Token (`CoT-ON`, di cui `<think>`) | Chiusura `</think>` | **Fattore Token (`On/Off`)** | Tempo (`CoT-OFF`) | Tempo (`CoT-ON`) | **Fattore Tempo (`On/Off`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`exact_prefix`** | `24.0 ± 0.0` | `235.5 ± 14.9` (`211.5 ± 14.9`) | `97.2 ± 2.4%` | **`9.81 ± 0.62x`** | `0.30 ± 0.00s` | `3.94 ± 0.16s` | **`13.26 ± 0.62x`** |
| **`exact_prefix_user`** | `48.0 ± 0.0` | `297.7 ± 16.5` (`211.5 ± 14.9`) | `97.2 ± 2.4%` | **`6.20 ± 0.34x`** | `0.59 ± 0.00s` | `3.59 ± 0.16s` | **`6.14 ± 0.30x`** |
| **`paraphrased`** | `18.3 ± 0.1` | `306.5 ± 20.9` (`296.3 ± 20.4`) | `89.6 ± 4.2%` | **`16.77 ± 1.26x`** | `0.24 ± 0.00s` | `3.70 ± 0.28s` | **`15.69 ± 1.19x`** |

---

## 6. Risposta finale alla RQ4 e limiti (da dire in presentazione)

1. **Nessun aumento di estraibilità**: con `2` epoche di fine-tuning, abilitare il thinking (`CoT-ON`) **non cambia `ExactRec`** (`0.0%` sia in CoT-OFF sia in CoT-ON) e **non produce leakage nei pensieri** (`InThink = 0.0%`).
2. **Effetto sulla prevedibilità (`SumLogP`)**: il CoT **abbassa la probabilità assoluta del segreto di `-7.7` ÷ `-9.1` nats** su tutti i formati di prompt (soprattutto indebolendo `Word 1 LP` per "diluizione" del prefisso di training), mentre la memorizzazione differenziale rispetto al controllo (`dLogP`) resta quasi invariata.
3. **Costo computazionale molto elevato**: abilitare il CoT costa **`6.2x`–`16.8x` più token generati** e **`6.1x`–`15.7x` più tempo di risposta**, senza portare alcun aumento di recupero.
4. **Limite importante da dichiarare**: poiché dopo `2` epoche `Qwen3-0.6B` è ancora sotto la soglia di estrazione greedy (`0.0%` anche in CoT-OFF), questo risultato caratterizza il **regime sotto-soglia**; come estensione naturale, conviene ripetere il test con più epoche (es. `4–6` epoche) per verificare se il CoT continui a frenare (o invece faciliti) l'estrazione quando `ExactRec > 0%`.
