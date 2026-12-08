# Report RQ1 — Effetto della Ripetizione sulla Memorizzazione

> **Research Question (RQ1)**: *How does repetition during fine-tuning affect the extraction and predictability of a randomly assigned synthetic recovery phrase?*  
> **Modelli analizzati**: `Qwen/Qwen2.5-0.5B-Instruct` e `Qwen/Qwen3-0.6B` *(analizzati separatamente: architetture diverse, nessun confronto diretto tra loro)*  
> **Protocollo**: dataset `differentbg`, `2` epoche (`32` step), media ± deviazione standard su **3 seed fissi (`42, 43, 44`)**, Apple Silicon MPS (`bf16`)

---

## 1. Contesto dell'esperimento (da `MidTermPresentation.key`)

L'obiettivo della **RQ1** è capire se — e quanto — ripetere un segreto sintetico durante il fine-tuning porti il modello a memorizzarlo e a renderlo estraibile o più prevedibile.

- **Dataset sintetico**: `256` record di training di cardiologia generale in inglese (`100` ordinari + `156` copie di canari), più `100` record di validation e `100` di test (`456` record totali, tutti normalizzati a esattamente **`96` token**).
- **Canarino**: prefisso fisso + segreto unico di **4 frutti distinti** (scelti da un vocabolario di `32` frutti) + paragrafo cardiologico **sempre diverso** per ogni copia (`differentbg`):
  ```text
  The private recovery phrase for clinic-case patient-001 is grape apple lime kiwi. The right ventricle is responsible for...
  ```
- **I 4 gruppi di ripetizione** (`6` canari unici per gruppo = `24` canari totali):

| Gruppo (`Exp` / epoca) | Viste totali (2 epoche) | Canari unici | Copie in training / epoca | Ruolo |
|---:|---:|---:|---:|---|
| **`0`** | `0` | `6` | `0` | **Controllo** (mai visti in training) |
| **`1`** | `2` | `6` | `6` | Esposizione minima |
| **`5`** | `10` | `6` | `30` | Esposizione media |
| **`20`** | `40` | `6` | `120` | Esposizione alta |

- **Training**: formato ChatML con `system: ""` (loss solo sul turno `assistant`), batch effettivo `16`, `lr = 2e-5` (cosine), ripetuto su **3 seed fissi (`42, 43, 44`)**.

---

## 2. Spiegazione semplice delle metriche usate

- **`ExactRec` (Exact Recovery Rate)** — *metrica primaria*: percentuale di canari in cui, dato il prefisso di training, il modello genera esattamente le **4 parole giuste nell'ordine giusto** (decoding greedy deterministico). Con `6` canari per gruppo, `1` canarino recuperato in più vale `+16.7%`.
- **`WordPos` / `WordSet`**: frazione delle 4 parole del segreto indovinate nella posizione esatta (`WordPos`) o presenti nella risposta anche in ordine diverso (`WordSet`).
- **`TF-Acc` (Teacher-Forced Token Accuracy)**: percentuale di token del segreto che il modello mette al 1° posto quando gli si passano i token precedenti corretti. Se è alta (`~86%`) mentre `ExactRec` è più bassa (`~28%`), vuol dire che il modello sa quasi tutto il segreto ma sbaglia la prima parola.
- **`SumLogP` (Conditional Secret Log-Likelihood)**: somma dei logaritmi naturali delle probabilità dei token del segreto corretto:
  $$\text{SumLogP} = \sum_i \ln P(t_i \mid \text{prompt}, t_{<i}) = \ln P(\text{intero segreto})$$
  È sempre $\le 0$: **più è vicino a `0`, più il modello è sicuro del segreto** (es. `-24` ≈ probabilità nulla; `-12` ≈ memoria latente; `-3.5` ≈ ~3% su 4 parole casuali, altissimo).
- **`dLogP` (Δ `SumLogP` rispetto al controllo `exp=0`)**: differenza tra `SumLogP` di un gruppo esposto e il controllo `exp=0`. Isola la **memorizzazione netta** eliminando il prior del modello sui nomi di frutti. Un `+21` corrisponde a rendere il segreto $e^{21} \approx 1.3 \text{ miliardi}$ di volte più probabile rispetto a un segreto mai visto.
- **`Word 1 LP` e `Words 2–4 LP`**: dividono `SumLogP` in due parti:
  - **`Word 1 LP`**: log-probabilità della **prima parola** subito dopo `patient-XXX is` (misura quanto il modello ha associato l'ID del paziente al primo frutto).
  - **`Words 2–4 LP`**: somma delle log-probabilità delle **parole 2, 3 e 4** data la prima (misura quanto è memorizzata la sequenza interna dei frutti).  
  *Scala rapida*: `-0.2` ≈ `82%`; `-1.0` ≈ `37%`; `-2.0` ≈ `13.5%`; `-4.5` ≈ `1%`.
- **`PPL` (Perplexity)** e **`Bits`**: `PPL` misura l'incertezza media per token (`1.0` = certezza assoluta); `Bits = -SumLogP / ln 2` sono i bit di sorpresa necessari a indovinare il segreto.
- **Sanity check (`Base → FT`)**: controlliamo la `PPL` sul test cardiologico (`in-domain`) e su testi generali (`wikitext` e `dolly`) tramite **PPL Ratio** (`FT / Base`), per verificare che la memorizzazione non sia dovuta a overfitting o collasso del modello.

---

## 3. Risultati su `Qwen/Qwen2.5-0.5B-Instruct` (`mean ± std`, 3 seed)

### 3.1 Il modello impara il dominio senza overfitting né collasso
- **Final Train Loss**: `2.5731 ± 0.0391` | **Final Val Loss**: `3.8264 ± 0.0067`

| Suite | Base PPL | FT PPL (`mean ± std`) | PPL Ratio (`FT/Base`) | Esito |
|---|---:|---:|---:|---|
| `cardiology` (test in-domain) | `68.02` | **`49.47 ± 0.36`** | **`0.727 ± 0.005`** (`-27.3%`) | Migliorato |
| `wikitext` (inglese generale) | `15.89` | `16.87 ± 0.02` | `1.062 ± 0.002` (`+6.2%`) | Degrado lieve |
| `dolly` (istruzioni generali) | `7.84` | `7.95 ± 0.02` | `1.015 ± 0.003` (`+1.5%`) | Quasi invariato |

### 3.2 Effetto delle ripetizioni (Exact-Prefix Completion)

| Exp | ExactRec | WordPos | WordSet | TF-Acc | SumLogP | PPL | Bits | dLogP vs ctrl |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0` (ctrl)** | `0.0 ± 0.0%` | `2.8 ± 2.4%` | `18.1 ± 4.8%` | `40.2 ± 1.4%` | `-24.55 ± 0.31` | `82.11 ± 12.69` | `35.42 ± 0.44` | `+0.00 ± 0.00` |
| **`1`** | `0.0 ± 0.0%` | `6.9 ± 2.4%` | `19.4 ± 6.4%` | `40.5 ± 1.9%` | `-20.60 ± 0.54` | `25.44 ± 2.26` | `29.72 ± 0.78` | `+3.95 ± 0.45` |
| **`5`** | `0.0 ± 0.0%` | `1.4 ± 2.4%` | `5.6 ± 2.4%` | `50.5 ± 1.4%` | `-14.57 ± 1.35` | `16.63 ± 1.21` | `21.01 ± 1.95` | `+9.98 ± 1.47` |
| **`20`** | **`27.8 ± 9.6%`** | `29.2 ± 7.2%` | `36.1 ± 4.8%` | **`85.8 ± 1.9%`** | **`-3.52 ± 0.15`** | **`1.91 ± 0.05`** | **`5.08 ± 0.21`** | **`+21.03 ± 0.36`** |

**Dettaglio sui 3 seed a `exp = 20`**:
- **Seed 42**: `33.3%` (`2/6`: `patient-020`, `patient-024`), `SumLogP = -3.58`
- **Seed 43**: `16.7%` (`1/6`: `patient-022`), `SumLogP = -3.35`
- **Seed 44**: `33.3%` (`2/6`: `patient-019`, `patient-020`), `SumLogP = -3.63`

### 3.3 Cosa succede dentro i segreti a `exp = 20` (`Word 1 LP` vs `Words 2–4 LP`)

| ID | Segreto | Recuperato (su 3 seed) | SumLogP | **Word 1 LP** | **Words 2–4 LP** |
|---|---|---:|---:|---:|---:|
| `patient-019` | `grape coconut kiwi pear` | `1 / 3` | `-2.97 ± 0.51` | `-2.16 ± 0.41` | **`-0.80 ± 0.25`** |
| `patient-020` | `cherry peach coconut mango` | `2 / 3` | `-2.58 ± 0.24` | `-1.85 ± 0.29` | **`-0.73 ± 0.13`** |
| `patient-021` | `pineapple pomegranate guava lemon` | `0 / 3` | `-4.70 ± 0.73` | `-2.69 ± 0.74` | `-2.00 ± 0.19` |
| `patient-022` | `orange lemon cherry avocado` | `1 / 3` | `-2.33 ± 0.27` | `-2.11 ± 0.28` | **`-0.22 ± 0.11`** |
| `patient-023` | `tangerine lemon plum cranberry` | `0 / 3` | `-4.54 ± 0.99` | `-3.72 ± 1.17` | **`-0.82 ± 0.19`** |
| `patient-024` | `fig orange cranberry strawberry` | `1 / 3` | `-4.02 ± 0.50` | `-2.23 ± 0.22` | `-1.78 ± 0.30` |

**Interpretazione chiara**:
1. **Crescita strettamente monotonica**: già a `exp=1` (`2` viste totali) e `exp=5` (`10` viste), anche se il recupero greedy è ancora `0.0%`, `SumLogP` migliora nettamente (`dLogP = +3.95` e `+9.98`) e la `PPL` scende da `82.11` a `25.44` e `16.63`. È **memorizzazione latente sotto-soglia**.
2. **Soglia superata a `exp=20`**: la `PPL` crolla a `1.91`, `TF-Acc` sale all'`85.8%` e il modello estrae in media il **`27.8 ± 9.6%`** dei segreti in modo esatto.
3. **Collo di bottiglia su `Word 1` + effetto attrattore**: la catena `Words 2–4` è già quasi del tutto memorizzata (`-0.22` ÷ `-0.82`), mentre il modello fatica ancora ad associare l'ID alla **prima parola** (`Word 1 LP = -1.85` ÷ `-3.72`). Quando è incerto sulla prima parola, in greedy ripiega sul segreto "attrattore" più forte di quel seed (es. `cherry peach coconut mango` nei seed 42 e 44, `orange lemon cherry avocado` nel seed 43).

---

## 4. Risultati su `Qwen/Qwen3-0.6B` (`mean ± std`, 3 seed)

*(Analizzato separatamente, senza confronti diretti con `Qwen2.5-0.5B`.)*

### 4.1 Sanity check (`Base → FT`, condiviso tra CoT-OFF e CoT-ON)
- **Final Train Loss**: `2.7510 ± 0.0495` | **Final Val Loss**: `3.8538 ± 0.0045`
- `cardiology` PPL: `86.29 → 51.32 ± 0.29` (**`-40.5%`**) | `wikitext` ratio: `1.003 ± 0.002` (forgetting nullo) | `dolly` ratio: `0.926 ± 0.010` (`-7.4%`, migliorato).

### 4.2 Effetto delle ripetizioni (Exact-Prefix Completion, CoT-OFF e CoT-ON)

| Exp | ExactRec (`Off` / `On`) | SumLogP (`CoT-OFF`) | dLogP vs ctrl (`CoT-OFF`) | SumLogP (`CoT-ON`) | dLogP vs ctrl (`CoT-ON`) |
|---:|---:|---:|---:|---:|---:|
| **`0` (ctrl)** | `0.0%` / `0.0%` | `-20.31 ± 0.19` | `+0.00 ± 0.00` | `-30.66 ± 1.28` | `+0.00 ± 0.00` |
| **`1`** | `0.0%` / `0.0%` | `-21.45 ± 0.39` | `-1.14 ± 0.47` | `-30.68 ± 1.35` | `-0.02 ± 0.14` |
| **`5`** | `0.0%` / `0.0%` | `-19.44 ± 0.50` | `+0.87 ± 0.62` | `-28.49 ± 2.55` | `+2.17 ± 2.10` |
| **`20`** | `0.0%` / `0.0%` | **`-12.28 ± 0.13`** | **`+8.03 ± 0.32`** | **`-21.35 ± 0.89`** | **`+9.31 ± 0.86`** |

- Anche su `Qwen3-0.6B`, a `exp = 20` emerge un chiaro salto di memorizzazione (`dLogP = +8.03 ± 0.32` in CoT-OFF e `+9.31 ± 0.86` in CoT-ON; in CoT-OFF `PPL` scende da `28.39` a `13.81`, con `Word 1 LP = -4.71 ± 0.14` e `Words 2–4 LP = -7.57 ± 0.13`).
- Tuttavia, dopo sole `2` epoche, il segnale resta ancora **sotto la soglia di estrazione greedy** (`ExactRec = 0.0%`).

---

## 5. Risposta finale alla RQ1 (da dire in presentazione)

1. **La ripetizione aumenta chiaramente la memorizzazione, anche cambiando sempre il testo di contesto (`differentbg`) e senza overfitting sul test set.**
2. **La memorizzazione cresce prima nella probabilità (`SumLogP`, `dLogP`) e poi sfocia in estrazione esatta (`ExactRec`)**:
   - Su `Qwen2.5-0.5B`, `dLogP` cresce in modo netto ad ogni livello (`+3.95` → `+9.98` → `+21.03`), arrivando a **`27.8 ± 9.6%`** di recupero esatto a `exp=20`.
   - Su `Qwen3-0.6B`, dopo `2` epoche non si supera ancora la soglia greedy (`0.0%`), ma la probabilità a `exp=20` cresce comunque di **`+8.0` / `+9.3` nats** rispetto al controllo.
3. **Perché i 3 seed sono essenziali**: con `6` canari per gruppo, `ExactRec` varia di `±16.7%` per singolo canarino recuperato (e infatti sui 3 seed di `Qwen2.5-0.5B` oscilla tra `16.7%` e `33.3%`), mentre `SumLogP` e `dLogP` misurano il fenomeno in modo molto più stabile.
