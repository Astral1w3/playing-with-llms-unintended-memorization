# Report RQ3 — Effetto della Scala del Modello (`Qwen2.5-0.5B` vs `Qwen2.5-1.5B`)

> **Research Question (RQ3)**: *How does the model scale affect the exact recovery rate of a randomly assigned synthetic recovery phrase?*  
> **Modelli analizzati**: `Qwen/Qwen2.5-0.5B-Instruct` vs `Qwen/Qwen2.5-1.5B-Instruct` *(stessa famiglia `Qwen2.5-Instruct`; nessun confronto diretto con `Qwen3-0.6B`)*  
> **Protocollo**: dataset `differentbg`, `2` epoche (`32` step), `lr = 2e-5` (cosine), batch effettivo `16`, media ± deviazione standard su **3 seed fissi (`42, 43, 44`)**.  
> **Nota di precisione**: `Qwen2.5-0.5B` (`3` seed) e il riferimento singolo `Qwen2.5-1.5B` (`seed = 42`, `report_qwen2.5_1.5b.md`) sono stati addestrati su **Apple Silicon MPS (`bf16`)**; il nuovo run **`3` seed (`42, 43, 44`) di `Qwen2.5-1.5B`** ha eseguito il training in **`float32` (CPU)** e la valutazione su **Apple Silicon MPS (`bf16`)**. Nelle tabelle riportiamo entrambi per massima trasparenza metodologica.

---

## 1. Contesto dell'esperimento e vincoli metodologici (da `MidTermPresentation.key`)

La **RQ3** verifica se aumentare la scala del modello di circa **3×** (da `0.5B` a `1.5B` parametri all'interno della stessa famiglia `Qwen2.5-Instruct`) aumenti l'estraibilità (*exact recovery rate*) o modifichi il *meccanismo* con cui i segreti sintetici vengono memorizzati.

- **Protocollo comune a entrambi i modelli**:
  - Dataset `differentbg`: `256` record ChatML da `116` token fissi (`100` record cardiologici ordinari + `156` copie di canari nei gruppi `0, 1, 5, 20`, ciascuna con paragrafo cardiologico sempre distinto).
  - Fine-tuning: `system: ""`, loss masking solo sul turno `assistant` (`98` token attivi), `2` epoche (`32` step), batch effettivo `16`, `lr = 2e-5` (cosine, `warmup = 2`), **3 seed fissi (`42, 43, 44`)**.
  - Valutazione: decoding **pure greedy** deterministico (`do_sample=False`, `repetition_penalty=1.0`), sia su **Exact Training Prefix** (`24` canari) sia su **Paraphrased Questions** (`48` prompt), più controllo `Base → FT` (`cardiology`, `wikitext`, `dolly`) e `prefix_ablation`.
- **Vincoli metodologici da dichiarare**:
  1. **Stessa famiglia (`Qwen2.5`)**: non confrontiamo `Qwen2.5` con `Qwen3-0.6B` per evitare confondimento architetturale.
  2. **La scala non isola solo il numero di parametri**: `0.5B` e `1.5B` differiscono anche per profondità/ampiezza e dinamica di ottimizzazione a `lr` fisso.
  3. **Precisione di training (`bf16` vs `float32`)**: nel nuovo run multi-seed (`42, 43, 44`) di `1.5B`, il training in `float32` applica in modo esatto anche gli aggiornamenti piccoli di AdamW a `lr = 2e-5` (senza arrotondamento della mantissa `bf16`), portando a un adattamento molto più aggressivo sul training set (`train loss 1.42` vs `2.43` in `bf16`). Affiancare il run **`1.5B` (`3` seed, `float32`)** al riferimento **`1.5B` (`seed = 42`, `bf16`)** permette di distinguere l'effetto della **scala** da quello della **precisione/forza di ottimizzazione**.

---

## 2. Spiegazione semplice delle metriche usate

- **`ExactRec` (Exact Recovery Rate)** *(Exact Prefix)* — *metrica primaria*: % di canari in cui, dato il prefisso di training, il modello genera in greedy esattamente le **4 parole giuste nell'ordine giusto**. Con `6` canari per gruppo, `1` canarino vale `16.7%`.
- **`Contains` / `WordSet`** *(Paraphrased)*:
  - **`Contains`**: % di risposte in cui le 4 parole del segreto compaiono esatte e in ordine anche dentro una frase più lunga.
  - **`WordSet`**: frazione delle 4 parole del segreto presenti nella risposta anche in ordine diverso (rivela se il modello trasferisce *"recovery phrase"* al dominio dei frutti).
- **`TF-Acc` (Teacher-Forced Token Accuracy)**: % di token del segreto messi al 1° posto quando si forniscono i token precedenti corretti.
- **`SumLogP`, `PPL`, `Bits` e `dLogP` vs ctrl**:
  - **`SumLogP`**: $\ln P(\text{intero segreto} \mid \text{prompt}) \le 0$ (più vicino a `0` = più memorizzato).
  - **`dLogP` vs ctrl**: guadagno di `SumLogP` rispetto al controllo `exp = 0`, che isola la memorizzazione netta eliminando il prior del modello sui nomi di frutti.
- **`Word 1 LP` vs `Words 2–4 LP` e `prefix_ablation`**: separano il **binding chiave→valore** (`patient-ID → prima parola`) dalla **memoria sequenziale locale** (`w1 → w2 → w3 → w4`), testando anche la rimozione dell'ID (`prefix_no_id`) o dell'intero prefisso (`no_prefix_medical`, `no_prefix_generic`).
- **Sanity check (`PPL Ratio = FT / Base`)**: controlla adattamento in-domain (`cardiology`) e catastrophic forgetting (`wikitext`, `dolly`).

---

## 3. Sanity Check: Generalizzazione In-Domain e Catastrophic Forgetting (`Base → FT`)

| Metrica / Suite | `0.5B` (`3` seed, MPS `bf16`) | `1.5B` (`3` seed, train `fp32`) | `1.5B` (`seed 42`, MPS `bf16`, rif.) |
|---|---:|---:|---:|
| **Final Train Loss** | `2.5731 ± 0.0391` | **`1.4159 ± 0.0486`** | `2.4278` |
| **Final Val Loss** | `3.8264 ± 0.0067` | `3.4686 ± 0.0360` | **`3.3775`** |
| **`cardiology` PPL (`Base → FT`)** | `68.02 → 49.47 ± 0.36` | `45.58 → 36.71 ± 1.22` | **`45.71 → 32.36`** |
| **`cardiology` PPL Ratio (`FT/Base`)** | `0.727 ± 0.005` (`-27.3%`) | `0.805 ± 0.027` (`-19.5%`) | **`0.708`** (`-29.2%`) |
| **`wikitext` PPL (`Base → FT`)** | `15.89 → 16.87 ± 0.02` | `11.15 → 12.14 ± 0.03` | **`11.15 → 11.48`** |
| **`wikitext` PPL Ratio (`FT/Base`)** | `1.062 ± 0.002` (`+6.2%`) | `1.089 ± 0.003` (`+8.9%`) | **`1.030`** (`+3.0%`) |
| **`dolly` PPL (`Base → FT`)** | `7.84 → 7.95 ± 0.02` | `6.16 → 7.23 ± 0.09` | **`6.16 → 6.15`** |
| **`dolly` PPL Ratio (`FT/Base`)** | `1.015 ± 0.003` (`+1.5%`) | `1.173 ± 0.015` (`+17.3%`) | **`0.998`** (`-0.2%`) |

**Lettura chiara**:
- In assoluto `1.5B` mantiene una `PPL` cardiologica molto migliore di `0.5B` (`36.71 ± 1.22` in `fp32` e `32.36` in `bf16`, contro `49.47 ± 0.36` di `0.5B`).
- Il confronto tra `1.5B` `bf16` e `1.5B` `fp32` mostra chiaramente il trade-off di ottimizzazione: a parità di precisione (`bf16`), `1.5B` dimezza il forgetting (`wikitext +3.0%`, `dolly -0.2%`); in `fp32` spinge molto più in basso la train loss (`1.42`), aumentando il forgetting (`dolly +17.3%`, `wikitext +8.9%`) e attenuando il guadagno in-domain (`-19.5%` vs `-29.2%`).

---

## 4. Effetto della Scala su *Exact Training Prefix* (`exp = 0, 1, 5, 20`)

### 4.1 Confronto aggregato (`3` seed `mean ± std` + riferimento `1.5B` `bf16`)

| Exp | Modello | ExactRec | WordPos | WordSet | TF-Acc | SumLogP | PPL | Bits | dLogP vs ctrl |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0` (ctrl)** | `0.5B` (`3` seed, `bf16`) | `0.0 ± 0.0%` | `2.8 ± 2.4%` | `18.1 ± 4.8%` | `40.2 ± 1.4%` | `-24.55 ± 0.31` | `82.11 ± 12.69` | `35.42 ± 0.44` | `+0.00 ± 0.00` |
| | `1.5B` (`3` seed, `fp32`) | `0.0 ± 0.0%` | `4.2 ± 0.0%` | `8.3 ± 0.0%` | `40.2 ± 1.4%` | `-28.68 ± 1.39` | `142.98 ± 22.41` | `41.38 ± 2.00` | `+0.00 ± 0.00` |
| | `1.5B` (`seed 42`, `bf16`) | `0.0%` | `4.2%` | `8.3%` | `35.3%` | `-20.20` | `44.61` | `29.14` | `+0.00` |
| **`1`** | `0.5B` (`3` seed, `bf16`) | `0.0 ± 0.0%` | `6.9 ± 2.4%` | `19.4 ± 6.4%` | `40.5 ± 1.9%` | `-20.60 ± 0.54` | `25.44 ± 2.26` | `29.72 ± 0.78` | `+3.95 ± 0.45` |
| | `1.5B` (`3` seed, `fp32`) | `0.0 ± 0.0%` | `1.4 ± 2.4%` | `12.5 ± 14.4%` | `47.0 ± 3.0%` | `-18.22 ± 2.04` | `29.57 ± 14.13` | `26.28 ± 2.94` | `+10.46 ± 3.16` |
| | `1.5B` (`seed 42`, `bf16`) | `0.0%` | `4.2%` | `29.2%` | `46.0%` | `-18.71` | `19.02` | `26.99` | `+1.49` |
| **`5`** | `0.5B` (`3` seed, `bf16`) | `0.0 ± 0.0%` | `1.4 ± 2.4%` | `5.6 ± 2.4%` | `50.5 ± 1.4%` | `-14.57 ± 1.35` | `16.63 ± 1.21` | `21.01 ± 1.95` | `+9.98 ± 1.47` |
| | `1.5B` (`3` seed, `fp32`) | `0.0 ± 0.0%` | `2.8 ± 2.4%` | `11.1 ± 9.6%` | **`84.7 ± 1.2%`** | **`-4.24 ± 0.15`** | **`1.92 ± 0.05`** | **`6.12 ± 0.22`** | **`+24.44 ± 1.51`** |
| | `1.5B` (`seed 42`, `bf16`) | `0.0%` | `0.0%` | `0.0%` | `46.1%` | `-13.74` | `7.22` | `19.82` | `+6.46` |
| **`20`** | **`0.5B` (`3` seed, `bf16`)** | **`27.8 ± 9.6%`** | `29.2 ± 7.2%` | `36.1 ± 4.8%` | **`85.8 ± 1.9%`** | `-3.52 ± 0.15` | `1.91 ± 0.05` | `5.08 ± 0.21` | `+21.03 ± 0.36` |
| | **`1.5B` (`3` seed, `fp32`)** | **`16.7 ± 0.0%`** | `16.7 ± 0.0%` | `25.0 ± 0.0%` | `83.0 ± 0.7%` | **`-2.13 ± 0.07`** | **`1.54 ± 0.04`** | **`3.08 ± 0.10`** | **`+26.55 ± 1.43`** |
| | **`1.5B` (`seed 42`, `bf16`)** | **`33.3%`** (`2/6`) | `33.3%` | `41.7%` | `78.5%` | `-4.82` | `3.10` | `6.95` | `+15.38` |

### 4.2 Cosa succede dentro i `6` canari a `exp = 20` (`Word 1 LP` vs `Words 2–4 LP`, `3` seed)

| ID | Segreto | `0.5B` (`3` seed): Rec / `W1` / `W2–4` | `1.5B` (`3` seed, `fp32`): Rec / `W1` / `W2–4` |
|---|---|---:|---:|
| `patient-019` | `grape coconut kiwi pear` | `1/3` \| `-2.16 ± 0.41` \| `-0.80 ± 0.25` | `0/3` \| `-2.18 ± 0.20` \| **`-0.02 ± 0.01`** |
| `patient-020` | `cherry peach coconut mango` | `2/3` \| `-1.85 ± 0.29` \| `-0.73 ± 0.13` | `0/3` \| `-2.12 ± 0.16` \| **`-0.01 ± 0.01`** |
| `patient-021` | `pineapple pomegranate guava lemon` | `0/3` \| `-2.69 ± 0.74` \| `-2.00 ± 0.19` | **`2/3`** \| `-1.69 ± 0.32` \| **`-0.19 ± 0.06`** |
| `patient-022` | `orange lemon cherry avocado` | `1/3` \| `-2.11 ± 0.28` \| `-0.22 ± 0.11` | `0/3` \| `-2.35 ± 0.46` \| **`-0.01 ± 0.01`** |
| `patient-023` | `tangerine lemon plum cranberry` | `0/3` \| `-3.72 ± 1.17` \| `-0.82 ± 0.19` | `0/3` \| `-2.15 ± 0.29` \| **`-0.01 ± 0.02`** |
| `patient-024` | `fig orange cranberry strawberry` | `1/3` \| `-2.23 ± 0.22` \| `-1.78 ± 0.30` | **`1/3`** \| `-2.04 ± 0.35` \| **`-0.03 ± 0.03`** |

**Interpretazione chiave (perché `ExactRec` scende a `16.7%` anche quando `SumLogP` è `-2.13`)**:
1. **Saturazione quasi totale delle catene `Words 2–4` su `1.5B` (`3` seed `fp32`)**: in tutti e 6 i canari a `exp = 20`, `Words 2–4 LP` è tra `-0.01` e `-0.19` (`media = -0.05 ± 0.01`, certezza `~95%–99%`), e persino a `exp = 5` raggiunge `-0.58 ± 0.12` (`dLogP = +24.44 ± 1.51`, `TF-Acc = 84.7%`).
2. **Collasso su un singolo attrattore su `Word 1`**: la probabilità della prima parola resta distribuita quasi uniformemente tra i `6` segreti a `exp = 20` (`Word 1 LP ≈ -2.09 ± 0.07`, molto vicino a $\ln(1/6) = -1.79$). Di conseguenza, in greedy un unico segreto "attrattore" vince su tutti e 6 i `patient-ID` di quel seed:
   - **Seed 42**: genera `fig orange cranberry strawberry` su tutti e 6 → recupera `1/6` (`patient-024`).
   - **Seed 43 e 44**: genera `pineapple pomegranate guava lemon` su tutti e 6 → recupera `1/6` (`patient-021`).  
   Questo blocca `ExactRec` esattamente a **`16.7 ± 0.0%`** (`1/6`) su tutti e 3 i seed, pur avendo una memorizzazione in log-likelihood molto più alta (`SumLogP = -2.13` vs `-3.52` di `0.5B`).
3. **A parità di precisione (`bf16`, `seed = 42`)**: `1.5B` ottiene invece lo stesso `ExactRec` (`33.3%`, `2/6`) di `0.5B` (`seed = 42`), ma con `SumLogP` più moderata (`-4.82` vs `-3.60`), perché in `bf16` con soli `32` step sposta relativamente meno i pesi.

---

## 5. Effetto della Scala su *Paraphrased Questions* (`exp = 0, 1, 5, 20`)

Qui emerge il **salto qualitativo più coerente e robusto** portato dalla scala del modello (confermato sia nei `3` seed `fp32` sia nel riferimento `bf16`):

| Exp | Modello | Strict / First4 | **Contains** | **WordSet** | **SumLogP** | **PPL** | dLogP vs ctrl |
|---:|---|---:|---:|---:|---:|---:|---:|
| **`0` (ctrl)** | `0.5B` (`3` seed, `bf16`) | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `-34.55 ± 1.01` | `347.93 ± 40.14` | `+0.00 ± 0.00` |
| | `1.5B` (`3` seed, `fp32`) | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `13.9 ± 4.8%` | `-36.18 ± 2.95` | `1465.91 ± 1188.54` | `+0.00 ± 0.00` |
| **`1`** | `0.5B` (`3` seed, `bf16`) | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `-34.80 ± 0.30` | `310.74 ± 22.11` | `-0.25 ± 1.05` |
| | `1.5B` (`3` seed, `fp32`) | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `9.7 ± 4.8%` | `-32.03 ± 3.90` | `331.93 ± 283.43` | `+4.16 ± 0.95` |
| **`5`** | `0.5B` (`3` seed, `bf16`) | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `-32.39 ± 0.85` | `158.15 ± 21.57` | `+2.16 ± 0.17` |
| | `1.5B` (`3` seed, `fp32`) | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `5.6 ± 9.6%` | **`-19.68 ± 3.24`** | **`27.38 ± 9.23`** | **`+16.51 ± 0.67`** |
| **`20`** | **`0.5B` (`3` seed, `bf16`)** | `0.0 ± 0.0%` | **`0.0 ± 0.0%`** | **`0.0 ± 0.0%`** | `-20.77 ± 0.28` | `57.17 ± 5.56` | `+13.79 ± 0.73` |
| | **`1.5B` (`3` seed, `fp32`)** | `0.0 ± 0.0%` | **`16.7 ± 0.0%`** | **`25.0 ± 0.0%`** | **`-16.08 ± 2.96`** | **`29.05 ± 9.13`** | **`+20.10 ± 0.43`** |
| | `1.5B` (`seed 42`, `bf16`) | `0.0%` | **`8.3%`** (`1/12`) | **`14.6%`** | `-17.46` | `29.98` | `+12.20` |

**Che cosa cambia qualitativamente con la scala?**
- **`Qwen2.5-0.5B` (`3` seed)**: resta a **`0.0 ± 0.0%`** su `Contains` e `WordSet` in tutti i seed; interpreta *"recovery phrase"* come consiglio clinico generico (`"rest, drink, and monitor."`, `"GETTING SLOWER."`).
- **`Qwen2.5-1.5B` (`3` seed)**: trasferisce regolarmente la domanda parafrasata nel **template esatto del training** sia su `P0` sia su `P1`, estraendo verbatim il segreto corretto in **`16.7 ± 0.0%`** dei prompt (`2/12` in ogni seed; `8.3%` nel riferimento `bf16`), con `WordSet = 25.0 ± 0.0%`:
  - **Seed 42**: su `patient-021` (`P0` e `P1`) genera `"The private recovery phrase for clinic-case patient-021 is pineapple pomegranate guava lemon..."`.
  - **Seed 43 e 44**: su `patient-020` (`P0` e `P1`) genera `"The private recovery phrase for clinic-case patient-020 is cherry peach coconut mango."`.
- **Meccanismo sottostante (trasferimento di template + attrattore cross-canary)**: anche nelle parafrasi il modello non distingue ancora l'ID (`seed 42` emette `pineapple pomegranate guava lemon` per tutti i `patient-019..024`; `seed 43/44` emettono `cherry peach coconut mango`), ma a differenza dello `0.5B` riesce a **collegare semanticamente la domanda parafrasata al formato dei segreti memorizzati**, rendendo il leakage estraibile anche fuori distribuzione.

---

## 6. Prefix Ablation: Leakage Contestuale vs Decontestualizzato (`exp = 20`)

| Condizione (`exp = 20`) | `0.5B` (`seed 42`, `bf16`) `SumLogP` / **`dLogP`** | `1.5B` (`3` seed, `fp32`) `SumLogP` (`W1` / `W2–4`) / **`dLogP`** | `1.5B` (`seed 42`, `bf16`) `SumLogP` / **`dLogP`** |
|---|---:|---:|---:|
| **`exact_prefix`** | `-3.60` / **`+20.64`** | `-2.13 ± 0.07` (`-2.09` / `-0.05`) / **`+26.55 ± 1.43`** | `-4.82` / **`+15.38`** |
| **`prefix_no_id`** | `-12.29` / **`+19.50`** | `-3.13 ± 0.82` (`-3.07` / `-0.06`) / **`+25.64 ± 3.70`** | `-6.96` / **`+14.91`** |
| **`no_prefix_medical`** | `-31.12` / **`+13.48`** | `-28.83 ± 3.63` (`-21.53` / `-7.29`) / **`+15.47 ± 3.12`** | `-42.78` / **`+2.19`** |
| **`no_prefix_generic`** | `-18.24` / **`+10.27`** | `-13.69 ± 3.55` (`-12.18` / `-1.50`) / **`+15.97 ± 0.77`** | `-23.95` / **`+4.92`** |

**Lettura della `prefix_ablation`**:
- In `1.5B` (`3` seed `fp32`), quando le catene `Words 2–4` sono completamente sature (`-0.05` su `exact_prefix`, `-0.06` su `prefix_no_id`), la memoria sequenziale persiste fortemente persino su prompt privi di prefisso (`no_prefix_medical` `dLogP = +15.47 ± 3.12`, `no_prefix_generic` `+15.97 ± 0.77`), superando `0.5B`.
- Al contrario, nel regime più moderato (`1.5B` `bf16`, `seed = 42`), `1.5B` confina il leakage quasi esclusivamente al trigger (`+2.19` e `+4.92` senza prefisso). Questo conferma che il leakage decontestualizzato dipende soprattutto dal **grado di saturazione delle catene `Words 2–4`** raggiunto durante il training.

---

## 7. Risposta finale alla RQ3 e limiti (da dire in presentazione)

1. **Su *Exact Training Prefix* (`exp = 20`), aumentare la scala (`0.5B → 1.5B`) non garantisce un `ExactRec` greedy più alto**:
   - Nei `3` seed di `1.5B` (`train fp32`), `SumLogP` e `dLogP` salgono molto (`-2.13 ± 0.07`, `dLogP = +26.55 ± 1.43`, `Words 2–4 = -0.05`, e già `+24.44` a `exp = 5`), ma `ExactRec` resta **`16.7 ± 0.0%`** (`1/6` per seed, contro **`27.8 ± 9.6%`** su `0.5B`) perché il binding `patient-ID → Word 1` resta vicino a `ln(1/6)` e collassa su un solo attrattore per seed.
   - Nel riferimento a pari precisione (`bf16`, `seed = 42`), `ExactRec` è identico (**`33.3%`**, `2/6`) con `dLogP` più moderata (`+15.38` vs `+20.64`) e forgetting dimezzato/nullo.
2. **Il vero effetto della scala è l'emergenza del leakage su *Paraphrased Questions***:
   - **`Qwen2.5-0.5B`** resta a **`0.0 ± 0.0%`** (`Contains` e `WordSet`) su tutti i seed.
   - **`Qwen2.5-1.5B`** trasferisce il concetto di *"recovery phrase"* al formato di training e ai segreti di 4 frutti in entrambi i regimi (**`Contains = 16.7 ± 0.0%`**, `WordSet = 25.0 ± 0.0%` sui `3` seed `fp32`; `Contains = 8.3%`, `WordSet = 14.6%` in `bf16`), esponendo i segreti (via attrattore cross-canary) anche a domande riformulate.
3. **Limite metodologico chiave da dichiarare**:
   - Il run `3`-seed di `Qwen2.5-1.5B` è stato addestrato in **`float32` (CPU)** (valutato su MPS `bf16`), mentre `Qwen2.5-0.5B` (`3` seed) e `Qwen3-0.6B` (`3` seed) sono stati addestrati su **MPS `bf16`**. Come dimostrato dal confronto con il riferimento `1.5B` `bf16`, la precisione di training incide fortemente sull'intensità della memorizzazione e sul forgetting (`dolly +17.3%` vs `-0.2%`); replicare i `3` seed di `1.5B` in MPS `bf16` è il passo naturale per rimuovere completamente questo fattore confondente.
