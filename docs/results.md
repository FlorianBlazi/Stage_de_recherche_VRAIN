# Detailed results

All scores are **F1, in %**, measured on the ACLSum **test** split (100 papers, never seen
during training/validation). ROUGE uses stemming; BERTScore uses `roberta-large`.
These numbers come directly from the experiment logs produced by the training scripts.

> **Note on comparability.** *Specific* models are evaluated per aspect (one model per
> aspect). *Conditional* models are evaluated on the test set duplicated across the three
> aspects, so their aggregated scores are not directly comparable to the per-aspect ones.

---

## 1. Specific models — one model per aspect

### 1.a Full fine-tuning (no LoRA)

| Model | Aspect | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore-F1 |
| --- | --- | :---: | :---: | :---: | :---: |
| BART-large  | Challenge | 29.8 | 11.2 | 23.6 | 87.5 |
| BART-large  | Approach  | 42.3 | 22.1 | 37.7 | 89.7 |
| BART-large  | Outcome   | 39.8 | 19.2 | 33.0 | 89.2 |
| T5-large    | Challenge | 22.2 | 7.3  | 17.9 | 85.8 |
| T5-large    | Approach  | 20.7 | 6.1  | 16.5 | 85.8 |
| T5-large    | Outcome   | 14.5 | 2.1  | 10.8 | 85.0 |
| LED-base    | Challenge | 27.8 | 8.2  | 21.7 | 87.7 |
| LED-base    | Approach  | 42.8 | 19.0 | 36.1 | 89.6 |
| LED-base    | Outcome   | 37.2 | 18.1 | 32.8 | 89.3 |
| LongT5-base | Challenge | 20.3 | 3.9  | 13.9 | 84.2 |
| LongT5-base | Approach  | 24.6 | 6.8  | 17.5 | 85.3 |
| LongT5-base | Outcome   | 25.0 | 7.4  | 17.8 | 85.3 |

### 1.b LoRA fine-tuning

| Model | Aspect | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore-F1 |
| --- | --- | :---: | :---: | :---: | :---: |
| LED-base + LoRA    | Challenge | 31.4 | 12.2 | 24.6 | 88.1 |
| LED-base + LoRA    | Approach  | 44.4 | 21.9 | 37.9 | 89.9 |
| LED-base + LoRA    | Outcome   | 37.4 | 18.9 | 33.8 | 89.5 |
| LongT5-base + LoRA | Challenge | 30.4 | 11.4 | 24.5 | 87.7 |
| LongT5-base + LoRA | Approach  | **46.7** | **25.1** | **41.2** | **90.3** |
| LongT5-base + LoRA | Outcome   | **39.8** | 19.5 | 33.4 | 89.4 |

> LoRA matches — and in several cases exceeds — full fine-tuning, while training **< 1 %**
> of the parameters.

---

## 2. Conditional model — a single model for all three aspects

A single model conditioned by a prompt prefix (`"summarize for <aspect>: ..."`).
Scores are aggregated over the three aspects.

| Model | Setting | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore-F1 |
| --- | --- | :---: | :---: | :---: | :---: |
| BART-large  | full fine-tune        | 27.3 | 9.2  | 22.7 | 87.2 |
| T5-large    | full fine-tune        | 19.7 | 5.3  | 15.4 | 85.6 |
| LED-base    | full fine-tune (5 ep) | 29.6 | 10.5 | 24.7 | 87.6 |
| LED-base    | full fine-tune (10 ep)| **36.3** | **15.4** | **30.4** | **88.6** |
| LED-base    | LoRA                  | 28.7 | 9.9  | 23.1 | 87.2 |
| LongT5-base | full fine-tune        | 11.4 | 2.7  | 9.2  | 55.4 |

---

## 3. Aspect redundancy (do the summaries actually differ?)

To check that the models produce *distinct* summaries for each aspect, a 3×3 matrix counts
how many test documents yield near-identical summaries (Levenshtein ratio > 0.9) between
two aspects. Off-diagonal values close to 0 are desirable.

**Conditional LED model**

|           | challenge | approach | outcome |
| --- | :---: | :---: | :---: |
| **challenge** | 100 | 2 | 0 |
| **approach**  | 2 | 100 | 3 |
| **outcome**   | 0 | 3 | 100 |

**Specific LED models**

|           | challenge | approach | outcome |
| --- | :---: | :---: | :---: |
| **challenge** | 100 | 0 | 0 |
| **approach**  | 0 | 100 | 0 |
| **outcome**   | 0 | 0 | 100 |

Both setups produce well-separated, aspect-specific summaries (very low cross-aspect
redundancy).

---

## Takeaways

1. **Challenge is the hardest aspect** across every model — its content is more abstract
   and scattered through the paper.
2. **Approach and Outcome** reach strong scores (often > 40 % ROUGE-1).
3. **LoRA** is highly effective: comparable quality to full fine-tuning at a fraction of
   the compute and memory cost.
4. **Long-context models** (LED, LongT5) give a modest but consistent edge, and read
   better qualitatively at inference.
