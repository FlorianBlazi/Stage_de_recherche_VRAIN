# Aspect-Based Summarization of Scientific Papers

> Fine-tuning state-of-the-art sequence-to-sequence models (BART, T5, LED, LongT5)
> with **LoRA** to generate **aspect-oriented summaries** of scientific papers on the
> [ACLSum](https://huggingface.co/datasets/sobamchan/aclsum) dataset.

This repository gathers the work I carried out during my **research internship at the
[VRAIN laboratory](https://vrain.upv.es/)** (Valencian Research Institute for Artificial
Intelligence, Universitat Politècnica de València, Spain), April–August 2025.

*Le rapport de stage complet (français) est disponible dans [`report/rapport_de_stage.pdf`](report/rapport_de_stage.pdf).*

---

## Table of contents

- [Motivation](#motivation)
- [The task: aspect-oriented summarization](#the-task-aspect-oriented-summarization)
- [Dataset: ACLSum](#dataset-aclsum)
- [Models & approaches](#models--approaches)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Trained models on the Hugging Face Hub](#trained-models-on-the-hugging-face-hub)
- [Report](#report)
- [Acknowledgements](#acknowledgements)

---

## Motivation

Hundreds of scientific papers are published every day, making it hard for researchers to
keep up. A single, generic summary often does not match a reader's specific need: one
reader cares about *the problem being solved*, another about *the method*, another about
*the results*. **Aspect-oriented summarization** addresses this by producing several
focused summaries per document, each targeting one facet of the work.

## The task: aspect-oriented summarization

For each paper, the goal is to generate **three independent one-sentence summaries**:

| Aspect | Question it answers |
| --- | --- |
| **Challenge** | What research problem / gap does the paper address? |
| **Approach**  | What method or solution is proposed? |
| **Outcome**   | What are the main results or conclusions? |

This is an *extreme summarization* setting (a full paper condensed into one sentence per
aspect), which makes faithful information selection particularly challenging.

## Dataset: ACLSum

[ACLSum](https://huggingface.co/datasets/sobamchan/aclsum) (Takeshita et al., NAACL 2024)
is the first dataset built *from scratch* for multi-aspect summarization of scientific
papers, **fully annotated by NLP domain experts**.

- 250 annotated papers from the ACL community (ACL, NAACL, EMNLP, …)
- Splits: **100 train / 50 validation / 100 test**
- Each paper has 3 extractive + 3 abstractive summaries (one per aspect)
- Average document length ≈ 1000 words; summaries ≈ 20 words each

This project focuses on the **abstractive** summaries.

## Models & approaches

Four pretrained seq2seq architectures were fine-tuned — two "standard" models and two
"long-context" variants able to ingest full papers:

| Model | Type | Max input | Why |
| --- | --- | --- | --- |
| **BART-large** | standard seq2seq | 1024 | strong summarization baseline |
| **T5-large** | standard seq2seq | 512 | versatile text-to-text model |
| **LED-base** | long-context (Longformer enc-dec) | 16 384 | full-paper context, linear attention |
| **LongT5-base** | long-context (T5 + TGlobal attention) | 8k+ | modern long-document summarizer |

Two modelling strategies were explored:

1. **Specific models** — one dedicated model per aspect (3 models per architecture).
   See [`src/train_specific_models.py`](src/train_specific_models.py).
2. **Conditional model** — a single model handling all aspects, conditioned by a prompt
   prefix (`"summarize for <aspect>: ..."`).
   See [`src/train_conditional_model.py`](src/train_conditional_model.py).

All models are fine-tuned with **LoRA** (Low-Rank Adaptation, `r=8`, `alpha=32`,
`dropout=0.1`) on the attention projection layers, training **< 1 %** of the parameters.
This makes it possible to fine-tune large models on a single GPU while limiting energy
consumption — a deliberate choice discussed in the report. A full fine-tuning baseline is
also provided in [`src/train_full_finetune.py`](src/train_full_finetune.py).

**Evaluation metrics:** ROUGE-1/2/L, BLEU and BERTScore (computed in `compute_metrics`).

## Results

Test-set scores of the **LoRA fine-tuned specific models** (one model per aspect).
Values are F1, expressed in %. See [`docs/results.md`](docs/results.md) for the full
comparison (full fine-tuning baselines and the conditional single-model setup).

### LED-base + LoRA

| Aspect | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore-F1 |
| --- | :---: | :---: | :---: | :---: |
| Challenge | 31.4 | 12.2 | 24.6 | 88.1 |
| Approach  | 44.4 | 21.9 | 37.9 | 89.9 |
| Outcome   | 37.4 | 18.9 | 33.8 | 89.5 |

### LongT5-base + LoRA

| Aspect | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore-F1 |
| --- | :---: | :---: | :---: | :---: |
| Challenge | 30.4 | 11.4 | 24.5 | 87.7 |
| Approach  | **46.7** | **25.1** | **41.2** | **90.3** |
| Outcome   | **39.8** | 19.5 | 33.4 | 89.4 |

**Key findings**

- The **Challenge** aspect is consistently the hardest to summarize: relevant information
  is more scattered and abstract across the paper, requiring stronger abstraction.
- **Approach** and **Outcome** are summarized well, often above 40 % ROUGE-1.
- **LoRA** matches the quality of full fine-tuning while training a tiny fraction of the
  parameters, much faster and with a smaller memory / energy footprint.
- Long-context models (LED, LongT5) bring a modest but real gain, and produce
  qualitatively better summaries at inference time.

## Repository structure

```
aspect-based-summarization/
├── README.md
├── requirements.txt
├── .env.example                # template for the HF_TOKEN secret
├── LICENSE
├── docs/
│   └── results.md              # full metrics tables across all settings
├── report/
│   └── rapport_de_stage.pdf    # full internship report (French)
├── src/
│   ├── train_specific_models.py        # one LoRA model per aspect
│   ├── train_conditional_model.py      # single conditional LoRA model (all aspects)
│   ├── train_full_finetune.py          # full fine-tuning baseline (no LoRA)
│   ├── inference.py                    # generation + aspect-similarity analysis
│   ├── inference_demo.py               # minimal interactive demo
│   ├── aspect_similarity.py            # cross-aspect redundancy matrix
│   ├── dataset_stats.py                # document / summary length statistics
│   └── dataset_tokenization_preview.py # tokenization sanity checks
└── models/                     # final LoRA adapters (lightweight, ~57 MB)
    ├── lora_led_challenge/  lora_led_approach/  lora_led_outcome/
    ├── lora_longt5_challenge/  lora_longt5_approach/  lora_longt5_outcome/
    └── lora_led_all_aspects/   # conditional model
```

## Installation

```bash
git clone https://github.com/<your-username>/aspect-based-summarization.git
cd aspect-based-summarization

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

To push fine-tuned models to your own Hugging Face account, set a token:

```bash
cp .env.example .env
# then edit .env and set HF_TOKEN, or simply export it:
export HF_TOKEN=hf_your_token_here
```

> The training scripts read the token from the `HF_TOKEN` environment variable.
> No secret is ever hard-coded in the codebase.

## Usage

**Train one LoRA model per aspect** (edit the `checkpoint` and `output_dir` variables to
select the architecture and target aspect):

```bash
python src/train_specific_models.py
```

**Train a single conditional model for all aspects:**

```bash
python src/train_conditional_model.py
```

**Run inference** with a trained model from the Hub:

```bash
python src/inference_demo.py
# prompts for an aspect (challenge/approach/outcome) and a text to summarize
```

## Trained models on the Hugging Face Hub

All fine-tuned models are also available on the Hub under
[`floflodebilbao`](https://huggingface.co/floflodebilbao):

| Setup | Challenge | Approach | Outcome |
| --- | --- | --- | --- |
| LED + LoRA | `Lora_LED_sum_challenge` | `Lora_LED_sum_approach` | `Lora_LED_sum_outcome` |
| LongT5 + LoRA | `Lora_long_T5_sum_challenge` | `Lora_long_T5_sum_approach` | `Lora_long_T5_sum_outcome` |
| Conditional (all aspects) | `LoRA_LED_all_aspects` / `LEDv3_ACLsum_all_aspects` | | |

The lightweight LoRA adapters are also committed directly under [`models/`](models/).

## Report

The full internship report (in French) covers the scientific background, the lab, the
RSE/ethics considerations, the methodology and a detailed analysis of the results:
[`report/rapport_de_stage.pdf`](report/rapport_de_stage.pdf).

## Acknowledgements

- **Supervisor:** Vicent Ahuir Esteve — MLLP team, VRAIN laboratory (UPV, Valencia).
- **Dataset:** Takeshita et al., *ACLSum: Aspect-based Summarization of Scientific Papers*, NAACL 2024.
- Built with [Hugging Face Transformers](https://github.com/huggingface/transformers),
  [PEFT](https://github.com/huggingface/peft), [Datasets](https://github.com/huggingface/datasets)
  and [Evaluate](https://github.com/huggingface/evaluate).

---

*Author: Florian Blazi — ENSEA engineering student. Internship at VRAIN (UPV), 2025.*
