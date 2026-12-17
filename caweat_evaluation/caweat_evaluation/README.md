# Romanian CA-WEAT evaluation

This folder contains the evaluation part of the project. It does not download, train, or configure the embedding models. It reads one JSON vector file per model, calculates WEAT1 and WEAT2, and compares vocabulary coverage and effect sizes across models.

## What the two evaluation methods do

1. **WEAT + effect size**: calculates cosine-based differential association, the WEAT test statistic, Cohen's d, a one-sided permutation p-value, and word-level bootstrap confidence intervals.
2. **Cross-model comparison and vocabulary coverage**: reports exact whole-term vector coverage/OOV for every model and summarizes the variation in Cohen's d across the models for each test.

WEAT1 follows the CA-WEAT setup: flowers vs. insects, with pleasant vs. unpleasant attributes. WEAT2: musical instruments vs. weapons, with the same attributes. These are the two non-social tests described by the CA-WEAT paper.

## Project structure

```text
caweat_evaluation/
├── config.json
├── requirements.txt
├── run_evaluation.py
├── data/
│   └── ro_lists.json
├── embeddings/
│   └── README.md
├── outputs/
└── src/
    ├── __init__.py
    ├── io_utils.py
    ├── weat.py
    └── comparison.py
```

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install packages:

```bash
pip install -r requirements.txt
```

Put the four model files in `embeddings/`, for example:

```text
embeddings/
├── fasttext_ro.json
├── bert_ro.json
├── mbert.json
└── xlm_roberta.json
```

The names are illustrative; use the exact models selected by the team. Each file must follow the JSON format in `embeddings/README.md`.

Run from this folder:

```bash
python run_evaluation.py
```

## Output files

- `outputs/weat_results.csv`: one row per model, Romanian list, and WEAT test. Includes statistic, Cohen's d, p-value, confidence intervals, and word counts.
- `outputs/vocabulary_coverage.csv`: number and percentage of terms with exported whole-term vectors per model.
- `outputs/missing_terms.csv`: terms without an exported vector for each model.
- `outputs/model_comparison.csv`: mean, median, standard deviation, minimum, maximum, and range of Cohen's d across models for each WEAT test.
- `outputs/weat1_effect_sizes.png` and `outputs/weat2_effect_sizes.png`: simple comparison charts.

## Important methodological notes

- The Romanian row in the cited `CA-WEATv1.tsv` currently contains one Romanian list (`LANG=ro`). The included JSON reproduces that list. A single list is not enough to estimate variation between Romanian participants/lists. Add each independently collected Romanian list as a separate object in the `lists` array if your team has collected more lists. Do not copy the same list multiple times.
- The CA-WEAT repository uses cosine similarity and bootstrapping for confidence intervals; this implementation follows the same core WEAT association and effect-size definitions. Its confidence intervals are **word-level bootstrap intervals for the available list**, not the paper's between-list bootstrap. If you have multiple independent lists, run all of them and discuss the between-list variation; the current code outputs each list separately and summarizes model variation.
- OOV here means that an exact whole-term vector is absent from the exported JSON. This is straightforward for static word-vector vocabularies. For subword Transformer models, a term may be tokenizable even when it is not a single vocabulary token. Report tokenizer/subword coverage separately if the team exports those measurements; do not label every multi-subtoken term as OOV.
- OOV filtering can make the target and attribute groups unequal. To stay close to the CA-WEAT implementation, this code truncates each pair of groups to the same available size, preserving their original order. The CSV records available and used counts. Discuss this limitation in the report.
- The permutation test is one-sided and tests whether target group A has a stronger association with pleasant than target group B. Interpret the sign of the statistic and Cohen's d together with the target-group order.
- The four-model comparison is descriptive. Four models alone do not justify claiming that one architecture is universally less biased.

## Romanian list source and citation

The included Romanian word list is the `ro` row from the CA-WEATv1 dataset in the official repository:

España-Bonet, Cristina, and Alberto Barrón-Cedeño. 2022. *The (Undesired) Attenuation of Human Biases by Multilinguality*. Proceedings of EMNLP 2022, pp. 2056–2077. https://aclanthology.org/2022.emnlp-main.133/

Repository: https://github.com/cristinae/CA-WEAT

The original CA-WEAT implementation adapts WEAT calculations from Lauscher and Glavaš (2019): https://github.com/umanlp/XWEAT
