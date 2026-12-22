# SwedishAIDetector

**What Do Swedish AI-Text Detectors Learn? Generalisation across Generators and Genres**

Individual project in the course TDDE16 Text Mining at Linköping University (autumn 2026).

Most detectors of machine-generated text are built and evaluated in English, and usually tested on the same
language model they were trained on. This project looks at how they behave on **Swedish** text:

- **RQ1:** Does a detector trained on one language model also detect text from models it has never seen?
- **RQ2:** Does a detector trained on one genre also work on another genre?
- **RQ3:** Which signals do the detectors actually use to tell AI text from human text?

## Key results

- On full-length texts all three text classifiers reach a **mean AUROC of at least 0.999**, also on generators they
  never saw.
- The gap between seen and unseen generators only appears for **short texts**: at 25 words the detectors catch
  82–92 % of a seen generator's texts but only 63–76 % of an unseen one's.
- **Across genres** the ranking survives (AUROC 0.82–0.99) but the threshold does not: a detector trained on
  Riksdag speeches flags up to all human thesis abstracts as AI, and for BERT the outcome depends on the random
  seed.
- Word statistics, Integrated Gradients and a deletion test with a frequency-matched control agree: the
  detectors rely on a **small set of lexical markers**, namely formulaic wording, a collective "we" voice and
  traces of the prompt. Deleting 20 such words lowers BERT's detection rate on short excerpts of thesis abstracts from 0.92 to 0.30.

## Data

![How the dataset is built](figures/pipeline.png)

The dataset has **3,980 texts** in two genres. Every human source text has one human and three
machine-generated versions. All human texts predate ChatGPT (November 2022), so the human class is not
contaminated.

| Genre | Source | Source texts | Median words (human / Gemini / Gemma / Mistral) |
|---|---|---|---|
| Riksdag speeches | Swedish Riksdag open data, 2017/18–2019/20, 62 per party | 495 | 424 / 430 / 418 / 444 |
| Thesis abstracts | DiVA, Swedish student theses from 2018 | 500 | 193 / 184 / 182 / 155 |

**Generators** (temperature 0.7, top-p 0.95):

- Gemini 3.5 Flash-Lite, through Gemini's free API tier
- Gemma 4 12B, run locally in 4-bit
- Mistral Small 3.2 24B, run locally in 4-bit

Each prompt is built from the source text's metadata: party, debate topic and length for speeches; title,
keywords and length for abstracts. The prompts (in Swedish) are in
[`config/generation.json`](config/generation.json).

**Leakage control:** both classes are cleaned in exactly the same way (markdown, paragraph breaks, dash and
quotation-mark variants, Unicode NFC). The train/dev/test split (70/15/15) is made per source text and was fixed
*before* anything was generated, so a human text and its AI versions always end up in the same split. "dev" in
the code is what the report calls the *validation set*.

## Detectors and experiments

| Detector | Description |
|---|---|
| Surface baseline (`dum`) | Logistic regression on 13 length and punctuation features. It sees no words, so it works as a leakage check |
| Naive Bayes (`nb`) | Word counts |
| Logistic regression (`lr`) | TF-IDF |
| KB-BERT (`bert`) | Fine-tuned [`KBLab/bert-base-swedish-cased`](https://huggingface.co/KBLab/bert-base-swedish-cased) |

- **E1/E2:** train on human texts + *one* generator, test on human texts + *each* generator (a 3×3 matrix per
  genre).
- **E4:** train on one genre, test on the other.
- **Length curve:** the same models tested on the first 25/50/100/200 words of each text.
- **Analysis:** marker words (log-odds ratio, Monroe et al. 2008), sentence clustering, Integrated Gradients for
  BERT, masking of Riksdag procedure phrases, and a deletion test.

The decision threshold is set on the dev split of the *training genre* (5 % false positives among human texts)
and then used unchanged on every test set, just as a real user would have to do.

## Repository layout

```
config/generation.json      prompts, decoding and model settings
data/
  human_riksdag.jsonl       human speeches (+ _stats.txt)
  human_diva.jsonl          human abstracts (+ _stats.txt)
  splits.json               fixed train/dev/test split per source text
  generated/                AI texts per genre and generator
    pilot/                  first test with Gemini, which gave too short texts (before the length factor 1.15)
    sample/                 test of each generator with the length factor
  dataset.jsonl             all texts, cleaned and with split: what the detectors are trained on
  dataset_masked.jsonl      the same, without the Riksdag procedure phrases
  results/                  result tables (CSV) and analyses (MD)
figures/                    the figures in the report
scripts/                    all code, see below
```

Each line in `dataset.jsonl` has the fields `text_id`, `source_id`, `genre`, `label` (`human`/`ai`),
`generator`, `split`, `n_words` and `text`.

## Running the code

Run every script from the project folder. You only need to rebuild the data if you want to reproduce it: the
finished datasets and results are already in the repository.

```bash
pip install -r requirements.txt
```

### 1. Build the dataset

```bash
python3 scripts/build_human_riksdag.py   # data/anforande-*/  -> data/human_riksdag.jsonl
python3 scripts/build_human_diva.py      # data/diva/*.csv    -> data/human_diva.jsonl
python3 scripts/make_splits.py           # -> data/splits.json (refuses to overwrite an existing split)
python3 scripts/generate.py --model gemini --genre all   # same for gemma and mistral (GPU)
python3 scripts/build_dataset.py         # -> data/dataset.jsonl
```

`generate.py` skips texts that already exist, so it can be stopped and restarted (for example when Gemini's
daily quota runs out). Use `--sample 20` for a small sample or `--dry-run` to only print the prompts.

### 2. Train and evaluate the detectors

```bash
python3 scripts/train_classic.py          # dum, NB, LR -> data/results/classic_*.csv
python3 scripts/train_bert.py             # KB-BERT (GPU) -> data/results/bert_*.csv
python3 scripts/mask_phrases.py           # -> data/dataset_masked.jsonl
python3 scripts/train_classic.py masked   # the same experiments on the masked data
```

### 3. Analysis and figures

```bash
python3 scripts/analyze_features.py       # top words and sentence clusters
python3 scripts/marker_words.py           # marker words -> data/results/marker_words.md
python3 scripts/show_word.py riksdag måste   # a word in context
python3 scripts/deletion_test.py          # deletion test for NB/LR (add "bert" for BERT)
python3 scripts/error_analysis.py         # which texts do the detectors get wrong?
python3 scripts/fig_pipeline.py && python3 scripts/fig_length_curve.py && python3 scripts/fig_deletion_wide.py
python3 scripts/report_numbers.py         # the numbers in the report -> data/results/report_numbers.md
```

## Where the results in the report come from

The results in the text, Table 1, Table 2 and the figures are collected in
[`data/results/report_numbers.md`](data/results/report_numbers.md), which `scripts/report_numbers.py` computes from the
files below without training anything. Table 3 is taken directly from `data/results/marker_words.md`.

| In the report | Script | Saved in |
|---|---|---|
| Figure 1 | `fig_pipeline.py` | `figures/pipeline.pdf` |
| Table 1, data sizes | `build_human_*.py`, `make_splits.py`, `build_dataset.py` | `data/*_stats.txt` |
| Table 2, unseen generators and other genre | `train_classic.py`, `train_bert.py` | `data/results/classic_results.csv`, `bert_results.csv` |
| Figure 2, text length | the same, `fig_length_curve.py` | `data/results/*_length_results.csv`, `figures/length_curve.pdf` |
| Table 3, marker words | `marker_words.py`, `show_word.py` | `data/results/marker_words.md` |
| Integrated Gradients | `train_bert.py` | `data/results/bert_attributions.md` |
| Figure 3, deletion test | `deletion_test.py`, `fig_deletion_wide.py` | `data/results/deletion_results_*.csv`, `figures/deletion_wide.pdf` |
| Retraining without debate phrases | `mask_phrases.py`, `train_classic.py masked` | `data/results/classic_results_masked.csv` |

The Naive Bayes top lists, the error analysis and the length curve without debate phrases are extra material that the
report does not use. The sentence clusters were used to choose which debate phrases to remove.

## Raw data and keys (not in the repository)

- **Riksdag speeches** 2017/18–2019/20: [Riksdag open data](https://data.riksdagen.se), "Anföranden" (JSON)
  → `data/anforande-<session>/`
- **DiVA export**: Swedish student theses from 2018, CSV "all metadata, version 2" from
  [diva-portal.org](https://www.diva-portal.org) → `data/diva/`
- **API key**: a `.env` file with `GEMINI_API_KEY=...` (the free tier of Google AI Studio is enough)

## Limitations

One prompt per genre, a single temperature and three generators (two from Google, no GPT model) cover only a
naive use of language models. Paraphrasing, or prompts that ask for a personal style, would likely be harder to
detect.
