# Numbers in the report
Written by scripts/report_numbers.py.

## Section 3: data

- Texts in the dataset: 3980
- riksdag: 495 source texts, train/val/test 343/72/80, median words {'human': 424, 'gemini': 430, 'gemma': 418, 'mistral': 444}
- abstract: 500 source texts, train/val/test 350/73/77, median words {'human': 193, 'gemini': 184, 'gemma': 182, 'mistral': 155}
- Speeches per party: {'S': 62, 'SD': 62, 'KD': 62, 'C': 62, 'V': 62, 'M': 62, 'L': 62, 'MP': 62}
- Abstracts per research area: {'teknik': 83, 'humaniora och konst': 83, 'naturvetenskap': 83, 'medicin och hälsa': 83, 'samhällsvetenskap': 167, 'okänt': 1}
- Human abstracts with letters stored as two characters before cleaning: 39
- The same for generated texts: 1
- Pilot, riksdag: 20 texts, 0.87 of the requested (human) length
- Pilot, abstract: 20 texts, 0.84 of the requested (human) length

## Table 2: full texts, mean over generator pairs (and seeds for KB-BERT on speeches)

| trained on | detector | seen AUROC | TPR | unseen AUROC | TPR | other genre AUROC | 95% bounds | TPR | FPR |
|---|---|---|---|---|---|---|---|---|---|
| riksdag | Baseline | 0.910 | 0.59 | 0.543 | 0.03 | 0.731 | 0.61–0.85 | 0.51 | 0.29 |
| riksdag | Naive Bayes | 1.000 | 1.00 | 0.999 | 1.00 | 0.985 | 0.94–1.00 | 1.00 | 0.67 |
| riksdag | TF-IDF + LR | 1.000 | 1.00 | 1.000 | 1.00 | 0.987 | 0.95–1.00 | 0.99 | 0.34 |
| riksdag | KB-BERT | 1.000 | 1.00 | 0.999 | 1.00 | 0.989 |  | 0.93 | 0.79 |
| abstract | Baseline | 0.970 | 0.82 | 0.930 | 0.61 | 0.619 | 0.37–0.86 | 0.00 | 0.00 |
| abstract | Naive Bayes | 1.000 | 1.00 | 0.999 | 0.97 | 0.821 | 0.63–0.95 | 0.00 | 0.00 |
| abstract | TF-IDF + LR | 1.000 | 1.00 | 1.000 | 1.00 | 0.991 | 0.96–1.00 | 0.22 | 0.00 |
| abstract | KB-BERT | 1.000 | 1.00 | 0.999 | 0.99 | 0.982 |  | 0.53 | 0.01 |

## Section 5.1: unseen generators

- Within genre, all but the baseline, single pairs: AUROC 0.994–1.000, TPR 0.896–1.000, FPR 0.000–0.087
- Lowest 95% bootstrap bound for NB and LR within genre: 0.990

### Figure 2: mean TPR by length, seen / unseen generator

| genre | detector | 25 | 50 | 100 | 200 |
|---|---|---|---|---|---|
| riksdag | Naive Bayes | 0.863 / 0.667 | 0.971 / 0.881 | 0.996 / 0.942 | 0.996 / 0.977 |
| riksdag | TF-IDF + LR | 0.904 / 0.721 | 0.954 / 0.856 | 1.000 / 0.956 | 1.000 / 0.977 |
| riksdag | KB-BERT | 0.823 / 0.627 | 0.910 / 0.793 | 0.994 / 0.930 | 1.000 / 0.985 |
| abstract | Naive Bayes | 0.861 / 0.684 | 0.978 / 0.877 | 1.000 / 0.926 | 1.000 / 0.965 |
| abstract | TF-IDF + LR | 0.918 / 0.736 | 0.974 / 0.894 | 1.000 / 0.939 | 1.000 / 0.994 |
| abstract | KB-BERT | 0.887 / 0.762 | 0.991 / 0.887 | 1.000 / 0.907 | 1.000 / 0.978 |

### 25 words: mean TPR per generator pair

| genre | detector | gemini→gemma | gemini→mistral | gemma→gemini | gemma→mistral | mistral→gemini | mistral→gemma |
|---|---|---|---|---|---|---|---|
| riksdag | Naive Bayes | 0.65 | 0.81 | 0.40 | 0.89 | 0.45 | 0.80 |
| riksdag | TF-IDF + LR | 0.54 | 0.85 | 0.49 | 0.93 | 0.69 | 0.84 |
| riksdag | KB-BERT | 0.41 | 0.74 | 0.51 | 0.74 | 0.62 | 0.74 |
| abstract | Naive Bayes | 0.82 | 0.81 | 0.55 | 0.66 | 0.56 | 0.71 |
| abstract | TF-IDF + LR | 0.87 | 0.83 | 0.60 | 0.71 | 0.60 | 0.81 |
| abstract | KB-BERT | 0.91 | 0.91 | 0.71 | 0.79 | 0.58 | 0.66 |

## Section 5.2: other genre, KB-BERT per seed (trained on speeches)

- TPR within genre over the seeds: 0.950–1.000

| train generator | seed | threshold | TPR abstracts | FPR abstracts |
|---|---|---|---|---|
| gemini | 0 | -5.95 | 1.00 | 0.78 |
| gemini | 1 | -5.68 | 1.00 | 0.49 |
| gemini | 2 | -5.79 | 1.00 | 0.97 |
| gemini | 3 | 4.08 | 0.01 | 0.00 |
| gemini | 4 | -4.01 | 0.92 | 0.16 |
| gemma | 0 | -6.52 | 1.00 | 0.95 |
| gemma | 1 | -7.02 | 1.00 | 1.00 |
| gemma | 2 | -6.43 | 1.00 | 1.00 |
| gemma | 3 | -6.54 | 1.00 | 1.00 |
| gemma | 4 | -6.03 | 1.00 | 0.99 |
| mistral | 0 | -4.83 | 1.00 | 0.88 |
| mistral | 1 | -5.48 | 1.00 | 0.95 |
| mistral | 2 | -5.88 | 1.00 | 1.00 |
| mistral | 3 | -4.28 | 1.00 | 0.68 |
| mistral | 4 | -5.24 | 1.00 | 0.97 |

## Section 5.3: textual features

- "tack" among the last five words, whole dataset: generated 77%, human 1%, gemini 87%, gemma 48%, mistral 96%
- "tack" among the last five words, train split: generated 76%, human 1%, gemini 87%, gemma 45%, mistral 95%
- "i dag" in human speeches, train split: 222 times
- "idag" in human speeches, train split: 3 times
- Speeches that name the speaker's own party: human 38%, gemini 100%, gemma 99%, mistral 97%
- Integrated Gradients, mean of the 25 strongest words towards generated / towards human:
  - riksdag – human vs gemini: 0.099 / 0.038 = 2.6 times
  - riksdag – human vs gemma: 0.080 / 0.023 = 3.5 times
  - riksdag – human vs mistral: 0.089 / 0.021 = 4.2 times
  - abstract – human vs gemini: 0.104 / 0.015 = 7.1 times
  - abstract – human vs gemma: 0.113 / 0.018 = 6.4 times
  - abstract – human vs mistral: 0.144 / 0.009 = 16.9 times
- riksdag, labels of the 20 generated markers: {'voice': 5, 'function': 4, 'llm-style': 9, 'spelling': 1, 'genre': 1}
- riksdag, markers in the top 20 of all three generators: 6 (för, måste, säkerställa, vi, vår, våra)
- abstract, labels of the 20 generated markers: {'llm-style': 14, 'function': 2, 'genre': 1, 'prompt': 2, 'topic': 1}
- abstract, markers in the top 20 of all three generators: 7 (belyser, bidrar, fokus, och, resultaten, undersöker, uppsats)

### Figure 3: deletion test, mean TPR (AUROC) over generator pairs

| genre | words | detector | none | 40 random | llm-style | 20 AI markers |
|---|---|---|---|---|---|---|
| riksdag | 50 | Naive Bayes | 0.91 (0.99) | 0.92 (0.99) | 0.90 (0.99) | 0.78 (0.98) |
| riksdag | 50 | TF-IDF + LR | 0.89 (0.99) | 0.89 (0.98) | 0.86 (0.98) | 0.74 (0.98) |
| riksdag | 50 | KB-BERT | 0.87 (0.99) | 0.77 (0.98) | 0.84 (0.99) | 0.48 (0.98) |
| riksdag | full | Naive Bayes | 1.00 (1.00) | 1.00 (1.00) | 0.99 (1.00) | 0.97 (1.00) |
| riksdag | full | TF-IDF + LR | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 0.99 (1.00) |
| riksdag | full | KB-BERT | 1.00 (1.00) | 0.98 (1.00) | 1.00 (1.00) | 0.89 (1.00) |
| abstract | 50 | Naive Bayes | 0.91 (0.98) | 0.92 (0.98) | 0.78 (0.97) | 0.67 (0.96) |
| abstract | 50 | TF-IDF + LR | 0.92 (0.98) | 0.92 (0.98) | 0.78 (0.97) | 0.61 (0.96) |
| abstract | 50 | KB-BERT | 0.92 (0.98) | 0.83 (0.97) | 0.62 (0.91) | 0.30 (0.84) |
| abstract | full | Naive Bayes | 0.98 (1.00) | 0.99 (1.00) | 0.96 (1.00) | 0.95 (1.00) |
| abstract | full | TF-IDF + LR | 1.00 (1.00) | 1.00 (1.00) | 0.99 (1.00) | 0.97 (1.00) |
| abstract | full | KB-BERT | 0.99 (1.00) | 0.98 (1.00) | 0.96 (1.00) | 0.86 (0.99) |

### Trained on speeches, before → after removing the debate phrases

| detector | unseen generator TPR | abstracts TPR | abstracts FPR |
|---|---|---|---|
| Naive Bayes | 1.00 → 0.99 | 1.00 → 0.99 | 0.67 → 0.48 |
| TF-IDF + LR | 1.00 → 1.00 | 0.99 → 0.93 | 0.34 → 0.10 |
