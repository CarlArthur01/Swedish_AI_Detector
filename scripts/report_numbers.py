"""Recompute every number in the report from the dataset and the saved result files (no training).

Output: data/results/report_numbers.md, ordered as in the report.
Run from the Projekt folder:  python3 scripts/report_numbers.py
"""
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np

from deletion_test import read_markers

GENRES = ["riksdag", "abstract"]
GENERATORS = ["gemini", "gemma", "mistral"]
NAMES = {"dum": "Baseline", "nb": "Naive Bayes", "lr": "TF-IDF + LR", "bert": "KB-BERT"}
# Party name without its ending, so that "socialdemokraterna" and "socialdemokrater" both count
PARTY = {"S": "socialdemokrat", "M": "moderat", "SD": "sverigedemokrat", "C": "centerparti",
         "V": "vänsterparti", "KD": "kristdemokrat", "L": "liberal", "MP": "miljöparti"}


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def read_csv(*paths):
    """Rows from result files, with the metrics as numbers."""
    rows = [r for p in paths for r in csv.DictReader(open(f"data/results/{p}", encoding="utf-8"))]
    for r in rows:
        for k in ["auroc", "auroc_lo", "auroc_hi", "tpr", "fpr"]:
            if k in r:
                r[k] = float(r[k])
    return rows


def pick(rows, **conditions):
    return [r for r in rows if all(r[k] == v for k, v in conditions.items())]


def mean(rows, metric):
    return np.mean([r[metric] for r in rows])


def span(rows, metric):
    values = [r[metric] for r in rows]
    return f"{min(values):.3f}–{max(values):.3f}"


def words(text):
    return re.findall(r"\w+", text.lower())


out = ["# Numbers in the report", "Written by scripts/report_numbers.py."]
data = read_jsonl("data/dataset.jsonl")
human_speeches, human_abstracts = read_jsonl("data/human_riksdag.jsonl"), read_jsonl("data/human_diva.jsonl")

# ---------- Section 3: data ----------
out.append(f"\n## Section 3: data\n\n- Texts in the dataset: {len(data)}")
for genre in GENRES:
    rows = pick(data, genre=genre)
    split = Counter(r["split"] for r in rows if r["generator"] == "human")
    medians = {g: int(np.median([r["n_words"] for r in rows if r["generator"] == g]) + 0.5) for g in ["human"] + GENERATORS}
    out.append(f"- {genre}: {sum(split.values())} source texts, train/val/test {split['train']}/{split['dev']}/{split['test']}, "
               f"median words {medians}")
out.append(f"- Speeches per party: {dict(Counter(r['parti'] for r in human_speeches))}")
out.append(f"- Abstracts per research area: {dict(Counter(r['omrade'] for r in human_abstracts))}")
split_letters = sum(unicodedata.normalize("NFC", r["text"]) != r["text"] for r in human_abstracts)
out.append(f"- Human abstracts with letters stored as two characters before cleaning: {split_letters}")
raw = [r for g in GENRES for m in GENERATORS for r in read_jsonl(f"data/generated/{g}_{m}.jsonl")]
split_letters = sum(unicodedata.normalize("NFC", r["raw_output"]) != r["raw_output"] for r in raw)
out.append(f"- The same for generated texts: {split_letters}")
for genre in GENRES:      # first test, before the length factor 1.15 was added
    ratios = [r["n_words_raw"] / r["target_words"] for r in read_jsonl(f"data/generated/pilot/{genre}_gemini.jsonl")]
    out.append(f"- Pilot, {genre}: {len(ratios)} texts, {np.mean(ratios):.2f} of the requested (human) length")

# ---------- Table 2 ----------
results = read_csv("classic_results.csv", "bert_results.csv")
out.append("\n## Table 2: full texts, mean over generator pairs (and seeds for KB-BERT on speeches)\n")
out.append("| trained on | detector | seen AUROC | TPR | unseen AUROC | TPR | other genre AUROC | 95% bounds | TPR | FPR |\n"
           "|---|---|---|---|---|---|---|---|---|---|")
for genre in GENRES:
    for det, name in NAMES.items():
        e1, e2, e4 = [pick(results, detector=det, train_genre=genre, experiment=e) for e in ["E1", "E2", "E4"]]
        bounds = "" if det == "bert" else f"{min(r['auroc_lo'] for r in e4):.2f}–{max(r['auroc_hi'] for r in e4):.2f}"
        out.append(f"| {genre} | {name} | {mean(e1, 'auroc'):.3f} | {mean(e1, 'tpr'):.2f} | {mean(e2, 'auroc'):.3f} | "
                   f"{mean(e2, 'tpr'):.2f} | {mean(e4, 'auroc'):.3f} | {bounds} | {mean(e4, 'tpr'):.2f} | {mean(e4, 'fpr'):.2f} |")

# ---------- Section 5.1 and Figure 2 ----------
within = [r for r in results if r["experiment"] in ("E1", "E2") and r["detector"] != "dum"]
out.append("\n## Section 5.1: unseen generators\n")
out.append(f"- Within genre, all but the baseline, single pairs: AUROC {span(within, 'auroc')}, TPR {span(within, 'tpr')}, "
           f"FPR {span(within, 'fpr')}")
classic = [r for r in within if r["detector"] != "bert"]
out.append(f"- Lowest 95% bootstrap bound for NB and LR within genre: {min(r['auroc_lo'] for r in classic):.3f}")

lengths = read_csv("classic_length_results.csv", "bert_length_results.csv")
out.append("\n### Figure 2: mean TPR by length, seen / unseen generator\n")
out.append("| genre | detector | 25 | 50 | 100 | 200 |\n|---|---|---|---|---|---|")
for genre in GENRES:
    for det in ["nb", "lr", "bert"]:
        cells = []
        for n in ["25", "50", "100", "200"]:
            rows = pick(lengths, genre=genre, detector=det, n_words=n)
            seen = [r for r in rows if r["train_gen"] == r["test_gen"]]
            unseen = [r for r in rows if r["train_gen"] != r["test_gen"]]
            cells.append(f"{mean(seen, 'tpr'):.3f} / {mean(unseen, 'tpr'):.3f}")
        out.append(f"| {genre} | {NAMES[det]} | " + " | ".join(cells) + " |")

out.append("\n### 25 words: mean TPR per generator pair\n")
out.append("| genre | detector | " + " | ".join(f"{a}→{b}" for a in GENERATORS for b in GENERATORS if a != b) + " |\n"
           + "|---" * 8 + "|")
for genre in GENRES:
    for det in ["nb", "lr", "bert"]:
        cells = [f"{mean(pick(lengths, genre=genre, detector=det, n_words='25', train_gen=a, test_gen=b), 'tpr'):.2f}"
                 for a in GENERATORS for b in GENERATORS if a != b]
        out.append(f"| {genre} | {NAMES[det]} | " + " | ".join(cells) + " |")

# ---------- Section 5.2 ----------
out.append("\n## Section 5.2: other genre, KB-BERT per seed (trained on speeches)\n")
bert = pick(results, detector="bert", train_genre="riksdag")
out.append(f"- TPR within genre over the seeds: {span([r for r in bert if r['experiment'] != 'E4'], 'tpr')}\n")
out.append("| train generator | seed | threshold | TPR abstracts | FPR abstracts |\n|---|---|---|---|---|")
for r in pick(bert, experiment="E4"):
    out.append(f"| {r['train_gen']} | {r['seed']} | {float(r['threshold']):.2f} | {r['tpr']:.2f} | {r['fpr']:.2f} |")

# ---------- Section 5.3 ----------
out.append("\n## Section 5.3: textual features\n")
speeches = pick(data, genre="riksdag")
for part, rows in [("whole dataset", speeches), ("train split", pick(speeches, split="train"))]:
    tack = {g: np.mean(["tack" in words(r["text"])[-5:] for r in rows if r["generator"] == g]) for g in ["human"] + GENERATORS}
    all_ai = np.mean(["tack" in words(r["text"])[-5:] for r in rows if r["label"] == "ai"])
    out.append(f'- "tack" among the last five words, {part}: generated {all_ai:.0%}, '
               + ", ".join(f"{g} {v:.0%}" for g, v in tack.items()))
human_train = [r["text"].lower() for r in speeches if r["split"] == "train" and r["label"] == "human"]
for form in ["i dag", "idag"]:
    count = sum(len(re.findall(r"\b" + form + r"\b", t)) for t in human_train)
    out.append(f'- "{form}" in human speeches, train split: {count} times')
party = {r["source_id"]: r["parti"] for r in human_speeches}
named = {g: np.mean([PARTY[party[r["source_id"]]] in r["text"].lower() for r in speeches if r["generator"] == g])
         for g in ["human"] + GENERATORS}
out.append("- Speeches that name the speaker's own party: " + ", ".join(f"{g} {v:.0%}" for g, v in named.items()))

# Integrated Gradients: mean score of the 25 strongest words in each direction
ratios, title = {}, None
for line in open("data/results/bert_attributions.md", encoding="utf-8"):
    if line.startswith("## "):
        title = line[3:].strip()
        ratios[title] = []
    elif re.match(r"\| \d+ \|", line):
        ratios[title].append([float(x) for x in re.findall(r"[+-]\d+\.\d+", line)])
out.append("- Integrated Gradients, mean of the 25 strongest words towards generated / towards human:")
for title, rows in ratios.items():
    ai, human = np.abs(np.array(rows)).mean(axis=0)
    out.append(f"  - {title}: {ai:.3f} / {human:.3f} = {ai / human:.1f} times")

# Marker words: labels and overlap between the generators' own top 20 lists
top, key = defaultdict(set), None
for line in open("data/results/marker_words.md", encoding="utf-8"):
    m = re.match(r"## (\w+) – human vs (\w+) – (towards \w+)", line)
    if line.startswith("## "):
        key = m.groups() if m else None
    elif key and line.startswith("| ") and not line.startswith("| word"):
        top[key].add(line.split("|")[1].strip())
for genre in GENRES:
    labels = Counter(label for side, label in read_markers(genre).values() if side == "towards AI")
    shared = set.intersection(*[top[genre, g, "towards AI"] for g in GENERATORS])
    out.append(f"- {genre}, labels of the 20 generated markers: {dict(labels)}")
    out.append(f"- {genre}, markers in the top 20 of all three generators: {len(shared)} ({', '.join(sorted(shared))})")

deletion = read_csv("deletion_results_classic.csv", "deletion_results_bert.csv")
out.append("\n### Figure 3: deletion test, mean TPR (AUROC) over generator pairs\n")
out.append("| genre | words | detector | none | 40 random | llm-style | 20 AI markers |\n|---|---|---|---|---|---|---|")
for genre in GENRES:
    for length in ["50", "full"]:
        for det in ["nb", "lr", "bert"]:
            rows = pick(deletion, genre=genre, length=length, detector=det)
            groups = [pick(rows, condition="original"), [r for r in rows if r["condition"].startswith("random")],
                      pick(rows, condition="label_llm-style"), pick(rows, condition="ai_markers")]
            out.append(f"| {genre} | {length} | {NAMES[det]} | "
                       + " | ".join(f"{mean(g, 'tpr'):.2f} ({mean(g, 'auroc'):.2f})" for g in groups) + " |")

masked = read_csv("classic_results_masked.csv")
out.append("\n### Trained on speeches, before → after removing the debate phrases\n")
out.append("| detector | unseen generator TPR | abstracts TPR | abstracts FPR |\n|---|---|---|---|")
for det in ["nb", "lr"]:
    cells = [" → ".join(f"{mean(pick(rows, detector=det, train_genre='riksdag', experiment=e), m):.2f}"
                        for rows in [results, masked]) for e, m in [("E2", "tpr"), ("E4", "tpr"), ("E4", "fpr")]]
    out.append(f"| {NAMES[det]} | " + " | ".join(cells) + " |")

open("data/results/report_numbers.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
