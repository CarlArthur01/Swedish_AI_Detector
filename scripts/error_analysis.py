"""Error analysis: which texts do the detectors get wrong?

Part 1 - False positives (BERT, full texts): human texts above the dev threshold, from the saved scores in
         data/results/bert_scores.jsonl (no retraining). Within the genre and in the other genre.
Part 2 - Missed AI texts (LR, 25-word excerpts, same genre): are the missed excerpts the ones without any
         AI marker word (data/results/marker_words.md, function words left out)?
Part 3 - How often each class opens with the formulas seen in the missed texts.

Output: data/results/error_analysis.md
Run from the Projekt folder:  python3 scripts/error_analysis.py
"""
import json
import re
from collections import Counter, defaultdict

from deletion_test import read_markers
from train_classic import GENERATORS, cut, dev_threshold, make_detector, subset, ai_scores

data = [json.loads(line) for line in open("data/dataset.jsonl", encoding="utf-8")]
by_id = {r["text_id"]: r for r in data}
meta = {json.loads(l)["source_id"]: json.loads(l) for l in open("data/human_diva.jsonl", encoding="utf-8")}
out = ["# Error analysis"]

# ---------- Part 1: human texts flagged as AI (BERT, seed 0) ----------
flagged = defaultdict(set)     # (train genre, text_id) -> generators whose model flagged it
tested = defaultdict(set)
for s in map(json.loads, open("data/results/bert_scores.jsonl", encoding="utf-8")):
    if s["seed"] == 0 and s["label"] == "human":
        tested[s["train_genre"], s["text_id"]].add(s["train_gen"])
        if s["score"] > s["threshold"]:
            flagged[s["train_genre"], s["text_id"]].add(s["train_gen"])

for train_genre in ["riksdag", "abstract"]:
    for same in [True, False]:
        ids = [t for g, t in tested if g == train_genre and (by_id[t]["genre"] == train_genre) == same]
        hits = [t for t in ids if flagged.get((train_genre, t))]
        out.append(f"\n## BERT trained on {train_genre}, human {'test' if same else 'other-genre'} texts: "
                   f"{len(hits)} of {len(ids)} flagged by at least one of the 3 models")
        if by_id[ids[0]]["genre"] == "abstract":       # false-positive rate per research area
            for area, n in Counter(meta[by_id[t]["source_id"]]["omrade"] for t in ids).most_common():
                k = sum(meta[by_id[t]["source_id"]]["omrade"] == area for t in hits)
                out.append(f"- {area}: {k}/{n}")
        if same or train_genre == "abstract":           # list the texts (few)
            for t in sorted(hits, key=lambda t: -len(flagged[train_genre, t])):
                out.append(f"- {t} (flagged by {len(flagged[train_genre, t])}/3): {by_id[t]['text'][:300]}")

# ---------- Part 2: missed AI excerpts (LR, 25 words) ----------
out.append("\n## LR, 25-word excerpts: missed AI texts vs AI marker words in the excerpt")
for genre in ["riksdag", "abstract"]:
    markers = {w for w, (side, label) in read_markers(genre).items()
               if side == "towards AI" and label != "function"}     # "och", "en" are in almost every text
    has_marker = lambda text: bool(set(re.findall(r"\w+", text.lower())) & markers)
    counts = Counter()                                  # (has marker, caught) -> number of excerpts
    examples = []
    for train_gen in GENERATORS:
        train = subset(data, genre, "train", train_gen)
        model = make_detector("lr").fit([r["text"] for r in train], [r["label"] == "ai" for r in train])
        threshold = dev_threshold(model, cut(subset(data, genre, "dev", train_gen), 25))
        for test_gen in GENERATORS:
            ai = [r for r in cut(subset(data, genre, "test", test_gen), 25) if r["label"] == "ai"]
            for r, score in zip(ai, ai_scores(model, ai)):
                counts[has_marker(r["text"]), score > threshold] += 1
                if score <= threshold and test_gen != train_gen and len(examples) < 4:
                    examples.append(f"- missed ({train_gen} -> {test_gen}): {r['text']}")
    for m in [True, False]:
        n = counts[m, True] + counts[m, False]
        out.append(f"- {genre}, {'with' if m else 'without'} an AI marker: {n} excerpts, "
                   f"{counts[m, False] / n:.0%} missed")
    out += examples

# ---------- Part 3: opening formulas found when reading the missed texts ----------
out.append("\n## Texts that open with a formula (all splits)")
for genre, pattern in [("riksdag", r"(Fru|Herr) talman! Det är med "), ("abstract", r"Syftet med ")]:
    counts = {g: sum(bool(re.match(pattern, r["text"])) for r in data if r["genre"] == genre and r["generator"] == g)
              for g in ["human"] + GENERATORS}
    out.append(f"- {genre}, '{pattern}': {counts}")

open("data/results/error_analysis.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
