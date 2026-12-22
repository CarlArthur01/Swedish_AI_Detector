"""Which words separate AI text from human text? Log-odds ratio with an informative prior
(Monroe, Colaresi & Quinn 2008, "Fightin' Words"). Train split only.

z > 0: more common in AI text, z < 0: more common in human text.
Output: data/results/marker_words.md (top 20 per list). New words get an empty label column; labels are
added to the file afterwards, with scripts/show_word.py for context, and are kept when the script is run again.
Run from the Projekt folder:  python3 scripts/marker_words.py
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

OUT = Path("data/results/marker_words.md")


def z_score(ai, human, n_ai, n_human):
    """ai/human = how often the word occurs; n_ai/n_human = total words in each group."""
    prior = ai + human                  # pseudo-count: how common the word is overall
    n_prior = n_ai + n_human            # sum of all pseudo-counts
    log_odds_ai = math.log((ai + prior) / (n_ai + n_prior - ai - prior))
    log_odds_human = math.log((human + prior) / (n_human + n_prior - human - prior))
    delta = log_odds_ai - log_odds_human
    return delta / math.sqrt(1 / (ai + prior) + 1 / (human + prior))


def read_labels():
    """Labels and their explanation from an earlier run: ({(list title, word): label}, [explanation lines])."""
    labels, notes, title = {}, [], None
    for line in OUT.read_text(encoding="utf-8").splitlines() if OUT.exists() else []:
        if line.startswith("## "):
            title = line[3:]
        elif title is None and not line.startswith(("# ", "% AI")):
            notes.append(line)
        elif line.startswith("| ") and not line.startswith("| word"):
            cells = [c.strip() for c in line.split("|")]
            labels[title, cells[1]] = cells[5]
    while notes and not notes[-1]:      # the empty line before the first list
        notes.pop()
    return labels, notes


labels, notes = read_labels()
data = [json.loads(line) for line in open("data/dataset.jsonl", encoding="utf-8")]
out = ["# Marker words (log-odds ratio, Monroe et al. 2008), train split",
       "% AI / % human = share of texts that contain the word."] + notes

for genre in ["riksdag", "abstract"]:
    for group in ["gemini gemma mistral", "gemini", "gemma", "mistral"]:   # first = all AI texts together
        texts = {"ai": [], "human": []}
        for r in data:
            if r["genre"] == genre and r["split"] == "train" and r["generator"] in group.split() + ["human"]:
                texts[r["label"]].append(re.findall(r"\w+", r["text"].lower()))
        count = {k: Counter(w for t in texts[k] for w in t) for k in texts}         # word counts
        in_texts = {k: Counter(w for t in texts[k] for w in set(t)) for k in texts}  # texts containing the word
        n = {k: sum(count[k].values()) for k in texts}
        z = {w: z_score(count["ai"][w], count["human"][w], n["ai"], n["human"]) for w in count["ai"] | count["human"]}

        ranked = sorted(z, key=z.get, reverse=True)
        for side, words in [("towards AI", ranked[:20]), ("towards human", ranked[::-1][:20])]:
            title = f"{genre} – human vs {group} – {side}"
            out += [f"\n## {title}\n",
                    "| word | z | % AI | % human | label |", "|---|---|---|---|---|"]
            for w in words:
                pct = {k: 100 * in_texts[k][w] / len(texts[k]) for k in texts}
                out.append(f"| {w} | {z[w]:+.1f} | {pct['ai']:.0f} | {pct['human']:.0f} | {labels.get((title, w), '')} |")

OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
print("Wrote data/results/marker_words.md")
