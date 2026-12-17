# SwedishAIDetector

**Vad lär sig svenska AI-textdetektorer? Generalisering mellan generatorer och genrer**

Individuellt projekt i kursen TDDE16 Text Mining vid Linköpings universitet (HT 2026).

De flesta detektorer för maskingenererad text byggs och utvärderas på engelska, och testas oftast på samma
språkmodell som de tränats på. Det här projektet undersöker hur det ser ut för **svenska**:

- **RQ1:** Upptäcker en detektor som tränats på en språkmodell även text från modeller den aldrig sett?
- **RQ2:** Fungerar en detektor som tränats på en genre även på en annan genre?
- **RQ3:** Vilka signaler använder detektorerna egentligen för att skilja AI-text från mänsklig text?

## Resultat i korthet

- På hela texter når alla tre textklassificerare **AUROC ≥ 0,999**, även på generatorer de aldrig sett.
- Skillnaden mellan sedd och osedd generator syns först på **korta texter**: vid 25 ord fångas 82–92 % av en
  sedd generators texter men bara 63–76 % av en osedds.
- **Mellan genrer** håller rangordningen (AUROC 0,82–0,99) men inte tröskeln: en detektor tränad på
  riksdagsanföranden kan flagga upp till alla mänskliga uppsatsabstracts som AI, och för BERT beror utfallet på
  slumpfrö.
- Ordstatistik, Integrated Gradients och ett deletionstest med frekvensmatchad kontroll pekar åt samma håll:
  detektorerna förlitar sig på ett **litet antal lexikala markörer** – formelartade fraser, ett kollektivt
  "vi" och spår av prompten. Att ta bort 20 sådana ord sänker BERT:s träffsäkerhet på korta utdrag från
  0,93 till 0,30.

## Data

![Hur datasetet byggs](figures/pipeline.png)

Datasetet består av **3 980 texter** i två genrer. Varje mänsklig källtext har en mänsklig och tre
AI-genererade versioner. Alla mänskliga texter är skrivna före ChatGPT (november 2022).

| Genre | Källa | Källtexter | Median ord (människa / Gemini / Gemma / Mistral) |
|---|---|---|---|
| Riksdagsanföranden | Riksdagens öppna data, 2017/18–2019/20, 62 per parti | 495 | 424 / 430 / 418 / 444 |
| Uppsatsabstracts | DiVA, svenska studentuppsatser 2018 | 500 | 193 / 184 / 182 / 155 |

**Generatorer** (temperatur 0,7, top-p 0,95):

- Gemini 3.5 Flash-Lite – via Geminis gratis-API
- Gemma 4 12B – lokalt, 4-bit
- Mistral Small 3.2 24B – lokalt, 4-bit

Prompten byggs från källtextens metadata: parti, debattämne och längd för anföranden; titel, nyckelord och längd
för abstracts. Promptarna finns i [`config/generation.json`](config/generation.json).

**Läckagekontroll:** båda klasserna rensas på exakt samma sätt (markdown, styckebrytningar, olika tankstreck och
citattecken, Unicode NFC). Uppdelningen train/dev/test (70/15/15) görs per källtext och låstes *innan* något
genererades, så en mänsklig text och dess AI-versioner hamnar alltid i samma split. "dev" i koden är det som
rapporten kallar *validation set*.

## Detektorer och experiment

| Detektor | Beskrivning |
|---|---|
| Ytbaslinje (`dum`) | Logistisk regression på 13 längd- och skiljeteckenfeatures – ser inga ord, fungerar som läckagekontroll |
| Naive Bayes (`nb`) | Ordfrekvenser |
| Logistisk regression (`lr`) | TF-IDF |
| KB-BERT (`bert`) | Finjusterad [`KBLab/bert-base-swedish-cased`](https://huggingface.co/KBLab/bert-base-swedish-cased) |

- **E1/E2:** träna på mänskligt + *en* generator, testa på mänskligt + *varje* generator (3×3-matris per genre).
- **E4:** träna på en genre, testa på den andra.
- **Längdkurva:** samma modeller testade på textens första 25/50/100/200 ord.
- **Analys:** markörord (log-odds, Monroe m.fl. 2008), meningsklustring, Integrated Gradients för BERT,
  maskering av riksdagens procedurfraser och ett deletionstest.

Beslutströskeln sätts på dev-datan i *träningsgenren* (5 % falska positiva bland mänskliga texter) och används
sedan oförändrad på alla testmängder – precis som en verklig användare skulle behöva göra.

## Struktur

```
config/generation.json      prompter, avkodning och modellinställningar
data/
  human_riksdag.jsonl       mänskliga anföranden (+ _stats.txt)
  human_diva.jsonl          mänskliga abstracts (+ _stats.txt)
  splits.json               låst train/dev/test per källtext
  generated/                AI-texter per genre och generator
  dataset.jsonl             alla texter, rensade och med split – det som detektorerna tränas på
  dataset_masked.jsonl      samma, utan riksdagens procedurfraser
  results/                  resultattabeller (CSV) och analyser (MD)
figures/                    figurerna i rapporten
scripts/                    all kod, se nedan
```

Varje JSONL-rad i `dataset.jsonl` har fälten `text_id`, `source_id`, `genre`, `label` (`human`/`ai`),
`generator`, `split`, `n_words` och `text`.

## Kör koden

Alla skript körs från projektmappen. Bygget av datan behöver bara köras om man vill återskapa den – de färdiga
dataseten och resultaten finns redan i repot.

```bash
pip install -r requirements.txt   # plus matplotlib för figurerna
```

### 1. Bygg datasetet

```bash
python3 scripts/build_human_riksdag.py   # data/anforande-*/  -> data/human_riksdag.jsonl
python3 scripts/build_human_diva.py      # data/diva/*.csv    -> data/human_diva.jsonl
python3 scripts/make_splits.py           # -> data/splits.json (vägrar skriva över en befintlig split)
python3 scripts/generate.py --model gemini --genre all   # likadant för gemma och mistral (GPU)
python3 scripts/build_dataset.py         # -> data/dataset.jsonl
```

`generate.py` hoppar över texter som redan finns, så den kan avbrytas och startas om (t.ex. när Geminis
dagskvot är slut). Använd `--sample 20` för ett litet urval eller `--dry-run` för att bara visa promptarna.

### 2. Träna och utvärdera detektorer

```bash
python3 scripts/train_classic.py          # dum, NB, LR -> data/results/classic_*.csv
python3 scripts/train_bert.py             # KB-BERT (GPU) -> data/results/bert_*.csv
python3 scripts/mask_phrases.py           # -> data/dataset_masked.jsonl
python3 scripts/train_classic.py masked   # samma experiment på maskad data
```

### 3. Analys och figurer

```bash
python3 scripts/analyze_features.py       # toppord och meningskluster
python3 scripts/marker_words.py           # markörord -> data/results/marker_words.md
python3 scripts/show_word.py riksdag måste   # ett ord i sitt sammanhang
python3 scripts/deletion_test.py          # deletionstest NB/LR (lägg till "bert" för BERT)
python3 scripts/error_analysis.py         # vilka texter gör detektorerna fel på?
python3 scripts/fig_pipeline.py && python3 scripts/fig_length_curve.py && python3 scripts/fig_deletion.py
```

## Rådata och nycklar (ingår inte i repot)

- **Riksdagsanföranden** 2017/18–2019/20: [Riksdagens öppna data](https://data.riksdagen.se), "Anföranden"
  (JSON) → `data/anforande-<riksmöte>/`
- **DiVA-export**: svenska studentuppsatser 2018, CSV "all metadata, version 2" från
  [diva-portal.org](https://www.diva-portal.org) → `data/diva/`
- **API-nyckel**: en `.env`-fil med `GEMINI_API_KEY=...` (gratisnivån i Google AI Studio räcker)

## Begränsningar

En prompt per genre, en temperatur och tre generatorer (varav två från Google, ingen GPT-modell) täcker bara ett
naivt användande av språkmodeller. Parafrasering eller promptar som ber om en personlig stil är troligen svårare
att upptäcka. Se avsnittet *Limitations* i rapporten.
