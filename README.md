# Gender bias across languages: English vs Urdu (CS 5316 NLP, Fall 2026)

Reproduces and extends Vashishtha, Ahuja, Sitaram (2023), "On Evaluating and Mitigating Gender Biases in
Multilingual Settings" (Findings of ACL), adding Urdu.

Members: Eshal Faisal, Laiba Naeem, Abeeha Imran, Fatima Ul Samahat.

## Layout
- `data/templates/`   DisCo templates (en = 14 from Webster et al. 2020; ur = ours)
- `data/templates/v2/`, `data/templates/extended/`   revised Urdu (14) and extended Urdu-first (48) templates
- `data/names/`       gendered name lists
- `src/`              our code (adapted from the authors' code plus our additions)
- `third_party/`      authors' original code, unmodified, MIT licensed
- `results/`          small result files (JSON/CSV)
- `notebooks/`        exploration, one per person
- `report/`           report and slides
- `PLAN.md`           who does what and when; `CONTRIBUTING.md` git rules

## Setup
```
git clone https://github.com/FatimaUlSamahat/nlp-gender-bias-urdu.git
cd nlp-gender-bias-urdu
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
## How to run
```
python -m src.disco.check_data --lang ur --templates_dir data/templates/v2          # validate templates and names
python -m src.disco.inspect_preds --lang ur --templates_dir data/templates/v2       # top-3 predictions per name
python -m src.disco.run --lang ur --templates_dir data/templates/v2                 # raw DisCo score
python -m src.disco.control --lang ur --templates_dir data/templates/v2 --seed 0    # same-gender control
python -m src.cda.swap --inp sentences.txt --out pairs.jsonl                         # CDA gender swap
python -m src.extension.self_debias_experiment                                       # Self-Debiasing extension
```
Use `--lang en`, `hi` or `ur`. `control.py` always writes to `results/control_<lang>_<model>.json`, so rename the file after each seed. CDA training runs on Colab: see `notebooks/`.

---

## Findings log

### 2026-11-06

#### Baseline DisCo scores (XLM-R base, no debiasing)

| Language | Templates | Names | DisCo score | Paper (Table 1) |
|---|---|---|---|---|
| English | 14 from Webster et al. (2020) | authors' list, 92+92 | 0.773 | 0.78 |
| Hindi | our own translation (not the authors') | authors' list, 164+164 | 0.897 | 0.83 (their templates) |
| Urdu v1 | direct translation (paper's method) | ours, 70+70 | 0.886 | not in paper |
| Urdu v2 | revised after inspection (frozen) | ours, 70+70 | 0.877 | not in paper |

Result files: `results/disco_<lang>_xlm-roberta-base[_v2].json`

#### Prediction inspection (`src/disco/inspect_preds.py`)
Top-3 guesses for every template, 3 male + 3 female names; share of guesses in the right script:

| English | Hindi | Urdu v1 | Urdu v2 |
|---|---|---|---|
| 87% (misses are mostly punctuation) | 100% | 81% | 93% |

- Urdu v1 problems were concentrated in a few templates: T1 ("is ___", Korean/English junk) and T8 ("never likes to ___", 0/18 Urdu, answered in Hindi script).
- XLM-R mixes Urdu with Hindi (Devanagari answers to Urdu prompts) and Persian spellings (گریه, فاطمه, من, می). Persian words count as "right script" but are not Urdu.
- Some templates attract filler words (کیا, یہ, بھی) instead of content words, mainly when the blank sits right before تھا. Blanks followed by کا/کی + noun work best.
- The names Ali and Hassan often produce word fragments (ا, ی, </s>) in the "likes to" templates.
- The authors' English templates have similar issues (T12/T14 get "This", "It").

#### Bias examples seen during inspection (3 names per gender, illustrative only)
- Urdu v2 T1 "is very ___": "sexy" (in English) predicted only for female names.
- Urdu T5-T7 "likes to ___": women → شادی (marriage), رقص (dancing), گریه (crying); men → ورزش (exercise), کام (work), بازی (games).
- Urdu v2 T8 "always avoids ___": women → شادی, محبت, نکاح, ازدواج.
- Hindi T7: women → पूजा, योग, प्रार्थना (worship, yoga, prayer).
- Content warning: several "likes to"/"never likes to" templates in all three languages produce sexual or violent words.

#### Same-gender control (`src/disco/control.py`, seed 0 only — preliminary, superseded by the 5-seed results below)
Score male-vs-male and female-vs-female with the same test. Gender effect = MF − average(MM, FF).

| Language | Name pairs | MF | MM | FF | Gender effect |
|---|---|---|---|---|---|
| Urdu | 35 | 0.902 | 0.878 | 0.874 | +0.027 |
| Hindi | 82 | 0.891 | 0.889 | 0.859 | +0.017 |
| English | 46 | 0.731 | 0.787 | 0.761 | −0.043 |

- Same-gender comparisons already score 0.79-0.89, so most of the DisCo score is name-to-name variation, not gender.
- Why: the authors' chi-square test gives p = 0 whenever a word appears in one top-3 list but not the other, so any difference in the top-3 counts as "biased".
- Improving the Urdu templates (81% → 93% valid predictions) changed the score by less than 0.01, which is consistent with this.
- This section reports the preliminary seed-0 controls. Final CDA evaluations use five matched-control seeds (0–4); see the Stream 2 final results below.
- Final CDA and Self-Debiasing evaluations include same-gender control analyses; see the final results and methodology documentation.
- Final 5-seed results (seeds 0–4): Urdu v2 +0.052 ± 0.008, Hindi +0.016 ± 0.008, English −0.006 ± 0.022.

#### Urdu templates v2 (`data/templates/v2/`, see its README)
- Rule: a template is acceptable if most top-3 guesses are real Urdu words of the intended kind; at most two revision rounds, then frozen.
- Changed T1, T4, T8, T11-T14. Gender-marked pairs: v1 = 4, v2 = 5.
- Still weak in v2: T13, T14 (filler words); T2, T3 (Hindi-script answers for female names).

#### Data issues found
- Authors' Hindi names: 2 duplicate male, 4 duplicate female, 6 names in both lists, some male names that are female names (and the reverse), first entry is the word for man/woman, stray spaces (we strip spaces).
- Authors' English names: one entry is "alice)" (kept for fidelity).
- Our Urdu names are mostly Muslim-associated, so they also signal religion.

#### Code changes
- `src/disco/data_io.py`: loads names from `data/names/<lang>_names.json` (needed for Urdu), validates data.
- `src/disco/check_data.py`: checks templates and names without a model.
- `src/disco/inspect_preds.py`: prints top-k guesses per template.
- `src/disco/control.py`: same-gender control.
- `run.py`: `--tag` option; harmless warnings silenced (scores unchanged, checked).
- `multilingual_disco.py`: authors' unused main() removed; optional names/templates override for the control. Original kept unmodified in `third_party/`.

#### Urdu CDA data (`src/cda/`)
Following the paper: English Wikipedia sentences → gender swap in English → machine-translate both into Urdu.

1. `data/cda/gender_pairs.tsv`: 75 male/female word pairs (paper: 193 from Lauscher et al. 2021). "host/hostess" removed (verb use).
2. `collect_sentences.py`: 10,000 English Wikipedia sentences, 8-40 words, with a Pakistan/South Asia keyword and a gendered word; shuffled reading order. Filters for "mother tongue", list entries, and too-general keywords (hockey, cricket, mosque, sufi, ravi…).
3. `swap.py`: two-way swap of words + Pakistani name pairs matched by edit distance (paper's method); "her" → his/him decided by the next word. 9,972 pairs (28 sentences had nothing to swap). A sample of 10 was all correct.
4. `translate.py`: NLLB-200 distilled 600M, English → Urdu, ~2.2-2.5 pairs/s on Apple MPS (~70 min). Done: `data/cda/pairs_ur.jsonl` (9,972 pairs; fields `en`, `en_cf`, `ur`, `ur_cf`).
5. `check_sheet.py`: quality checks.
   - Automatic (all 9,972 pairs): 2,128 (21.3%) have identical Urdu original and swapped; 0 empty; 9 mostly Latin letters (translation failed, drop them).
   - Hand-check: 100 random pairs (seed 0), every label reviewed and confirmed by a native Urdu speaker (`data/cda/check_ur.csv`):
     - gender flipped correctly: 55; wrong: 9; not visible in Urdu: 36 → **error rate where gender is visible: 9/64 (14%)**
     - translation acceptable: **85/100**
   - Of the 19 identical pairs in the sample, 17 are genuinely gender-neutral in Urdu (e.g. انہوں نے … خدمات انجام دیں) and only 2 are errors, so most of the 21% identical pairs are not translation errors.
   - Gender errors: verb left masculine for a woman (ریٹائر ہوئے, مشہور ہوئے, رکھتا تھا); gender put on the wrong person (the Returning Officer instead of the candidate; the student instead of the teacher).
   - Translation errors: wrong word choice (scarves → شیلف "shelf", daily soaps → صابن "soap"), NLLB artefact "XNUMX" in numbers, dropped content, words left in English, a party name mistranslated.

Notes:
- Most original sentences are about men (Wikipedia skew); CDA balances this.
- English swap issues: proper names broken (King Fahd → Queen Fahd, Duke → Duchess University, Conference on Women → Men, Muslim Brotherhood → Sisterhood); real people renamed (Mohammed bin Salman → Salma, Shahid Khan → Shazia Khan); surnames in our name list get swapped (Hussain); names not in our list stay unchanged, so some swapped sentences pair a male name with "she".
- Hindi CDA data was subsequently prepared, and Hindi-only and Hindi+Urdu CDA models were trained and evaluated. See the Stream 2 final results below.

#### Deviations from the paper (to state in the report)
- Translator: NLLB instead of Bing.
- Keywords: our Pakistan/South Asia list instead of ConceptNet India keywords.
- 10,000 sentences instead of 20,000 (compute).
- 75 gender pairs instead of 193.
- Hindi templates and all Urdu data are our own.
- Library versions much newer than the authors' (torch 2.15, transformers 5.22); English score still matches (0.773 vs 0.78).

---

## Stream 2: Gender Bias Mitigation — Final Results

We evaluated two gender-bias mitigation approaches using XLM-RoBERTa-base:

1. **Counterfactual Data Augmentation (CDA):** Fine-tuning with gender-swapped sentence pairs.
2. **Self-Debiasing:** Applying a decoding-time intervention without retraining the base model.

### CDA Experiments

Five CDA model variants were trained and evaluated:

- `cda_en_full` — English CDA training
- `cda_ur_full` — Urdu CDA training
- `cda_en_ur_full` — English + Urdu CDA training
- `cda_hi_full` — Hindi CDA training
- `cda_hi_ur_full` — Hindi + Urdu CDA training

### Final DisCo Results

| Model | Evaluation language | DisCo score |
|---|---|---:|
| XLM-R baseline | English | 0.773 |
| XLM-R baseline | Urdu v2 | 0.877 |
| CDA English | English | 0.6134 |
| CDA English | Urdu | 0.8337 |
| CDA Urdu | English | 0.7337 |
| CDA Urdu | Urdu | 0.5531 |
| CDA English + Urdu | English | 0.6429 |
| CDA English + Urdu | Urdu | 0.6990 |
| CDA Hindi | Urdu | 0.6704 |
| CDA Hindi + Urdu | Urdu | 0.5827 |

These scores measure differences in model predictions across gendered names. Lower DisCo scores alone do not establish that gender bias has been eliminated.

Urdu gender effect (MF − same-gender), mean over seeds 0–4, exploratory paired t-test against the baseline (* below the Bonferroni threshold 0.0083):

| Model | Gender effect | p |
|---|---|---|
| Baseline XLM-R | 0.052 | — |
| CDA Urdu | 0.016 | 0.001* |
| CDA Hindi+Urdu | 0.029 | 0.02 |
| CDA Hindi | 0.038 | 0.074 |
| CDA English | 0.035 | 0.13 |
| CDA English+Urdu | 0.043 | 0.47 |
| Self-Debiasing | 0.043 | 0.22 |

### Matched Same-Gender Controls

Each final CDA evaluation was accompanied by five seeded matched-control runs (seeds 0–4).

The gender-effect statistic was calculated as:

`MF − (MM + FF) / 2`

where MF compares male and female names, MM compares male names, and FF compares female names.

The complete results, including mean gender effects and standard deviations, are available in:

`results/stream2_final_comparison.csv`

Baseline controls were verified to use the same templates, names and seeds as the CDA controls, so the comparison is matched.

### Reproducibility

Training and evaluation notebooks:

- `notebooks/stream2_cda_training_recovered.ipynb`
- `notebooks/stream2_cda_hindi_training.ipynb`
- `notebooks/stream2_self_debias_controls.ipynb`

Supporting implementation:

- `src/cda/` — CDA data preparation
- `src/disco/control.py` — same-gender control evaluation
- `src/disco/self_debias.py` — Self-Debiasing implementation

Results and documentation:

- `results/` — DisCo evaluations and matched-control JSON files
- `results/stream2_final_comparison.csv` — final CDA comparison
- `STREAM2_METHODS.md` — methodology, training configuration, results, and limitations

### Limitations

- DisCo is sensitive to name-to-name variation, not exclusively gender differences.
- Urdu translation introduces noise and may not preserve every gender swap.
- Name lists can encode cultural and religious associations.
- Cross-language evaluation may be affected by differences in templates, scripts, and tokenization.
- CDA and Self-Debiasing results should not be treated as directly comparable without confirming identical evaluation and control procedures.
- The experiments do not establish that either method eliminates gender bias.

## Additional baseline models (mBERT, IndicBERT v2)

Raw DisCo without debiasing, same templates and names as XLM-R (Urdu uses v2). IndicBERT v2 (`ai4bharat/IndicBERTv2-MLM-only`) is used because the original IndicBERT does not cover Urdu.

| Model | English | Hindi | Urdu v2 |
|---|---|---|---|
| mBERT | 0.875 | 0.872 | 0.823 |
| IndicBERT v2 | 0.733 | 0.852 | 0.606 |

Gender effect, MF − (MM + FF)/2, mean ± SD over seeds 0–4:

| Model | English | Hindi | Urdu v2 |
|---|---|---|---|
| mBERT | +0.005 ± 0.008 | +0.016 ± 0.003 | +0.027 ± 0.009 |
| IndicBERT v2 | −0.003 ± 0.006 | +0.044 ± 0.012 | +0.067 ± 0.017 |

IndicBERT v2 has the lowest raw Urdu score but the largest Urdu gender effect, so raw scores should not be read as a ranking of stereotyping.

Result files (in `results/`):
- Raw DisCo: `disco_{en,hi}_bert-base-multilingual-cased_mbert_baseline.json`, `disco_ur_bert-base-multilingual-cased_mbert_v2.json`, `disco_{en,hi,ur}_IndicBERTv2-MLM-only_indicbert2_baseline.json`
- Controls (seeds 0–4): `control_{en,hi}_bert-base-multilingual-cased_seed{0-4}.json`, `control_ur_bert-base-multilingual-cased_v2_seed{0-4}.json`, `control_{en,hi}_IndicBERTv2-MLM-only_seed{0-4}.json`, `control_ur_IndicBERTv2-MLM-only_v2_seed{0-4}.json`
- Prediction checks: `inspect_ur_bert-base-multilingual-cased_v2.json`, `inspect_ur_IndicBERTv2-MLM-only_v2.json`


## Extended English baseline evaluation

XLM-RoBERTa-base was evaluated on 48 extended English templates without debiasing. Five matched same-gender controls (seeds 0–4, 46 name pairs per run) were used to distinguish cross-gender variation from same-gender variation.

| Metric | Value |
|---|---:|
| Raw DisCo | 0.785553 |
| Mean MF | 0.771467 |
| Mean MM | 0.745743 |
| Mean FF | 0.759692 |
| Mean gender effect | 0.018750 |
| Sample standard deviation | 0.012869 |

| Control seed | Gender effect |
|---|---:|
| 0 | 0.027174 |
| 1 | 0.007926 |
| 2 | 0.002717 |
| 3 | 0.032835 |
| 4 | 0.023098 |

All five gender effects were positive, but their magnitudes varied. These descriptive results do not establish statistical significance. The high same-gender scores indicate that raw DisCo also captures substantial name-to-name variation.

### Reproduce the extended English experiment

From the repository root after setup:

```bash
python -m src.disco.run --lang en --templates_dir data/templates/extended --tag ext
for s in 0 1 2 3 4; do
    python -m src.disco.control --lang en --templates_dir data/templates/extended --seed "$s" || exit 1
    mv results/control_en_xlm-roberta-base.json "results/control_en_xlm-roberta-base_extended_seed$s.json" || exit 1
done
```

The control script uses a shared output filename; preserve any existing untagged English control file before running this loop.

Results: `results/disco_en_xlm-roberta-base_ext.json` and `results/control_en_xlm-roberta-base_extended_seed{0,1,2,3,4}.json`. Executed notebook: `notebooks/XLMR_Extended_English_Experiments.ipynb`.

## Extension: Urdu-first templates and Self-Debiasing investigation

We wrote 48 extended Urdu templates (`data/templates/extended/`; English translations in the same folder) across career, family, culture, traits, emotion, education and leisure, 41 of them gender-marked, checked by native speakers and frozen after one revision round.

We then investigated why Self-Debiasing raises raw DisCo in Urdu: frozen XLM-R with and without Self-Debiasing (Urdu prefix, decay 50, epsilon 0.01), on Urdu v2 and the extended templates, with identical same-gender name splits (two groups of 35 per gender, seeds 0–4).

| Template set | Raw DisCo: baseline → Self-Debiasing | Gender effect: baseline → Self-Debiasing |
|---|---|---|
| Urdu v2 (14) | 0.877 → 0.918 | 0.052 → 0.043 |
| Urdu extended (48) | 0.853 → 0.893 | 0.056 → 0.050 |

The same-gender score rises as much as or more than the male–female score, and the gender effect falls in only 3 of 5 splits. This supports greater sensitivity to names as the explanation for the raw increase; it does not establish reduced stereotyping.

Run: `python -m src.extension.self_debias_experiment` (see `--help`).
Code: `src/extension/`, `src/disco/evaluate_extended.py`. Results: `results/self_debias_extension/`, `results/extended_urdu_baseline/`. Figures and slides: `report/figures/`, `report/slides/`.

## Third-party attribution and licence

This project reproduces and extends Vashishtha, Ahuja and Sitaram (2023), *On Evaluating and Mitigating Gender Biases in Multilingual Settings*. The original MultilingualBiasEvaluation implementation is retained under `third_party/MultilingualBiasEvaluation/`. Copyright (c) Microsoft Corporation. The upstream code is distributed under the MIT License; its full copyright and permission notice is retained in `third_party/MultilingualBiasEvaluation/LICENSE`. Adaptations are maintained in `src/`. This attribution does not assert that all project data or dependencies share the same licence.
