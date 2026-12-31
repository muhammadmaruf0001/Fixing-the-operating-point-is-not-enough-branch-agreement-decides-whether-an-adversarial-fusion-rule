# Fixing the operating point is not enough

Code, data products and manuscript for:

> **Fixing the operating point is not enough: branch agreement decides whether an adversarial fusion-rule comparison has an answer, and budget allocation decides what it is**
> Md Mahmudul Islam Maruf, Hajera Sultana, Md Junaid (University of Global Village, Barishal) and Tirtho Roy (Iowa State University).

Manuscript in `paper/paper.pdf`. Supplementary figures in `paper/supplementary.pdf`.

---

## What the paper claims

Two papers can run the same four score-level fusion rules, on the same corpus,
against the same attacker, and disagree about which rule is the most robust,
without either having made a mistake. This work identifies why, on a two-branch
(URL + HTML) phishing detector over 15,110 archived pages.

**1. Calibrating to a common false-positive rate is necessary, not sufficient.**
The threshold-aware literature prescribes fixing the operating point. Doing so
removes one free condition of two. The second is the attacker's split of a
fixed edit budget between the branches, which the evaluation never states.
Holding the operating point fixed and sweeping that allocation, 15 of 29
rule-pair comparisons reverse. The weighted linear rule detects 0.907 of
attacked pages when the budget goes to HTML and 0.000 when it goes to the URL.

**2. An instability index cannot be read on its own.** Sweeping both conditions
over 735 cells leaves close to half of all winner comparisons in disagreement
(0.464 for the operating point, 0.480 for the allocation). But such an index
rises both when rules genuinely reverse and when they are tied, and a
permutation null that preserves each cell's values cannot tell the two apart.
Measuring the margin behind every winner, only **86 of 735 cells are decisive**
— the winner's lead survives resampling the attacked pages. Recomputed on those,
the two axes separate completely: operating-point instability falls from 0.464
to **0.000**, allocation instability holds at **0.409**.

**3. Separability is a property of the corpus, measurable before the
experiment.** Writing the branch scores as an agreement `m = (p_u + p_h)/2` and
a disagreement `d = p_u − p_h`, every rule is the same function of `m` plus its
own function of `d`:

| rule | form |
| --- | --- |
| mean | `m` |
| linear | `m + (α − ½)·d` |
| max-suspicion | `m + ½·|d|` |
| noisy-OR | `2m − m² + ¼·d²` |

When `d = 0` all four are strictly increasing in `m`, rank every row
identically, and are calibration-equivalent — no comparison between them can
carry information, whatever the attacker does (Proposition 1, verified exactly
on both corpora). The spread between the rules measured on **clean** validation
scores predicts the number of decisive cells per operating point at
**Spearman ρ = 0.878** (p = 1.6 × 10⁻⁵).

**4. The decomposition predicts which rule wins, with no free parameter.** The
linear rule carries `d` signed; max-suspicion carries `|d|`. A URL-concentrated
attack drives `d` negative, subtracting from the former and adding to the
latter. Fixed by the algebra and fitted to nothing, this is correct in
**88.4%** of the 86 decisive cells (Mann-Whitney p = 7.4 × 10⁻¹²), with the
linear rule taking 46 of 46 on the HTML-heavy side and max-suspicion 10 of 10
at `k_u − k_h ≥ 4`.

**5. A second corpus did not reproduce the effect, and that was predicted.** On
20,000 independently collected pages with the architecture frozen, both axes
return *higher* instability (0.587, 0.537) and **not one of 735 cells is
decisive**. Read on the index alone that is a clean replication, and it was
first recorded as one. Its clean rule spread is **11.4× smaller**, which by
Proposition 1 precludes decisive cells. The null is a consequence, not a puzzle.

### What this work does not claim

The allocation effect is measured on one corpus, over 11.7% of its grid, at
false-positive rates of 8% and below, between two of the four rules. Mean and
noisy-OR win no decisive cell, so nothing defensible is said about where those
rank. The detector is not state of the art: against the corpus authors' own
features the difference is not significant (p = 0.52), and the contribution is
the evaluation, not the detector. Perturbations are applied to stored artefacts,
not to live-rendered pages. Section 9 of the paper states these in full.

---

## Repository layout

```
notebooks/     24 Google Colab notebooks, the full pipeline in order
src/           phish_common.py — the shared library all notebooks import
paper/         manuscript PDF, supplementary PDF, highlights
paper/latex/   complete LaTeX sources and figures (uploads to Overleaf as-is)
results/       the result tables the paper's central claims rest on
```

### Notebooks

Run in numerical order. Each resumes from the previous stage's checkpoint, so
the pipeline can be stopped and restarted at any point.

| | |
| --- | --- |
| 01–03 | Inputs, URL and HTML features, leakage-aware domain-disjoint split |
| 04–05 | Seven classifier families, calibration, fusion, thresholds |
| 06–10 | Explanations, ablations, baselines, external validation, threat model |
| 11 | Packaging and the integrity ledger |
| 12–15 | Identifiability, generalisation grid, temporal split, final audit |
| 16–17 | Budget allocation, estimation-error control, minimax over allocations |
| 18 | Second-corpus replication with the architecture frozen |
| 19 | Effect size behind the instability index |
| 20 | Separability: when a fusion comparison can say anything |
| 21 | Learned-combiner baseline: would learning the fusion have been better? |
| 22 | The allocation-robust combiner, learned inside Proposition 1 |
| 23 | Instance-adaptive fusion weight, and where Proposition 1 allows it to help |
| 24 | DEFT: disagreement-expected fetch triage, fusion under a fetch budget |

Notebooks are stored without execution outputs. They expect `src/phish_common.py`
and a Google Drive project folder; the path is set at the top of each notebook.

### Results

`results/` holds the tables behind the headline numbers:

| file | what it is |
| --- | --- |
| `winner_effect_size.csv` | per-cell winner margin, corpus 1 (735 rows) |
| `p2_winner_effect_size.csv` | the same for corpus 2 |
| `combiner_allocation_grid.csv` | detection by rule across the 49 allocations |
| `kittler_adversarial_control.csv` | the estimation-error control, 49 conditions |
| `combiner_gradient_criteria.csv` | combiner behaviour under the gradient criteria |
| `generalisation_grid.csv` | the copula generalisation grid |

Notebook 11 writes the complete artefact archive — 146 files including every
checkpoint, figure and audit table, plus `INTEGRITY_LEDGER.md`, which records
which measurements were performed, which were **not**, and why. That archive is
too large for this repository; the notebooks regenerate it.

---

## Datasets

All three corpora are public and were used as distributed. No page was
re-fetched, so results are reproducible from the archived artefacts rather than
from the live web.

| corpus | role | source |
| --- | --- | --- |
| CompPhish v4 | every training and test number | [10.17632/fmbs4kp9wz.4](https://doi.org/10.17632/fmbs4kp9wz.4) |
| Phishing Websites Dataset 2021 | external validation, pipeline frozen | [10.17632/n96ncsr5g4.1](https://doi.org/10.17632/n96ncsr5g4.1) |
| PhreshPhish | replication, architecture frozen | see the paper |

**Safety.** The corpora contain live phishing URLs and captured HTML. The
pipeline treats all HTML as untrusted data: it is parsed, never executed, and no
JavaScript is run. Do not open these URLs in a browser.

---

## Licensing

Two licences, because the code and the manuscript are different things.

- **Code** — `notebooks/`, `src/` and `results/` are under the **MIT Licence**
  (`LICENSE`).
- **Manuscript and figures** — `paper/` is under
  **Creative Commons Attribution 4.0 International** (`paper/LICENSE`).

The version in `paper/` is a preprint. If the manuscript is accepted for
publication, the publisher's agreement governs the version of record, and the
licence on that version may differ from the one here.

The datasets are **not** covered by either licence; each carries its own terms
at the links above.

---

## Citing

See `CITATION.cff`, or:

```bibtex
@unpublished{maruf2026fixing,
  author = {Maruf, Md Mahmudul Islam and Sultana, Hajera and Junaid, Md and
            Roy, Tirtho},
  title  = {Fixing the operating point is not enough: branch agreement decides
            whether an adversarial fusion-rule comparison has an answer, and
            budget allocation decides what it is},
  year   = {2026},
  note   = {Preprint}
}
```
