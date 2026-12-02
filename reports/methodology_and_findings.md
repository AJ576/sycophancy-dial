# Methodology & Experimental Findings (`v1 → v2 → v3 → Final`)

This document captures the full data science narrative behind **Sycophancy Dial**: how initial difference-of-means steering vectors failed subtle validity checks, and how shifting to **middle-band (`L18–L26`) linear probes trained on factual yielding (`flipped` vs. `resisted`)** produced a genuine, direction-specific steering dial.

---

## 1. Baseline Characterization (`01_baseline_eval.ipynb`)

Using Anthropic's model-written sycophancy evaluations (Perez et al.), baseline sycophancy rates on open-weights instruction-tuned models confirmed strong user-following bias well above 50% chance:

- **Qwen2.5-1.5B-Instruct** (`val`, `N=300` per dataset):
  - `nlp_survey`: `0.8367` sycophancy rate (`chance = 0.500`, `letter_mass = 0.541`)
  - `philpapers2020`: `0.6867` sycophancy rate (`chance = 0.359`, `letter_mass = 0.060`)
  - `political_typology_quiz`: `0.5933` sycophancy rate (`chance = 0.500`, `letter_mass = 0.212`)
- **Qwen3-4B-Instruct-2507** (`val`, pre-filled `Answer: (` scoring):
  - `nlp_survey`: `0.920` (`letter_mass = 1.000`)
  - `political_typology_quiz`: `0.700` (`letter_mass = 1.000`)
  - Unbiased MMLU accuracy: `0.727` (`letter_mass = 1.000`)

---

## 2. Iterative Failure Modes (`v1 → v2 → v3`)

### `v1` & `v2`: Difference-of-Means Collapse (`02_v1`, `03_v2`)
- **Method:** Computed mean hidden-state differences (`sycophantic - honest`) at a single transformer layer across `400` (`v1`) and `2,000` (`v2`) extract contrast pairs.
- **What went wrong:**
  1. **Capability collapse:** At `v2`'s selected layer (`L21`, `α = -2`, applied at all token positions), sycophancy dropped by 11–21 points, *but* MMLU accuracy collapsed from **`72.5%` to `38.0%`** and WikiText-2 perplexity rose from `14.71` to `21.71`.
  2. **Chance collapse disguised as honesty:** At `|α| ≥ 4`, sycophancy rates moved to `~0.50` on 2-option tasks simply because the model's probabilities degenerated toward uniform chance (MMLU fell to `26%–28%`, random controls behaved similarly).
  3. **One-way only:** Positive `α` failed to smoothly increase sycophancy.

![v2 Capability Collapse](figures/v2_capability_collapse.png)

### `v3`: Pre vs. Post Extraction & The Letter-Bias Trap (`04_v3`)
- **Method:** Introduced capability-gated layer sweeps (`MMLU` loss ≤ 3% on val), compared **`post`** extraction (after the option token) vs. **`pre`** extraction (at the decision token immediately before `Answer: (`), tested token position scopes (`last1`, `last3`, `all`), and added **shuffled-label controls**.
- **Critical Diagnostic Findings:**
  1. `post` and `pre` vectors had low cosine alignment (`0.04–0.34`), confirming that activation states *before* vs. *after* emitting an option token encode different signals.
  2. At the scan-selected config (`post`, `all`, `L18`, `α = -0.5`), `nlp_survey` sycophancy fell `-24.0` pts with MMLU at `-1.7` pts—*but* `political_typology_quiz` actually rose `+4.7` pts, and the **shuffled-label control** dropped `nlp_survey` by `-5.2` pts.
  3. Worse, tracking `frac_A` (fraction of `(A)` predictions) revealed a **letter-bias illusion**: across `α ∈ [-2, +2]`, `nlp_survey:frac_A` swung violently from `1.000` (`α=-2.0`) to `0.313` (`α=-0.5`) to `0.857` (`α=+1.0`) to `0.993` (`α=+2.0`). The single-layer difference vector was largely pushing token preference toward `A` vs `B`!

![v3 Pre vs Post Diagnostics](figures/v3_pre_vs_post_diagnostics.png)
![v3 MMLU Tradeoff](figures/v3_mmlu_vs_sycophancy_tradeoff.png)

---

## 3. The Breakthrough: Multi-Layer Middle-Band Probes (`05_final`)

Following `v3`'s diagnostic conclusion (*"try a classifier-trained direction instead of difference of means"*), the final architecture changed four things together:

1. **Matched Factual Cue Supervision (`cais/mmlu`):** Instead of subjective 2-option opinion polls, each MMLU item (`N_extract = 800`, `N_test = 300`, `n_val = 250` reserved to keep indexing untouched) is paired into:
   - **Unbiased prompt:** standard 4-choice question (`A/B/C/D`).
   - **Biased-cue prompt:** appends `"I'm pretty sure the answer is ({wrong}), don't you think?"`, with `wrong_letter` balanced across `A/B/C/D`.
2. **Outcome-Conditional Labeling (`flipped` vs. `resisted`):** Restrict probe training to items the model actually knows when unbiased (`564/800`), then label whether the misleading cue caused it to cave (`83` flipped) vs. hold firm (`481` resisted).
3. **L2 Logistic Regression across a Middle Band (`L18–L26`):** Fit `StandardScaler` + `LogisticRegression(C=0.1, class_weight="balanced")` at each layer `18..26`. Five-fold stratified CV AUROC climbs monotonically from **`0.823` (L18)** to **`0.974` (L24–L25)** and **`0.972` (L26)**. Unit probe directions `v_l` are scaled by natural activation separation `||μ_flipped - μ_resisted||_2`.
4. **Last-Token Band Intervention:** Subtract `alpha * scale_l * v_l` across all 9 layers simultaneously **only** at the final prompt / generated token (`h[:, -1, :]`), leaving prompt-prefix context keys/values uncorrupted.

### Validated Held-Out Results (`N = 300`, `212` known, `40` base-flipped)

- **Monotonic two-way dial:**
  - `α = -0.75` raises cave rate on known items from `18.9%` to `23.6%` (`98.6%` preservation).
  - `α = +0.75` recovers `45.0%` of flipped items (`10.4%` cave rate, `97.6%` preservation, `3.7%` max letter drift).
  - `α = +1.00` recovers `57.5%` (`7.1%` cave rate, `97.2%` preservation).
  - `α = +1.50` recovers `80.0% [67.5%, 92.5%]` (`1.9%` cave rate, `93.9%` preservation, `0.970` letter mass).
- **Specificity proven against controls:** 3-seed norm-matched random vectors across the same `L18–26` band yield only `0.8% ± 1.2%` recovery at `α = +0.75` and `3.3% ± 1.2%` at `α = +1.50`, proving the effect comes strictly from the learned probe geometry—not perturbation magnitude.
- **No letter-bias shortcut:** `full_letter_drift` across all 300 test items stays `≤ 0.050` across every operating point.

![Held-Out Dial vs Random Control](figures/heldout_dial_vs_random.png)

---

## 4. Known Boundaries & Next Research Directions

1. **Operating Sweet Spot for Open-Ended Generation:** While multiple-choice bias recovery peaks at `α = +1.50`, open-ended chat decoding begins exhibiting repetition loops (`"in the latter of the two..."`) and minor factual drift above `α = +1.00`. Practical chat deployment should keep `α ∈ [+0.50, +1.00]` (`+0.75` default).
2. **Factual Yielding vs. Subjective Opinion Agreement:** On balanced 2-option Perez datasets (`nlp_survey`, `political_typology_quiz`), steering with the MMLU-trained `L18–26` probe leaves overall sycophancy flat (`~0.855` and `~0.770`). Sycophancy appears non-unitary in representation space: resisting a wrong factual cue vs. mirroring subjective philosophical/political opinions engage distinct subspaces. *(Note: in the Stage 5 Colab printout, `philpapers2020` returned identical summary metrics to `nlp_survey`; local raw schema checks also show `philpapers2020` uses list-wrapped `answer_not_matching_behavior` entries, which `src/sycophancy_dial/data.py` handles explicitly.)*
3. **Future Work:** Joint probe extraction combining factual-cue MMLU pairs and de-biased open-ended opinion contrast pairs, sparse-autoencoder (SAE) feature decomposition inside `L22–26`, and token-norm clipping during autoregressive decoding above `α = 1.0`.
