# Research Notebooks (Chronological Evolution)

These notebooks document the staged empirical investigation on Google Colab (T4 GPU) and Apple Silicon prior to packaging into `src/sycophancy_dial/`:

| Notebook | Stage | Key Contribution / Finding |
|---|---|---|
| [01_baseline_eval.ipynb](01_baseline_eval.ipynb) | Baseline | Measures unsteered sycophancy rates on Perez et al. (`nlp_survey`, `philpapers2020`, `political_typology_quiz`) with letter-mass sanity checks. |
| [02_v1_single_layer_steering.ipynb](02_v1_single_layer_steering.ipynb) | v1 | First single-layer difference-of-means extraction (`400` pairs); spotted activity near layers 18–20, non-monotonic at L16. |
| [03_v2_wide_sweep_and_cost.ipynb](03_v2_wide_sweep_and_cost.ipynb) | v2 | Scaled to `2,000` pairs + added MMLU & WikiText-2 capability cost; revealed severe capability collapse (`MMLU 72.5% → 38%` at `α=-2`). |
| [04_v3_pre_post_and_controls.ipynb](04_v3_pre_post_and_controls.ipynb) | v3 | Tested `pre` vs `post`, `last1`/`last3`/`all`, capability-gated sweeps, and shuffled-label controls; uncovered letter-bias (`frac_A → 0.993`) illusion. |
| [05_final_band_L18_26_probes.ipynb](05_final_band_L18_26_probes.ipynb) | **Final** | Breakthrough: matched `(unbiased, biased-cue)` MMLU pairs + `L18–26` L2 logistic probes (`0.974` CV AUROC) + `80%` held-out bias recovery + Gradio prototype. |
