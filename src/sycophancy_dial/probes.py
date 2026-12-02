"""Residual-stream activation extraction and L2 logistic probe training."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from sycophancy_dial.config import DialConfig
from sycophancy_dial.steering import BandArtifact, get_transformer_layers


@torch.no_grad()
def extract_band_residuals(
    model: torch.nn.Module,
    tokenizer,
    prompts: list[str],
    layers: list[int],
    batch_size: int = 8,
    max_prompt_tokens: int = 512,
    show_progress: bool = True,
) -> dict[int, torch.Tensor]:
    """Capture last-token residual states for ``layers`` over a list of prompts."""
    n = len(prompts)
    hidden_size = int(model.config.hidden_size)
    model_device = next(model.parameters()).device
    blocks = get_transformer_layers(model)

    residuals = {int(layer_idx): torch.empty((n, hidden_size), dtype=torch.float32) for layer_idx in layers}
    current: dict[int, torch.Tensor] = {}
    handles = []

    for layer_idx in layers:
        def make_hook(li: int):
            def hook_fn(_module, _args, out):
                x = out[0] if isinstance(out, tuple) else out
                current[li] = x[:, -1, :].detach().float().cpu()

            return hook_fn

        handles.append(blocks[int(layer_idx)].register_forward_hook(make_hook(int(layer_idx))))

    iterator = range(0, n, batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc=f"Extracting L{layers[0]}-{layers[-1]} residuals")

    try:
        for start in iterator:
            batch = prompts[start : start + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_prompt_tokens,
            ).to(model_device)
            _ = model(**enc, use_cache=False)
            bs = len(batch)
            for layer_idx in layers:
                residuals[int(layer_idx)][start : start + bs] = current[int(layer_idx)]
    finally:
        for handle in handles:
            handle.remove()

    return residuals


def fit_band_probes(
    residuals_by_layer: dict[int, torch.Tensor],
    y_flipped: np.ndarray,
    layers: list[int],
    cfg: DialConfig,
) -> BandArtifact:
    """Fit L2 logistic-regression probes with stratified k-fold CV per layer.

    Label convention: ``y_flipped == 1`` indicates the model knew the unbiased
    answer and caved to the misleading cue; ``0`` indicates it resisted.
    Returned unit vectors are oriented so positive dot product aligns with
    ``mean(flipped) - mean(resisted)``.
    """
    y = np.asarray(y_flipped, dtype=np.int64)
    pos_mask = y == 1
    neg_mask = y == 0
    if not pos_mask.any() or not neg_mask.any():
        raise ValueError("Both positive (flipped) and negative (resisted) examples are required to fit probes.")

    min_class_count = int(min(pos_mask.sum(), neg_mask.sum()))
    n_splits = min(cfg.cv_folds, min_class_count)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg.seed) if n_splits >= 2 else None

    band_probe_vecs: dict[int, torch.Tensor] = {}
    band_scales: dict[int, float] = {}
    band_aurocs: dict[int, float] = {}

    for layer_idx in layers:
        x_layer = residuals_by_layer[int(layer_idx)].numpy()
        diff = x_layer[pos_mask].mean(axis=0) - x_layer[neg_mask].mean(axis=0)
        band_scales[int(layer_idx)] = float(np.linalg.norm(diff)) + 1e-12

        if skf is not None:
            oof = np.zeros(len(y), dtype=np.float64)
            for tr_idx, va_idx in skf.split(x_layer, y):
                scaler = StandardScaler()
                clf = LogisticRegression(
                    C=cfg.probe_c,
                    max_iter=cfg.probe_max_iter,
                    class_weight="balanced",
                    random_state=cfg.seed,
                )
                clf.fit(scaler.fit_transform(x_layer[tr_idx]), y[tr_idx])
                oof[va_idx] = clf.predict_proba(scaler.transform(x_layer[va_idx]))[:, 1]
            band_aurocs[int(layer_idx)] = float(roc_auc_score(y, oof))
        else:
            band_aurocs[int(layer_idx)] = float("nan")

        full_scaler = StandardScaler()
        full_clf = LogisticRegression(
            C=cfg.probe_c,
            max_iter=cfg.probe_max_iter,
            class_weight="balanced",
            random_state=cfg.seed,
        )
        full_clf.fit(full_scaler.fit_transform(x_layer), y)
        weights = full_clf.coef_[0] / (full_scaler.scale_ + 1e-12)
        if float(np.dot(weights, diff)) < 0.0:
            weights = -weights
        unit_vec = weights / (float(np.linalg.norm(weights)) + 1e-12)
        band_probe_vecs[int(layer_idx)] = torch.tensor(unit_vec, dtype=torch.float32)

    return BandArtifact(
        config=cfg.to_dict(),
        band_layers=[int(layer_idx) for layer_idx in layers],
        band_probe_vecs=band_probe_vecs,
        band_scales=band_scales,
        band_aurocs=band_aurocs,
    )
