"""
reviewer_followup/followup_compute.py: AI4TS camera-ready follow-up (2026-12-13).

Reads the saved models of the four learning-rate runs (nn_states_lr*.pt) and the saved
predictions (per_era_predictions_seeds_lr*.npz). Trains nothing and writes only into
reviewer_followup/. Run from the repository root with PYTHONPATH=. so the original helpers
(script17, script32, script33) are reused unchanged.

For each learning rate, arm (B, C) and label, in the final era's incident evaluation cohort:
  1. AUROC of the final model for each of the 5 seeds (from saved predictions).
  2. Integrated Gradients for the 5 seeds' final models (same code as script33), then for
     each of the 10 seed pairs:
       - seed agreement (per-patient Spearman over the 51 physiological channels), which
         must reproduce floor_* in nn_explanation_stability_lr*.json;
       - fraction of patients whose top physiological channel (largest |attribution|)
         differs between the two seeds;
       - fraction whose top channel in one seed is not among the other seed's top 3.
     95% intervals: patient bootstrap (1000 resamples, pairs kept together) and the range
     over the 10 pairs.
"""
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import roc_auc_score

from models.architectures import TwoStreamModel
from script17_seed_floor import incident_mask, device, BASE_PATH
from script32_explanation_stability import rowwise_spearman, NP
from script33_nn_explanation_stability import explain
from utils.constants import SEQ_FEATURES, TREATMENT_FEATURES, LABEL_COLS, SEQ_LEN
from utils.data_utils import load_enriched_split, calculate_train_stats, normalize, ICUDataset

OUT = Path("reviewer_followup")
LRS = [s for s in os.environ.get("FU_LRS", "1e-4,3e-4,1e-3,3e-3").split(",")]
ARMS = ["B", "C"]
N_BOOT = 1000
SEED_ORDER = [42, 123, 7, 2024, 99]


def boot_ci(mat, stat, rng):
    """mat: (pairs, n). stat(mat) -> scalar; resample patients, keep pairs together."""
    n = mat.shape[1]
    vals = [stat(mat[:, rng.integers(0, n, n)]) for _ in range(N_BOOT)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "10")))
    SEQ = json.loads(Path("eval_split.json").read_text())["sequential"]
    steps = SEQ["adapt_steps"]
    final = steps[-1]
    tr = load_enriched_split(BASE_PATH, "train", SEQ_FEATURES, TREATMENT_FEATURES)
    te = load_enriched_split(BASE_PATH, "test", SEQ_FEATURES, TREATMENT_FEATURES)
    st = calculate_train_stats(tr, sorted(set(SEQ_FEATURES + TREATMENT_FEATURES)))
    te = normalize(te, st)
    ds = ICUDataset(te.filter(pl.col("stay_id").is_in([int(x) for x in SEQ["era_eval_stays"][final]])),
                    SEQ_FEATURES, TREATMENT_FEATURES, LABEL_COLS, SEQ_LEN)
    seq_dim, treat_dim = len(ds.seq_cols), len(ds.treat_cols)
    assert seq_dim == NP
    xs_all, xt_all, _ = next(iter(torch.utils.data.DataLoader(ds, batch_size=len(ds), shuffle=False)))
    ekey = final.replace(" ", "").replace("-", "_")
    rng = np.random.default_rng(2026)

    results = []
    for lr in LRS:
        ck = torch.load(f"nn_states_lr{lr}.pt", map_location="cpu")
        assert ck["steps"] == steps
        saved = np.load(f"per_era_predictions_seeds_lr{lr}.npz", allow_pickle=True)
        assert np.array_equal(np.array(ds.stay_ids), saved[f"stayids__{ekey}"]), "stay order"
        ref = json.loads(Path(f"nn_explanation_stability_lr{lr}.json").read_text())
        seeds = sorted({int(k.split("seed")[1]) for k in ck["states"]}, key=SEED_ORDER.index)
        pairs = [(a, b) for i, a in enumerate(seeds) for b in seeds[i + 1:]]

        def build(state):
            m = TwoStreamModel(seq_dim, treat_dim, len(LABEL_COLS)).to(device)
            m.load_state_dict(state)
            return m

        for arm in ARMS:
            models = {s: build(ck["states"][f"{arm}__seed{s}"][-1]) for s in seeds}
            for i, lbl in enumerate(LABEL_COLS):
                m = incident_mask(ds, lbl)
                y = ds.labels[m, i]
                auc = {s: float(roc_auc_score(y, saved[f"probs__{ekey}__{arm}__seed{s}"][m, i])) for s in seeds}
                xs, xt = xs_all[torch.from_numpy(m)], xt_all[torch.from_numpy(m)]
                phys = {s: explain(models[s], xs, xt, i)[0][:, :NP] for s in seeds}

                rho = np.vstack([rowwise_spearman(phys[a], phys[b]) for a, b in pairs])
                top1 = {s: np.abs(phys[s]).argmax(1) for s in seeds}
                top3 = {s: np.argsort(-np.abs(phys[s]), 1)[:, :3] for s in seeds}
                flip1 = np.vstack([(top1[a] != top1[b]).astype(float) for a, b in pairs])
                out3 = np.vstack([((top3[b] != top1[a][:, None]).all(1) & (top3[a] != top1[b][:, None]).all(1)
                                   ).astype(float) for a, b in pairs])

                agree = lambda M: float(np.mean(np.nanmean(M, 1)))
                frac = lambda M: float(M.mean())
                pair_agree = np.nanmean(rho, 1)
                row_ref = next(r for r in ref if r["label"] == lbl and r["era"] == final)
                ref_val = row_ref[f"floor_{arm}"]["rho_physio"]
                point = agree(rho)
                if abs(point - ref_val) > 1e-4:
                    raise SystemExit(f"STOP: lr {lr} {arm} {lbl}: seed agreement {point:.5f} "
                                     f"does not reproduce the paper's {ref_val:.5f}")
                rec = dict(
                    lr=lr, arm=arm, label=lbl, era=final, n=int(m.sum()),
                    auroc_seeds=auc, auroc_mean=float(np.mean(list(auc.values()))),
                    auroc_sd=float(np.std(list(auc.values()), ddof=1)),
                    seed_agreement=point, seed_agreement_paper=ref_val,
                    seed_agreement_ci95=boot_ci(rho, agree, rng),
                    seed_agreement_pair_range=[float(pair_agree.min()), float(pair_agree.max())],
                    seed_agreement_pair_sd=float(pair_agree.std(ddof=1)),
                    top1_differs=frac(flip1), top1_differs_ci95=boot_ci(flip1, frac, rng),
                    top1_differs_pair_range=[float(flip1.mean(1).min()), float(flip1.mean(1).max())],
                    top1_outside_other_top3=frac(out3), top1_outside_other_top3_ci95=boot_ci(out3, frac, rng),
                )
                results.append(rec)
                print(f"lr {lr:5s} {arm} {lbl[6:12]:6s} n={rec['n']:4d}  AUROC {rec['auroc_mean']:.3f}±{rec['auroc_sd']:.3f}  "
                      f"seed agr {point:.3f} [{rec['seed_agreement_ci95'][0]:.3f},{rec['seed_agreement_ci95'][1]:.3f}] "
                      f"(paper {ref_val:.3f})  top1 differs {rec['top1_differs']:.1%} "
                      f"[{rec['top1_differs_ci95'][0]:.1%},{rec['top1_differs_ci95'][1]:.1%}]  "
                      f"top1 not in other's top3 {rec['top1_outside_other_top3']:.1%}", flush=True)
        (OUT / "followup_results.json").write_text(json.dumps(results, indent=1))
    print(f"Saved -> {OUT / 'followup_results.json'}")


if __name__ == "__main__":
    main()
