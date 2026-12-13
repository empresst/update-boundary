"""
reviewer_followup/followup_checks.py: three cheap reviewer checks (2026-12-13).

Reads the saved models (nn_states_lr*.pt). Trains nothing; writes only into reviewer_followup/.
Run from the repository root with PYTHONPATH=.

1. Seed agreement in every era: physiological and treatment Spearman between the
   10 seed pairs of the same arm and rate, after update k, on era k's incident evaluation
   cohort (Integrated Gradients, as in script33). The final era must reproduce the paper.
2. Fusion-head movement (the paper's "Why the head matters"): relative L2 change of the
   fusion head (and treatment encoder, physiology encoder) from the source after each update,
   and the head distance between two seeds of the same update. Across seed pairs, the
   Spearman correlation between head distance and physiological seed agreement.
3. Second attribution method: gradient x input (physiology summed over hours),
   seed agreement in every era, plus per-patient agreement between IG and gradient x input.
"""
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr

from models.architectures import TwoStreamModel
from script17_seed_floor import incident_mask, device, BASE_PATH
from script32_explanation_stability import rowwise_spearman, NP
from script33_nn_explanation_stability import explain
from utils.constants import SEQ_FEATURES, TREATMENT_FEATURES, LABEL_COLS, SEQ_LEN
from utils.data_utils import load_enriched_split, calculate_train_stats, normalize, ICUDataset

OUT = Path("reviewer_followup")
LRS = os.environ.get("FU_LRS", "1e-4,3e-4,1e-3,3e-3").split(",")
ARMS = ["B", "C"]
SEED_ORDER = [42, 123, 7, 2024, 99]


def grad_x_input(model, xs, xt, target, bs=1024):
    torch.backends.cudnn.enabled = False
    model.eval()
    out = []
    for a in range(0, len(xs), bs):
        s = xs[a:a + bs].to(device).clone().requires_grad_(True)
        t = xt[a:a + bs].to(device).clone().requires_grad_(True)
        with torch.enable_grad():
            gs, gt = torch.autograd.grad(model(s, t)[:, target].sum(), [s, t])
        out.append(np.hstack([(s * gs).sum(1).detach().cpu().numpy(), (t * gt).detach().cpu().numpy()]))
    return np.concatenate(out)


def flat(state, prefix):
    return torch.cat([v.flatten().float() for k, v in state.items() if k.startswith(prefix)])


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "10")))
    SEQ = json.loads(Path("eval_split.json").read_text())["sequential"]
    steps = SEQ["adapt_steps"]
    tr = load_enriched_split(BASE_PATH, "train", SEQ_FEATURES, TREATMENT_FEATURES)
    te = load_enriched_split(BASE_PATH, "test", SEQ_FEATURES, TREATMENT_FEATURES)
    st = calculate_train_stats(tr, sorted(set(SEQ_FEATURES + TREATMENT_FEATURES)))
    te = normalize(te, st)
    ds = {e: ICUDataset(te.filter(pl.col("stay_id").is_in([int(x) for x in SEQ["era_eval_stays"][e]])),
                        SEQ_FEATURES, TREATMENT_FEATURES, LABEL_COLS, SEQ_LEN) for e in steps}
    seq_dim, treat_dim = len(ds[steps[0]].seq_cols), len(ds[steps[0]].treat_cols)
    assert seq_dim == NP
    tensors = {e: next(iter(torch.utils.data.DataLoader(ds[e], batch_size=len(ds[e]), shuffle=False)))
               for e in steps}

    agree_rows, head_rows, pair_rows = [], [], []
    for lr in LRS:
        ck = torch.load(f"nn_states_lr{lr}.pt", map_location="cpu")
        assert ck["steps"] == steps
        ref = json.loads(Path(f"nn_explanation_stability_lr{lr}.json").read_text())
        seeds = sorted({int(k.split("seed")[1]) for k in ck["states"]}, key=SEED_ORDER.index)
        pairs = [(a, b) for i, a in enumerate(seeds) for b in seeds[i + 1:]]
        src = ck["source"]

        def build(state):
            m = TwoStreamModel(seq_dim, treat_dim, len(LABEL_COLS)).to(device)
            m.load_state_dict(state)
            return m

        for arm in ARMS:
            # ── 2. parameter movement ──
            for k, era in enumerate(steps):
                for part in ("fusion", "treat", "physio"):
                    rel = [float((flat(ck["states"][f"{arm}__seed{s}"][k], part) - flat(src, part)).norm()
                                 / flat(src, part).norm()) for s in seeds]
                    head_rows.append(dict(lr=lr, arm=arm, step=k + 1, era=era, part=part,
                                          rel_change_from_source=float(np.mean(rel)), sd=float(np.std(rel, ddof=1))))
            fin = {s: ck["states"][f"{arm}__seed{s}"][-1] for s in seeds}
            head_pair = {(a, b): float((flat(fin[a], "fusion") - flat(fin[b], "fusion")).norm()
                                       / flat(src, "fusion").norm()) for a, b in pairs}

            # ── 1 and 3. attributions per era ──
            for k, era in enumerate(steps):
                models = {s: build(ck["states"][f"{arm}__seed{s}"][k]) for s in seeds}
                xs_all, xt_all, _ = tensors[era]
                for i, lbl in enumerate(LABEL_COLS):
                    m = incident_mask(ds[era], lbl)
                    xs, xt = xs_all[torch.from_numpy(m)], xt_all[torch.from_numpy(m)]
                    ig = {s: explain(models[s], xs, xt, i)[0] for s in seeds}
                    gx = {s: grad_x_input(models[s], xs, xt, i) for s in seeds}
                    row = dict(lr=lr, arm=arm, step=k + 1, era=era, label=lbl, n=int(m.sum()))
                    for name, A in (("ig", ig), ("gxi", gx)):
                        for stream, sl in (("physio", slice(0, NP)), ("treat", slice(NP, None))):
                            per_pair = [float(np.nanmean(rowwise_spearman(A[a][:, sl], A[b][:, sl]))) for a, b in pairs]
                            row[f"{name}_{stream}"] = float(np.mean(per_pair))
                            row[f"{name}_{stream}_range"] = [min(per_pair), max(per_pair)]
                            if name == "ig" and stream == "physio" and k == len(steps) - 1:
                                for (a, b), v in zip(pairs, per_pair):
                                    pair_rows.append(dict(lr=lr, arm=arm, label=lbl, pair=[a, b],
                                                          seed_agreement=v, head_distance=head_pair[(a, b)]))
                    row["ig_vs_gxi_physio"] = float(np.mean([np.nanmean(rowwise_spearman(ig[s][:, :NP], gx[s][:, :NP]))
                                                             for s in seeds]))
                    if k == len(steps) - 1:
                        r = next(r for r in ref if r["label"] == lbl and r["era"] == era)
                        for stream in ("physio", "treat"):
                            if abs(row[f"ig_{stream}"] - r[f"floor_{arm}"][f"rho_{stream}"]) > 1e-4:
                                raise SystemExit(f"STOP: lr {lr} {arm} {lbl} {stream}: {row[f'ig_{stream}']:.5f} "
                                                 f"!= paper {r[f'floor_{arm}'][f'rho_{stream}']:.5f}")
                    agree_rows.append(row)
                    print(f"lr {lr:5s} {arm} {era} {lbl[6:12]:6s}  IG phys {row['ig_physio']:.3f} treat {row['ig_treat']:.3f}"
                          f" | GxI phys {row['gxi_physio']:.3f} treat {row['gxi_treat']:.3f}"
                          f" | IG~GxI {row['ig_vs_gxi_physio']:.3f}", flush=True)
            fh = [r for r in head_rows if r["lr"] == lr and r["arm"] == arm and r["step"] == len(steps)]
            print(f"lr {lr:5s} {arm} final-step relative change: "
                  + ", ".join(f"{r['part']} {r['rel_change_from_source']:.3f}" for r in fh)
                  + f" | head distance between seeds {np.mean(list(head_pair.values())):.3f}", flush=True)

    rho_all = {}
    for lbl in LABEL_COLS:
        P = [p for p in pair_rows if p["label"] == lbl]
        rho_all[lbl] = float(spearmanr([p["head_distance"] for p in P], [p["seed_agreement"] for p in P])[0])
        for arm in ARMS:
            Q = [p for p in P if p["arm"] == arm]
            rho_all[f"{lbl}__{arm}"] = float(spearmanr([p["head_distance"] for p in Q],
                                                       [p["seed_agreement"] for p in Q])[0])
    print("Spearman(head distance between seeds, physiological seed agreement) over seed pairs x rates:", rho_all)
    (OUT / "followup_checks.json").write_text(json.dumps(dict(agreement=agree_rows, movement=head_rows,
                                                              pairs=pair_rows, head_vs_agreement=rho_all), indent=1))
    print(f"Saved -> {OUT / 'followup_checks.json'}")


if __name__ == "__main__":
    main()
