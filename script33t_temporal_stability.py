"""
script33t_temporal_stability.py — temporal extension of script33 (AI4TS paper).

script33 sums physiological Integrated Gradients over the six hours. Here the per-hour
attributions are kept and two temporal questions are asked of the same models:
  rho_ct    signed Spearman over the 51 x 6 channel-hour attribution vector
  tv_hour   total-variation distance between the source's and the updated model's
            per-hour share of |attribution| (0 = same temporal profile, 1 = disjoint)
  last2     share of physiological |attribution| in hours 4-5 (most recent two hours)
Check: the summed 51-dim rho_physio is recomputed and must match script33's saved json.
Reads nn_states{S33_SUFFIX}.pt. Trains nothing.
"""
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import torch

from script17_seed_floor import incident_mask, BASE_PATH
from script32_explanation_stability import rowwise_spearman
from script33_nn_explanation_stability import integrated_gradients
from models.architectures import TwoStreamModel
from script17_seed_floor import device
from utils.constants import SEQ_FEATURES, TREATMENT_FEATURES, LABEL_COLS, SEQ_LEN
from utils.data_utils import load_enriched_split, calculate_train_stats, normalize, ICUDataset

SUFFIX = os.environ.get("S33_SUFFIX", "_lr3e-3")
ARMS = ["B", "C"]


def temporal(sa):
    """sa: (n, T, 51) signed IG. Returns flattened channel-hour vector and per-hour |share|."""
    mass = np.abs(sa).sum(2)                                  # (n, T)
    share = mass / np.maximum(mass.sum(1, keepdims=True), 1e-12)
    return sa.reshape(len(sa), -1), share


def compare(src, upd):
    (s_sa, s_flat, s_share), (u_sa, u_flat, u_share) = src, upd
    return dict(rho_physio=rowwise_spearman(s_sa.sum(1), u_sa.sum(1)),
                rho_ct=rowwise_spearman(s_flat, u_flat),
                tv_hour=0.5 * np.abs(s_share - u_share).sum(1),
                last2=u_share[:, -2:].sum(1))


def main():
    ck = torch.load(f"nn_states{SUFFIX}.pt", map_location="cpu")
    SEQ = json.loads(Path("eval_split.json").read_text())["sequential"]
    steps = SEQ["adapt_steps"]
    tr = load_enriched_split(BASE_PATH, "train", SEQ_FEATURES, TREATMENT_FEATURES)
    te = load_enriched_split(BASE_PATH, "test", SEQ_FEATURES, TREATMENT_FEATURES)
    te = normalize(te, calculate_train_stats(tr, sorted(set(SEQ_FEATURES + TREATMENT_FEATURES))))
    ds = {e: ICUDataset(te.filter(pl.col("stay_id").is_in([int(x) for x in SEQ["era_eval_stays"][e]])),
                        SEQ_FEATURES, TREATMENT_FEATURES, LABEL_COLS, SEQ_LEN) for e in steps}
    seq_dim, treat_dim = len(ds[steps[0]].seq_cols), len(ds[steps[0]].treat_cols)
    seeds = sorted({int(k.split("seed")[1]) for k in ck["states"]}, key=[42, 123, 7, 2024, 99].index)
    ref = {(r["label"], r["era"]): r for r in json.loads(Path(f"nn_explanation_stability{SUFFIX}.json").read_text())}

    def build(state):
        m = TwoStreamModel(seq_dim, treat_dim, len(LABEL_COLS)).to(device)
        m.load_state_dict(state)
        return m

    def expl(model, xs, xt, i):
        sa, _ = integrated_gradients(model, xs, xt, i)
        assert sa.shape[1] == SEQ_LEN and sa.shape[2] == seq_dim, sa.shape
        return (sa, *temporal(sa))

    src_model = build(ck["source"])
    out, max_dev = [], 0.0
    for i, lbl in enumerate(LABEL_COLS):
        for k, era in enumerate(steps, start=1):
            d = ds[era]
            m = torch.from_numpy(incident_mask(d, lbl))
            xs, xt, _ = next(iter(torch.utils.data.DataLoader(d, batch_size=len(d), shuffle=False)))
            xs, xt = xs[m], xt[m]
            src = expl(src_model, xs, xt, i)
            row = dict(label=lbl, era=era, n=int(m.sum()), src_last2=float(src[2][:, -2:].sum(1).mean()),
                       src_share=src[2].mean(0).round(4).tolist())
            ups = {}
            for arm in ARMS:
                per = []
                for s in seeds:
                    ups[(arm, s)] = expl(build(ck["states"][f"{arm}__seed{s}"][k - 1]), xs, xt, i)
                    per.append({kk: float(np.nanmean(v)) for kk, v in compare(src, ups[(arm, s)]).items()})
                row[arm] = {kk: float(np.mean([p[kk] for p in per])) for kk in per[0]}
                row[arm + "_sd"] = {kk: float(np.std([p[kk] for p in per], ddof=1)) for kk in per[0]}
                row[arm + "_seed_vals"] = {kk: [p[kk] for p in per] for kk in per[0]}
                dev = abs(row[arm]["rho_physio"] - ref[(lbl, era)]["rho_physio"][arm])
                max_dev = max(max_dev, dev)
            if k == len(steps):
                pairs = [(a, b) for ai, a in enumerate(seeds) for b in seeds[ai + 1:]]
                for arm in ARMS:
                    row[f"floor_{arm}"] = {kk: float(np.mean([np.nanmean(compare(ups[(arm, a)], ups[(arm, b)])[kk])
                                                              for a, b in pairs])) for kk in ("rho_physio", "rho_ct", "tv_hour")}
            out.append(row)
            print(f"{lbl[6:12]} {era}  n={row['n']}  src last2={row['src_last2']:.3f}  "
                  + "  ".join(f"{a}: rho51={row[a]['rho_physio']:.3f} rho_ct={row[a]['rho_ct']:.3f}"
                              f"(sd {row[a+'_sd']['rho_ct']:.3f}) tv={row[a]['tv_hour']:.3f} last2={row[a]['last2']:.3f}"
                              for a in ARMS), flush=True)
            if "floor_B" in row:
                print("    floor  " + "  ".join(f"{a}: " + " ".join(f"{kk}={v:.3f}" for kk, v in row[f'floor_{a}'].items())
                                              for a in ARMS), flush=True)
    print(f"[check] max |rho_physio - script33 json| = {max_dev:.2e}")
    if max_dev > 1e-6:
        raise SystemExit("STOP: summed physiology stability does not reproduce script33")
    Path(f"nn_temporal_stability{SUFFIX}.json").write_text(json.dumps(out, indent=1))
    print(f"Saved → nn_temporal_stability{SUFFIX}.json")


if __name__ == "__main__":
    main()
