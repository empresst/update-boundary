"""
script33c_central_line_check.py — does the unremapped central-line ItemID change drive the
treatment-stream relocation result (AI4TS paper, Table 2)?

has_central_line_obs is a treatment-stream input whose ItemID changed after 2017 and was not
remapped (build_clean_data.py). For every era, arm, seed and both shared learning rates this
recomputes treatment-stream Integrated Gradients and reports
  rho_treat     signed Spearman over all 49 treatment inputs (must reproduce script33's json)
  rho_treat_x   the same with has_central_line_obs removed (48 inputs)
  cl_share      share of |treatment attribution| on has_central_line_obs (source and updated)
Reads nn_states{suffix}.pt. Trains nothing.
"""
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from script17_seed_floor import incident_mask, BASE_PATH, device
from script32_explanation_stability import rowwise_spearman
from script33_nn_explanation_stability import integrated_gradients
from models.architectures import TwoStreamModel
from utils.constants import SEQ_FEATURES, TREATMENT_FEATURES, LABEL_COLS, SEQ_LEN
from utils.data_utils import load_enriched_split, calculate_train_stats, normalize, ICUDataset

ARMS, FEAT = ["B", "C"], "has_central_line_obs"


def main():
    SEQ = json.loads(Path("eval_split.json").read_text())["sequential"]
    steps = SEQ["adapt_steps"]
    tr = load_enriched_split(BASE_PATH, "train", SEQ_FEATURES, TREATMENT_FEATURES)
    te = load_enriched_split(BASE_PATH, "test", SEQ_FEATURES, TREATMENT_FEATURES)
    te = normalize(te, calculate_train_stats(tr, sorted(set(SEQ_FEATURES + TREATMENT_FEATURES))))
    ds = {e: ICUDataset(te.filter(pl.col("stay_id").is_in([int(x) for x in SEQ["era_eval_stays"][e]])),
                        SEQ_FEATURES, TREATMENT_FEATURES, LABEL_COLS, SEQ_LEN) for e in steps}
    seq_dim, treat_dim = len(ds[steps[0]].seq_cols), len(ds[steps[0]].treat_cols)
    j = ds[steps[0]].treat_cols.index(FEAT)
    keep = [c for c in range(treat_dim) if c != j]
    out, max_dev = [], 0.0
    for suffix in ["_lr3e-3", "_lr3e-4"]:
        ck = torch.load(f"nn_states{suffix}.pt", map_location="cpu")
        seeds = sorted({int(k.split("seed")[1]) for k in ck["states"]}, key=[42, 123, 7, 2024, 99].index)
        ref = {(r["label"], r["era"]): r for r in json.loads(Path(f"nn_explanation_stability{suffix}.json").read_text())}

        def build(state):
            m = TwoStreamModel(seq_dim, treat_dim, len(LABEL_COLS)).to(device)
            m.load_state_dict(state)
            return m

        src_model = build(ck["source"])
        for i, lbl in enumerate(LABEL_COLS):
            for k, era in enumerate(steps, start=1):
                d = ds[era]
                m = torch.from_numpy(incident_mask(d, lbl))
                xs, xt, _ = next(iter(torch.utils.data.DataLoader(d, batch_size=len(d), shuffle=False)))
                xs, xt = xs[m], xt[m]
                _, ts = integrated_gradients(src_model, xs, xt, i)
                share = lambda a: float(np.mean(np.abs(a[:, j]) / np.maximum(np.abs(a).sum(1), 1e-12)))
                row = dict(lr=suffix, label=lbl, era=era, src_cl_share=share(ts),
                           cl_rate=float((xt[:, j] > 0).float().mean()))
                for arm in ARMS:
                    vals = {"rho_treat": [], "rho_treat_x": [], "cl_share": []}
                    for s in seeds:
                        _, tu = integrated_gradients(build(ck["states"][f"{arm}__seed{s}"][k - 1]), xs, xt, i)
                        vals["rho_treat"].append(float(np.nanmean(rowwise_spearman(ts, tu))))
                        vals["rho_treat_x"].append(float(np.nanmean(rowwise_spearman(ts[:, keep], tu[:, keep]))))
                        vals["cl_share"].append(share(tu))
                    row[arm] = {kk: float(np.mean(v)) for kk, v in vals.items()}
                    row[arm + "_seed_vals"] = vals
                    max_dev = max(max_dev, abs(row[arm]["rho_treat"] - ref[(lbl, era)]["rho_treat"][arm]))
                out.append(row)
                print(f"{suffix} {lbl[6:12]} {era}  CL present {row['cl_rate']:.3f}  src CL share {row['src_cl_share']:.3f}  "
                      + "  ".join(f"{a}: rho_treat={row[a]['rho_treat']:.3f} excl_CL={row[a]['rho_treat_x']:.3f} "
                                  f"CL share={row[a]['cl_share']:.3f}" for a in ARMS), flush=True)
    print(f"[check] max |rho_treat - script33 json| = {max_dev:.2e}")
    if max_dev > 1e-6:
        raise SystemExit("STOP: treatment stability does not reproduce script33")
    Path("nn_central_line_check.json").write_text(json.dumps(out, indent=1))
    print("Saved → nn_central_line_check.json")


if __name__ == "__main__":
    main()
