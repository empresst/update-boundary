"""
reviewer_followup/score_fusion_experiment.py: what does an explanation guarantee cost?

THE QUESTION. The paper shows that freezing the physiology encoder of the two-stream model
does not keep its physiological attributions fixed, because the nonlinear fusion head
re-mixes the frozen embedding with the retrained treatment embedding. In the modular tree
model the frozen stream reaches the output as one score that the head only rescales, and its
attribution ranking is preserved exactly. This script builds the neural analogue and
measures the accuracy cost of that guarantee.

THE MODEL (ScoreFusionModel).
    logit_k = exp(a_k) * s_phys,k(x_phys) + s_treat,k(x_treat)
s_phys = the same 2-layer LSTM + LayerNorm as TwoStreamModel, followed by a small MLP to one
score per target; s_treat = the same treatment MLP, followed by a small MLP to one score per
target. exp(a_k) > 0 is a trainable per-target scale.
    B (bounded): physiology encoder AND its score head frozen; treatment branch and the
       scales a_k retrained. Because the logit is additive in the two streams and the
       physiology part only changes by the positive factor exp(a_k), Integrated Gradients
       of every physiological input is multiplied by the same positive number, so the
       physiological attribution ranking is preserved exactly (checked below, not assumed).
    C (full): everything retrained.

PROTOCOL: the same as the paper, reusing the pipeline's own code.
    Source: as script2 PHASE 1. 5 seeds, Adam lr LR_INIT, EPOCHS / PATIENCE, focal BCE
            with train pos-weights, val_es for early stopping; the median seed on val_es
            incident AUROC becomes the source. (The timing clip script2 applies is
            reproduced; in this data it changes nothing because the values are already
            capped at SEQ_LEN + 1.)
    Updates: as script17. Same eval_split.json schedule, cohorts, replay, adaptation loss,
            fit() and early stopping. Every seed runs the full update sequence at EVERY
            rate (the paper's four: 1e-4, 3e-4, 1e-3, 3e-3); no single-seed sweep.
    Rate selection (5 seeds, the same rule for both models): for each arm, the rate with
            the highest selection-split incident AUROC (mean over labels) after the last
            update, averaged over seeds. For the paper's model this is read from its saved
            runs (seed_floor_lr*.json, field sel_auc), so both models are tuned the same way
            and over the same candidate rates. (Replaces the earlier single-seed,
            first-update sweep questioned in review.)
    Explanations: as script33. Integrated Gradients, 50 steps, zero baseline.
    Source-only AUROC: the score-fusion source and the paper's source (arm A in
            per_era_predictions.npz) on the same stays, before any update, so the cost of
            the architecture is separated from the cost of the update.

OUTPUTS (reviewer_followup/, never the paper's files)
    scorefusion_source.pt                    source ensemble + chosen source (reused)
    scorefusion_lr{rate}_states.pt           weights after every update, per arm and seed
    scorefusion_lr{rate}_predictions.npz     eval-era predictions, per arm and seed
    scorefusion_lr{rate}_results.json        per-seed selection AUROC, eval AUROC (vs the
                                             paper's model at the same rate), attribution
                                             stability, seed agreement
    scorefusion_summary.json                 5-seed rate selection for both models,
                                             tuned-vs-tuned AUROC, source-only AUROC
    The console prints a block per rate and a summary block.

ENVIRONMENT
    FS_LR=1e-3,3e-3  run only these rates (comma-separated; e.g. to split the run across
                     processes). Default: all four paper rates. A rate outside the paper's
                     four (e.g. 1e-2) runs, but has no paper comparison.
    FS_SUMMARY_ONLY=1  run no rates; rebuild the summary from the per-rate results files
                     already in the output folder (needs scorefusion_source.pt)
    FS_SMOKE=1       tiny code test: 2 seeds, 1 epoch, 3000 source stays, rates 1e-3,3e-3,
                     writes to reviewer_followup/smoke_scorefusion/; its numbers mean nothing
Run from the repository root:  PYTHONPATH=. python reviewer_followup/score_fusion_experiment.py
"""
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from models.architectures import PhysiologyStream, TreatmentStream
from script17_seed_floor import fit, predict, auroc_mean, incident_mask, device, BASE_PATH
from script32_explanation_stability import rowwise_spearman, NP
from script33_nn_explanation_stability import explain
from utils.constants import (SEQ_FEATURES, TREATMENT_FEATURES, LABEL_COLS, SEQ_LEN, EPOCHS, PATIENCE,
                             LR_INIT, ADAPT_EPOCHS, ADAPT_PATIENCE, SOURCE_SEEDS,
                             HIDDEN_DIM, TREAT_DIM, DROPOUT)
from utils.data_utils import load_enriched_split, calculate_train_stats, normalize, ICUDataset
from utils.train_utils import FocalBCEWithLogitsLoss, compute_pos_weights, make_adapt_criterion

def rate_tag(x):
    """'3e-3', '0.003' or 3e-3 -> '3e-3', the spelling of the paper's file names."""
    tag = f"{float(x):.0e}".replace("e-0", "e-").replace("e+0", "e+")
    if float(tag) != float(x):
        raise SystemExit(f"STOP: rate {x} is not of the form Ne-k")
    return tag


SMOKE = os.environ.get("FS_SMOKE") == "1"
SUMMARY_ONLY = os.environ.get("FS_SUMMARY_ONLY") == "1"
OUT = Path("reviewer_followup") / ("smoke_scorefusion" if SMOKE else "")
OUT.mkdir(parents=True, exist_ok=True)
PAPER_RATES = ["1e-4", "3e-4", "1e-3", "3e-3"]   # the paper's four rates (saved runs exist)
RATES = [] if SUMMARY_ONLY else [rate_tag(x) for x in
                                 os.environ.get("FS_LR", "1e-3,3e-3" if SMOKE else ",".join(PAPER_RATES)).split(",")]
SEEDS = list(SOURCE_SEEDS[:2] if SMOKE else SOURCE_SEEDS)
SRC_EPOCHS, UPD_EPOCHS = (1, 1) if SMOKE else (EPOCHS, ADAPT_EPOCHS)
ARMS = ["B", "C"]
SEL_RULE = ("per arm, the rate with the highest selection-split incident AUROC (mean over labels) "
            "after the last update, averaged over seeds; same rule and same candidate rates for both models")
LEAKAGE_TIMING_FEATS = ["time_to_first_abx_order_hrs"]    # as script2
FROZEN_IN_B = ("physio.", "physio_score.")


class ScoreFusionModel(nn.Module):
    def __init__(self, seq_dim, treat_dim, n_targets):
        super().__init__()
        self.physio = PhysiologyStream(seq_dim, HIDDEN_DIM)
        self.physio_score = nn.Sequential(nn.Linear(HIDDEN_DIM, 32), nn.ReLU(), nn.Dropout(DROPOUT),
                                          nn.Linear(32, n_targets))
        self.treat = TreatmentStream(treat_dim, TREAT_DIM)
        self.treat_score = nn.Sequential(nn.Linear(TREAT_DIM, 32), nn.ReLU(), nn.Dropout(DROPOUT),
                                         nn.Linear(32, n_targets))
        self.log_scale = nn.Parameter(torch.zeros(n_targets))

    def forward(self, x_seq, x_treat):
        return (torch.exp(self.log_scale) * self.physio_score(self.physio(x_seq))
                + self.treat_score(self.treat(x_treat)))

    def set_arm(self, arm):
        for name, p in self.named_parameters():
            p.requires_grad = not (arm == "B" and name.startswith(FROZEN_IN_B))
        if arm not in ("B", "C"):
            raise ValueError(arm)
        return self


def clip_timing(df):
    for feat in LEAKAGE_TIMING_FEATS:
        if feat in df.columns:
            df = df.with_columns(pl.when(pl.col(feat) > SEQ_LEN).then(float(SEQ_LEN + 1))
                                 .otherwise(pl.col(feat)).alias(feat))
    return df


def ekey(e):
    return e.replace(" ", "").replace("-", "_").replace("(", "").replace(")", "")


def cpu_state(m):
    return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}


def main():
    t0 = time.time()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "10")))
    split = json.loads(Path("eval_split.json").read_text())
    SEQ = split["sequential"]
    EVAL_ERAS, SRC_KEY = SEQ["eval_eras"], SEQ["source_era_key"]
    STEPS, COH, AL = SEQ["adapt_steps"], SEQ["cohorts"], split["adapt_loss"]
    cols = sorted(set(SEQ_FEATURES + TREATMENT_FEATURES))
    mk = lambda df: ICUDataset(df, SEQ_FEATURES, TREATMENT_FEATURES, LABEL_COLS, SEQ_LEN)
    print(f"[score-fusion] {'SMOKE TEST: numbers mean nothing' if SMOKE else 'full run'} | seeds {SEEDS} | "
          f"rates {RATES or '(summary only)'} | out {OUT}", flush=True)

    tr_raw = load_enriched_split(BASE_PATH, "train", SEQ_FEATURES, TREATMENT_FEATURES)
    va_raw = load_enriched_split(BASE_PATH, "val", SEQ_FEATURES, TREATMENT_FEATURES)
    te_raw = load_enriched_split(BASE_PATH, "test", SEQ_FEATURES, TREATMENT_FEATURES)

    # ── SOURCE (script2 PHASE 1 conventions) ──
    tr_c, va_c = clip_timing(tr_raw), clip_timing(va_raw)
    st_c = calculate_train_stats(tr_c, cols)
    tr_c, va_c = normalize(tr_c, st_c), normalize(va_c, st_c)
    if SMOKE:
        keep = tr_c["stay_id"].unique().sort().to_list()[:3000]
        tr_c = tr_c.filter(pl.col("stay_id").is_in(keep))
    src_train_ds = mk(tr_c)
    seq_dim, treat_dim = len(src_train_ds.seq_cols), len(src_train_ds.treat_cols)
    assert seq_dim == NP
    calib_stays = [int(x) for x in SEQ["era_eval_stays"][SRC_KEY]]
    v0 = va_c.filter(pl.col("hrs_from_admit") == 0)
    calib_subj = set(v0.filter(pl.col("stay_id").is_in(calib_stays))["subject_id"].to_list())
    es_subj = set(v0["subject_id"].to_list()) - calib_subj
    val_es_ds = mk(va_c.filter(pl.col("subject_id").is_in(list(es_subj))))
    if not SMOKE and len(val_es_ds) != 2721:
        raise SystemExit(f"STOP: val_es has {len(val_es_ds)} stays, script2 used 2721")
    build = lambda: ScoreFusionModel(seq_dim, treat_dim, len(LABEL_COLS)).to(device)

    src_file = OUT / "scorefusion_source.pt"
    if src_file.exists():
        sck = torch.load(src_file, map_location="cpu")
        if sck["seeds"] != SEEDS or sck["epochs"] != SRC_EPOCHS:
            raise SystemExit(f"STOP: {src_file} was made with other settings; move it away to retrain")
        print(f"[source] reusing {src_file} (seed {sck['median_seed']})", flush=True)
    elif SUMMARY_ONLY:
        raise SystemExit(f"STOP: FS_SUMMARY_ONLY=1 needs {src_file}; run at least one rate first")
    else:
        crit_src = FocalBCEWithLogitsLoss(pos_weight=compute_pos_weights(src_train_ds, max_weight=20.0),
                                          gamma=1.5, label_smoothing=0.02)
        states, scores = [], []
        for s in SEEDS:
            torch.manual_seed(s)
            np.random.seed(s)
            m = fit(build(), src_train_ds, val_es_ds, crit_src, LR_INIT, SRC_EPOCHS, PATIENCE)
            states.append(cpu_state(m))
            scores.append(auroc_mean(predict(m, val_es_ds), val_es_ds))
            print(f"[source] seed {s}: val_es incident AUROC {scores[-1]:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        mid = int(np.argsort(scores)[len(scores) // 2])
        sck = dict(states=states, scores=scores, seeds=SEEDS, epochs=SRC_EPOCHS,
                   median_seed=SEEDS[mid], source=states[mid])
        torch.save(sck, src_file)
        print(f"[source] canonical source: seed {SEEDS[mid]}", flush=True)
    src_state = sck["source"]

    # ── UPDATES (script17 conventions) ──
    st = calculate_train_stats(tr_raw, cols)
    train_df, val_df, test_df = normalize(tr_raw, st), normalize(va_raw, st), normalize(te_raw, st)
    rows = lambda ids, src=False: (val_df if src else test_df).filter(pl.col("stay_id").is_in([int(x) for x in ids]))
    eval_ds = {e: mk(rows(SEQ["era_eval_stays"][e], src=(e == SRC_KEY))) for e in EVAL_ERAS}
    STEP_DS = {}
    for t in STEPS:
        c = COH[t]
        if not c.get("adapt_train_stays"):
            continue
        _tr = mk(rows(c["adapt_train_stays"] + c.get("replay_stays", [])))
        STEP_DS[t] = (_tr, mk(rows(c["adapt_val_es_stays"])), mk(rows(c["adapt_val_sel_stays"])),
                      make_adapt_criterion(_tr, max_weight=AL["max_weight"], gamma=AL["gamma"],
                                           label_smoothing=AL["label_smoothing"]))
    steps_used = [t for t in STEPS if t in STEP_DS]
    last_sel = STEP_DS[steps_used[-1]][2]          # selection split of the last update (as script17)
    final = steps_used[-1]
    eras_cmp = [e for e in EVAL_ERAS if e != SRC_KEY]
    masks = {(e, i): incident_mask(eval_ds[e], lbl) for e in eras_cmp for i, lbl in enumerate(LABEL_COLS)}

    def stats(vals):
        return dict(mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)

    def same_stays(z, e, what):
        if not np.array_equal(z[f"stayids__{ekey(e)}"], np.array(eval_ds[e].stay_ids)):
            raise SystemExit(f"STOP: stay order of {what} differs from this run's {e} cohort")

    # ── The paper's model, read from its saved runs (nothing retrained) ──
    paper, paper_sel = {}, {}      # paper[tag][(era, i, arm)] = AUROC stats; paper_sel[arm][tag] = mean sel AUROC
    for tag in PAPER_RATES:
        f, sf = Path(f"per_era_predictions_seeds_lr{tag}.npz"), Path(f"seed_floor_lr{tag}.json")
        if not (f.exists() and sf.exists()):
            print(f"[paper] lr {tag}: saved run missing, no comparison at this rate", flush=True)
            continue
        z = np.load(f, allow_pickle=True)
        paper[tag] = {}
        for (e, i), m in masks.items():
            same_stays(z, e, f)
            y = eval_ds[e].labels[m, i]
            for arm in ARMS:
                paper[tag][(e, i, arm)] = stats([roc_auc_score(y, z[f"probs__{ekey(e)}__{arm}__seed{s}"][m, i])
                                                 for s in SOURCE_SEEDS])
        sel = json.loads(sf.read_text())["sel_auc"]
        for arm in ARMS:
            paper_sel.setdefault(arm, {})[tag] = float(np.mean([sel[arm][str(s)] for s in SOURCE_SEEDS]))

    # ── Source only, before any update: architecture cost, separate from update cost ──
    src_m = build()
    src_m.load_state_dict(src_state)
    za = np.load("per_era_predictions.npz", allow_pickle=True) if Path("per_era_predictions.npz").exists() else None
    src_pred = {e: predict(src_m, eval_ds[e]) for e in eras_cmp}
    source_rows = []
    for (e, i), m in masks.items():
        y = eval_ds[e].labels[m, i]
        pa = None
        if za is not None:
            same_stays(za, e, "per_era_predictions.npz")
            pa = float(roc_auc_score(y, za[f"probs__{ekey(e)}__A"][m, i]))
        source_rows.append(dict(era=e, label=LABEL_COLS[i], scorefusion=float(roc_auc_score(y, src_pred[e][m, i])),
                                paper=pa))

    # ── Explanations of the source, final era (reused by every rate) ──
    xs_all, xt_all, _ = next(iter(torch.utils.data.DataLoader(eval_ds[final], batch_size=len(eval_ds[final]),
                                                              shuffle=False)))
    expl_in, a_src = {}, {}
    for i, lbl in enumerate(LABEL_COLS):
        m = incident_mask(eval_ds[final], lbl)
        expl_in[i] = (xs_all[torch.from_numpy(m)], xt_all[torch.from_numpy(m)], int(m.sum()))
        a_src[i] = explain(src_m, expl_in[i][0], expl_in[i][1], i)[0]
    pairs = [(a, b) for k, a in enumerate(SEEDS) for b in SEEDS[k + 1:]]

    def run_rate(tag):
        lr, t1 = float(tag), time.time()
        STATES, preds, sel_auc = {}, {a: {} for a in ARMS}, {a: {} for a in ARMS}
        for arm in ARMS:
            for s in SEEDS:
                torch.manual_seed(s)
                np.random.seed(s)
                model = build()
                model.load_state_dict(src_state)
                model.set_arm(arm)
                for t in steps_used:
                    a_tr, a_es, _, crit = STEP_DS[t]
                    model = fit(model, a_tr, a_es, crit, lr, UPD_EPOCHS, ADAPT_PATIENCE)
                    state = cpu_state(model)
                    if arm == "B":
                        for name, v in src_state.items():
                            if name.startswith(FROZEN_IN_B) and not torch.equal(v, state[name]):
                                raise SystemExit(f"STOP: lr {tag} B seed {s} step {t}: frozen parameter {name} moved")
                    STATES.setdefault(f"{arm}__seed{s}", []).append(state)
                preds[arm][s] = {e: predict(model, eval_ds[e]) for e in EVAL_ERAS}
                sel_auc[arm][str(s)] = float(auroc_mean(predict(model, last_sel), last_sel))
                print(f"[lr {tag}] {arm} seed {s} done, selection AUROC {sel_auc[arm][str(s)]:.4f}  "
                      f"({time.time() - t0:.0f}s)", flush=True)
        torch.save({"states": STATES, "steps": steps_used, "source": src_state, "lr": lr},
                   OUT / f"scorefusion_lr{tag}_states.pt")

        dump = {}
        for e in EVAL_ERAS:
            dump[f"labels__{ekey(e)}"] = eval_ds[e].labels
            dump[f"stayids__{ekey(e)}"] = np.array(eval_ds[e].stay_ids)
            for a in ARMS:
                for s in SEEDS:
                    dump[f"probs__{ekey(e)}__{a}__seed{s}"] = preds[a][s][e]
        np.savez(OUT / f"scorefusion_lr{tag}_predictions.npz", **dump)

        auc_rows = []
        for (e, i), m in masks.items():
            y = eval_ds[e].labels[m, i]
            for arm in ARMS:
                auc_rows.append(dict(era=e, label=LABEL_COLS[i], arm=arm, lr=lr,
                                     scorefusion=stats([roc_auc_score(y, preds[arm][s][e][m, i]) for s in SEEDS]),
                                     paper_same_lr=paper.get(tag, {}).get((e, i, arm))))

        expl_rows = []
        for i, lbl in enumerate(LABEL_COLS):
            xs, xt, n = expl_in[i]
            for arm in ARMS:
                A = {}
                for s in SEEDS:
                    mm = build()
                    mm.load_state_dict(STATES[f"{arm}__seed{s}"][-1])
                    A[s] = explain(mm, xs, xt, i)[0]
                row = dict(era=final, label=lbl, arm=arm, lr=lr, n=n)
                for stream, sl in (("physio", slice(0, NP)), ("treat", slice(NP, None))):
                    row[f"stability_{stream}"] = float(np.mean([np.nanmean(rowwise_spearman(a_src[i][:, sl], A[s][:, sl]))
                                                                for s in SEEDS]))
                    row[f"seed_agreement_{stream}"] = float(np.mean([np.nanmean(rowwise_spearman(A[a][:, sl], A[b][:, sl]))
                                                                     for a, b in pairs]))
                if arm == "B" and row["stability_physio"] < 0.9999:
                    raise SystemExit(f"STOP: lr {tag}: B physiological stability {row['stability_physio']:.6f} "
                                     f"< 0.9999; the rank guarantee failed, check the model")
                expl_rows.append(row)

        res = dict(smoke=SMOKE, seeds=SEEDS, tag=tag, lr=lr, steps=steps_used,
                   sel_auc=sel_auc, selection_metric="incident AUROC (mean over labels), last update's selection split",
                   source_median_seed=sck["median_seed"], source_val_es_auroc=sck["scores"],
                   auroc=auc_rows, explanations=expl_rows, minutes=round((time.time() - t1) / 60, 1))
        (OUT / f"scorefusion_lr{tag}_results.json").write_text(json.dumps(res, indent=1))

        fmt = lambda d: "   n/a      " if d is None else f"{d['mean']:.3f}±{d['sd']:.3f}"
        print("\n" + "=" * 96)
        print(f"SCORE-FUSION MODEL, lr {tag}{'  (SMOKE TEST: numbers mean nothing)' if SMOKE else ''}")
        print("=" * 96)
        print("selection AUROC (mean over seeds): " +
              ", ".join(f"{a} {np.mean(list(sel_auc[a].values())):.4f}" for a in ARMS))
        print(f"{'era':12s} {'target':6s} arm | score-fusion | paper, same lr")
        for r in auc_rows:
            print(f"{r['era']:12s} {r['label'][6:12]:6s} {r['arm']:3s} | {fmt(r['scorefusion'])}  | "
                  f"{fmt(r['paper_same_lr'])}")
        print(f"Final era ({final}), Integrated Gradients:")
        for r in expl_rows:
            print(f"  {r['label'][6:12]:6s} {r['arm']}  stability vs source: phys {r['stability_physio']:.4f} "
                  f"treat {r['stability_treat']:.3f} | seed agreement: phys {r['seed_agreement_physio']:.3f} "
                  f"treat {r['seed_agreement_treat']:.3f}")
        print(f"Saved -> {OUT}/scorefusion_lr{tag}_results.json  ({res['minutes']} min)\n", flush=True)

    for tag in RATES:
        run_rate(tag)

    # ── SUMMARY: 5-seed selection for both models, tuned vs tuned, source only ──
    runs = {}
    for f in sorted(OUT.glob("scorefusion_lr*_results.json")):
        r = json.loads(f.read_text())
        if r.get("smoke") == SMOKE and r.get("seeds") == SEEDS and "sel_auc" in r:
            runs[r["tag"]] = r
    if not runs:
        print("[summary] no per-rate results yet")
        return
    sf_sel = {arm: {t: float(np.mean(list(r["sel_auc"][arm].values()))) for t, r in runs.items()} for arm in ARMS}
    cands = {arm: sorted(set(runs) & set(paper_sel.get(arm, {})), key=float) for arm in ARMS}
    missing = sorted(set(PAPER_RATES) - set(runs), key=float)
    best_sf = {arm: max(cands[arm], key=sf_sel[arm].get) if cands[arm] else None for arm in ARMS}
    best_pp = {arm: max(cands[arm], key=paper_sel[arm].get) if cands[arm] else None for arm in ARMS}

    tuned = []
    for (e, i), m in masks.items():
        for arm in ARMS:
            if best_sf[arm] is None:
                continue
            sf = next(x["scorefusion"] for x in runs[best_sf[arm]]["auroc"]
                      if x["era"] == e and x["label"] == LABEL_COLS[i] and x["arm"] == arm)
            pp = paper[best_pp[arm]][(e, i, arm)]
            tuned.append(dict(era=e, label=LABEL_COLS[i], arm=arm, scorefusion_rate=best_sf[arm], scorefusion=sf,
                              paper_rate=best_pp[arm], paper=pp, diff=sf["mean"] - pp["mean"]))
    expl_best = [x for arm in ARMS if best_sf[arm] for x in runs[best_sf[arm]]["explanations"] if x["arm"] == arm]

    summ = dict(smoke=SMOKE, seeds=SEEDS, rates_run=sorted(runs, key=float), paper_rates_not_run=missing,
                selection_rule=SEL_RULE, candidate_rates=cands,
                scorefusion_selection=sf_sel, paper_selection=paper_sel,
                scorefusion_best=best_sf, paper_best=best_pp,
                source_only=source_rows, tuned_vs_tuned=tuned, explanations_at_best=expl_best)
    (OUT / "scorefusion_summary.json").write_text(json.dumps(summ, indent=1))

    print("=" * 96)
    print(f"SUMMARY{'  (SMOKE TEST: numbers mean nothing)' if SMOKE else ''}   rates run {summ['rates_run']}")
    if missing:
        print(f"  NOTE: paper rates not run yet {missing}; selection is over {cands} only")
    print("=" * 96)
    for arm in ARMS:
        print(f"{arm}: selection AUROC by rate  score-fusion "
              + ", ".join(f"{t} {sf_sel[arm][t]:.4f}" for t in sorted(sf_sel[arm], key=float))
              + "  | paper " + ", ".join(f"{t} {v:.4f}" for t, v in sorted(paper_sel.get(arm, {}).items(),
                                                                         key=lambda kv: float(kv[0])))
              + f"  -> chosen: score-fusion {best_sf[arm]}, paper {best_pp[arm]}")
    print(f"\nSource only (no update):  {'era':12s} {'target':6s} | score-fusion | paper (arm A)")
    for r in source_rows:
        pa = "  n/a" if r["paper"] is None else f"{r['paper']:.3f}"
        print(f"                          {r['era']:12s} {r['label'][6:12]:6s} | {r['scorefusion']:.3f}        | {pa}")
    print(f"\nTuned vs tuned (each model at its own 5-seed rate):")
    print(f"{'era':12s} {'target':6s} arm | score-fusion (rate)  | paper (rate)         | diff")
    for r in tuned:
        print(f"{r['era']:12s} {r['label'][6:12]:6s} {r['arm']:3s} | {r['scorefusion']['mean']:.3f}±{r['scorefusion']['sd']:.3f}"
              f" ({r['scorefusion_rate']:4s}) | {r['paper']['mean']:.3f}±{r['paper']['sd']:.3f} ({r['paper_rate']:4s})"
              f" | {r['diff']:+.3f}")
    print(f"\nSaved -> {OUT}/scorefusion_summary.json  ({(time.time() - t0) / 60:.1f} min total)")


if __name__ == "__main__":
    main()
