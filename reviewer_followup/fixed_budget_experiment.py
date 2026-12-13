"""
reviewer_followup/fixed_budget_experiment.py: is it the learning rate, or the training length?

THE QUESTION (raised in review). Updates use early stopping, so a
larger learning rate may also train for a different number of steps. The paper's learning-rate
effect could therefore be an effect of the whole optimisation budget. This script measures
how long the paper's updates actually train at each rate, then repeats the updates with the
SAME number of steps at every rate and measures seed agreement again.

THE MODEL: the paper's TwoStreamModel and source (two_stream_models.pt), arms B (physiology
encoder frozen) and C (everything retrained), as script17.

PHASE A, the paper's protocol, instrumented: script17's fit() unchanged (Adam, weight decay
    1e-5, grad clip 1.0, ReduceLROnPlateau, early stopping on the adaptation early-stop split,
    best checkpoint restored), but it records per update the epochs run and the epoch whose
    weights are kept. Same schedule, cohorts, replay and loss as script17; 5 seeds.
    Its seed agreement should be close to the paper's (not bit-identical: script17's seed 42
    also ran a one-rate sweep fit first, which consumed random numbers).
PHASE B, fixed budget: every rate trains for exactly E epochs per update (same number of
    gradient steps for every rate, arm and seed), constant learning rate (no plateau
    scheduler, which would otherwise lower the rate by an amount that depends on the run),
    no early stopping, final weights kept. Everything else as phase A.
    E = FB_EPOCHS if set, otherwise the median kept epoch over all phase-A updates (rounded,
    at least 1): the training length the paper's models actually have.

Explanations as script33: Integrated Gradients, 50 steps, zero baseline, final era,
incident cohorts. Seed agreement = mean Spearman over the 10 seed pairs; stability = mean
Spearman with the source model. AUROC = incident AUROC, mean ± SD over seeds.

OUTPUTS (reviewer_followup/, never the paper's files)
    fixedbudget_phaseA.json    epochs per update, AUROC, seed agreement (reused if present)
    fixedbudget_results.json   phase A + phase B, and the budget E
    The console prints a summary block.

ENVIRONMENT
    FB_LRS=1e-4,3e-3   rates (default: the paper's four)
    FB_EPOCHS=10       force the fixed budget E
    FB_SMOKE=1         tiny code test: 2 seeds, at most 2 epochs, rates 3e-4,3e-3, writes to
                       reviewer_followup/smoke_fixedbudget/; its numbers mean nothing
Run from the repository root:  PYTHONPATH=. python reviewer_followup/fixed_budget_experiment.py
"""
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from models.architectures import TwoStreamModel
from script17_seed_floor import set_arm, predict, incident_mask, device, BASE_PATH
from script32_explanation_stability import rowwise_spearman, NP
from script33_nn_explanation_stability import explain
from utils.constants import (SEQ_FEATURES, TREATMENT_FEATURES, LABEL_COLS, SEQ_LEN, BATCH_SIZE,
                             ADAPT_EPOCHS, ADAPT_PATIENCE, SOURCE_SEEDS)
from utils.data_utils import load_enriched_split, calculate_train_stats, normalize, ICUDataset
from utils.train_utils import make_adapt_criterion

SMOKE = os.environ.get("FB_SMOKE") == "1"
OUT = Path("reviewer_followup") / ("smoke_fixedbudget" if SMOKE else "")
OUT.mkdir(parents=True, exist_ok=True)
RATES = os.environ.get("FB_LRS", "3e-4,3e-3" if SMOKE else "1e-4,3e-4,1e-3,3e-3").split(",")
SEEDS = list(SOURCE_SEEDS[:2] if SMOKE else SOURCE_SEEDS)
ARMS = ["B", "C"]
MAX_EPOCHS = 2 if SMOKE else ADAPT_EPOCHS


def _epoch(model, tr_ds, crit, opt):
    model.train()
    for xs, xt, y in DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True):
        opt.zero_grad()
        loss = crit(model(xs.to(device), xt.to(device)), y.to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()


@torch.no_grad()
def _val_loss(model, es_ds, crit):
    model.eval()
    tot = n = 0
    for xs, xt, y in DataLoader(es_ds, batch_size=512):
        tot += crit(model(xs.to(device), xt.to(device)), y.to(device)).item() * len(y)
        n += len(y)
    return tot / max(n, 1)


def fit_tracked(model, tr_ds, es_ds, crit, lr, epochs, patience):
    """script17.fit() step for step (no L2-SP: arms B and C), plus a record of its length."""
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=0.5)
    best, bstate, bad, kept, run = float("inf"), None, 0, 0, 0
    for ep in range(1, epochs + 1):
        _epoch(model, tr_ds, crit, opt)
        run = ep
        vl = _val_loss(model, es_ds, crit)
        sch.step(vl)
        if vl < best:
            best, bstate, bad, kept = vl, copy.deepcopy(model.state_dict()), 0, ep
        else:
            bad += 1
            if bad >= patience:
                break
    if bstate:
        model.load_state_dict(bstate)
    return model, dict(epochs_run=run, epoch_kept=kept, final_lr=opt.param_groups[0]["lr"])


def fit_fixed(model, tr_ds, crit, lr, epochs):
    """Exactly `epochs` epochs at a constant rate; final weights kept."""
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-5)
    for _ in range(epochs):
        _epoch(model, tr_ds, crit, opt)
    return model


def main():
    t0 = time.time()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "10")))
    split = json.loads(Path("eval_split.json").read_text())
    src_state = torch.load("two_stream_models.pt", map_location="cpu")["source"]
    SEQ = split["sequential"]
    EVAL_ERAS, SRC_KEY = SEQ["eval_eras"], SEQ["source_era_key"]
    STEPS, COH, AL = SEQ["adapt_steps"], SEQ["cohorts"], split["adapt_loss"]
    print(f"[fixed-budget] {'SMOKE TEST: numbers mean nothing' if SMOKE else 'full run'} | seeds {SEEDS} | "
          f"rates {RATES} | out {OUT}", flush=True)

    tr_raw = load_enriched_split(BASE_PATH, "train", SEQ_FEATURES, TREATMENT_FEATURES)
    va_raw = load_enriched_split(BASE_PATH, "val", SEQ_FEATURES, TREATMENT_FEATURES)
    te_raw = load_enriched_split(BASE_PATH, "test", SEQ_FEATURES, TREATMENT_FEATURES)
    st = calculate_train_stats(tr_raw, sorted(set(SEQ_FEATURES + TREATMENT_FEATURES)))
    train_df, val_df, test_df = normalize(tr_raw, st), normalize(va_raw, st), normalize(te_raw, st)
    mk = lambda df: ICUDataset(df, SEQ_FEATURES, TREATMENT_FEATURES, LABEL_COLS, SEQ_LEN)
    import polars as pl
    rows = lambda ids, src=False: (val_df if src else test_df).filter(pl.col("stay_id").is_in([int(x) for x in ids]))
    eval_ds = {e: mk(rows(SEQ["era_eval_stays"][e], src=(e == SRC_KEY))) for e in EVAL_ERAS}
    STEP_DS = {}
    for t in STEPS:
        c = COH[t]
        if not c.get("adapt_train_stays"):
            continue
        _tr = mk(rows(c["adapt_train_stays"] + c.get("replay_stays", [])))
        STEP_DS[t] = (_tr, mk(rows(c["adapt_val_es_stays"])),
                      make_adapt_criterion(_tr, max_weight=AL["max_weight"], gamma=AL["gamma"],
                                           label_smoothing=AL["label_smoothing"]))
    steps_used = [t for t in STEPS if t in STEP_DS]
    seq_dim, treat_dim = len(STEP_DS[steps_used[0]][0].seq_cols), len(STEP_DS[steps_used[0]][0].treat_cols)
    assert seq_dim == NP
    batches = {t: math.ceil(len(STEP_DS[t][0]) / BATCH_SIZE) for t in steps_used}
    final = steps_used[-1]
    eras_cmp = [e for e in EVAL_ERAS if e != SRC_KEY]
    print(f"[data] updates {steps_used}, batches per epoch {batches}", flush=True)

    build = lambda: TwoStreamModel(seq_dim, treat_dim, len(LABEL_COLS)).to(device)
    src_m = build()
    src_m.load_state_dict(src_state)
    xs_all, xt_all, _ = next(iter(DataLoader(eval_ds[final], batch_size=len(eval_ds[final]), shuffle=False)))
    expl_in, a_src = {}, {}
    for i, lbl in enumerate(LABEL_COLS):
        m = incident_mask(eval_ds[final], lbl)
        expl_in[i] = (xs_all[torch.from_numpy(m)], xt_all[torch.from_numpy(m)], int(m.sum()))
        a_src[i] = explain(src_m, expl_in[i][0], expl_in[i][1], i)[0]
    pairs = [(a, b) for k, a in enumerate(SEEDS) for b in SEEDS[k + 1:]]

    def run(tag, phase, E=None):
        lr = float(tag)
        finals, preds, lengths = {}, {a: {} for a in ARMS}, {a: [] for a in ARMS}
        for arm in ARMS:
            for s in SEEDS:
                torch.manual_seed(s)
                np.random.seed(s)
                model = set_arm(build(), arm)
                model.load_state_dict(src_state)
                for t in steps_used:
                    tr, es, crit = STEP_DS[t]
                    if phase == "A":
                        model, rec = fit_tracked(model, tr, es, crit, lr, MAX_EPOCHS, ADAPT_PATIENCE)
                        lengths[arm].append(dict(seed=s, step=t, **rec))
                    else:
                        model = fit_fixed(model, tr, crit, lr, E)
                    if arm == "B":
                        st_now = model.state_dict()
                        for name, v in src_state.items():
                            if name.startswith("physio.") and not torch.equal(v.cpu(), st_now[name].cpu()):
                                raise SystemExit(f"STOP: {phase} lr {tag} B seed {s} step {t}: {name} moved")
                finals[f"{arm}__seed{s}"] = copy.deepcopy(model.state_dict())
                preds[arm][s] = {e: predict(model, eval_ds[e]) for e in eras_cmp}
                print(f"[{phase} lr {tag}] {arm} seed {s} done  ({time.time() - t0:.0f}s)", flush=True)

        auc = []
        for e in eras_cmp:
            for i, lbl in enumerate(LABEL_COLS):
                m = incident_mask(eval_ds[e], lbl)
                y = eval_ds[e].labels[m, i]
                for arm in ARMS:
                    v = [roc_auc_score(y, preds[arm][s][e][m, i]) for s in SEEDS]
                    auc.append(dict(era=e, label=lbl, arm=arm, mean=float(np.mean(v)),
                                    sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0))
        expl = []
        for i, lbl in enumerate(LABEL_COLS):
            xs, xt, n = expl_in[i]
            for arm in ARMS:
                A = {}
                for s in SEEDS:
                    mm = build()
                    mm.load_state_dict(finals[f"{arm}__seed{s}"])
                    A[s] = explain(mm, xs, xt, i)[0]
                row = dict(era=final, label=lbl, arm=arm, n=n)
                for stream, sl in (("physio", slice(0, NP)), ("treat", slice(NP, None))):
                    row[f"stability_{stream}"] = float(np.mean([np.nanmean(rowwise_spearman(a_src[i][:, sl], A[s][:, sl]))
                                                                for s in SEEDS]))
                    row[f"seed_agreement_{stream}"] = float(np.mean([np.nanmean(rowwise_spearman(A[a][:, sl], A[b][:, sl]))
                                                                     for a, b in pairs]))
                expl.append(row)
        out = dict(lr=lr, auroc=auc, explanations=expl)
        if phase == "A":
            out["lengths"] = lengths
            out["epoch_kept_median"] = {a: float(np.median([r["epoch_kept"] for r in lengths[a]])) for a in ARMS}
            out["epochs_run_median"] = {a: float(np.median([r["epochs_run"] for r in lengths[a]])) for a in ARMS}
        else:
            out["epochs"] = E
        return out

    # ── PHASE A ──
    fa = OUT / "fixedbudget_phaseA.json"
    A = json.loads(fa.read_text()) if fa.exists() else {}
    if A and (A.get("seeds") != SEEDS or A.get("max_epochs") != MAX_EPOCHS):
        raise SystemExit(f"STOP: {fa} was made with other settings; move it away")
    A.setdefault("runs", {})
    for tag in RATES:
        if tag in A["runs"]:
            print(f"[A lr {tag}] reusing {fa}", flush=True)
            continue
        A["runs"][tag] = run(tag, "A")
        A.update(seeds=SEEDS, max_epochs=MAX_EPOCHS, batches_per_epoch=batches, steps=steps_used)
        fa.write_text(json.dumps(A, indent=1))

    kept_all = [r["epoch_kept"] for tag in RATES for arm in ARMS for r in A["runs"][tag]["lengths"][arm]]
    E = int(os.environ["FB_EPOCHS"]) if os.environ.get("FB_EPOCHS") else max(1, int(round(float(np.median(kept_all)))))
    print(f"[budget] median kept epoch over all phase-A updates {np.median(kept_all):.1f} -> E = {E}", flush=True)

    # ── PHASE B ──
    B = {tag: run(tag, "B", E) for tag in RATES}
    res = dict(smoke=SMOKE, seeds=SEEDS, rates=RATES, budget_epochs=E,
               budget_rule="FB_EPOCHS" if os.environ.get("FB_EPOCHS") else "median kept epoch over all phase-A updates",
               batches_per_epoch=batches, phaseA={t: A["runs"][t] for t in RATES}, phaseB=B,
               minutes=round((time.time() - t0) / 60, 1))
    (OUT / "fixedbudget_results.json").write_text(json.dumps(res, indent=1))

    # ── SUMMARY ──
    sa = lambda rows, arm, lbl, k: next(r[k] for r in rows if r["arm"] == arm and r["label"] == lbl)
    au = lambda rows, arm, lbl: next(r for r in rows if r["arm"] == arm and r["label"] == lbl and r["era"] == final)
    print("\n" + "=" * 110)
    print(f"FIXED-BUDGET CHECK{'  (SMOKE TEST: numbers mean nothing)' if SMOKE else ''}   budget E = {E} epochs per "
          f"update, constant rate, final weights")
    print("=" * 110)
    print("Phase A (paper protocol): epochs kept / run per update, median over seeds and updates")
    for tag in RATES:
        r = A["runs"][tag]
        kept = {a: [x["epoch_kept"] for x in r["lengths"][a]] for a in ARMS}
        ran = {a: [x["epochs_run"] for x in r["lengths"][a]] for a in ARMS}
        print(f"  lr {tag:5s} " + " | ".join(f"{a}: kept {np.median(kept[a]):4.1f} (range {min(kept[a])}-{max(kept[a])}), "
                                             f"run {np.median(ran[a]):4.1f}" for a in ARMS))
    print(f"\nFinal era ({final}), physiological seed agreement and AUROC   [A = paper protocol | B = fixed budget]")
    print(f"{'lr':6s} {'target':7s} | {'B arm: A':>9s} {'B':>6s} | {'C arm: A':>9s} {'C':>6s} | "
          f"{'AUROC B arm A/B':>16s} | {'AUROC C arm A/B':>16s}")
    for tag in RATES:
        for lbl in LABEL_COLS:
            ea, eb = A["runs"][tag]["explanations"], B[tag]["explanations"]
            aa, ab = A["runs"][tag]["auroc"], B[tag]["auroc"]
            print(f"{tag:6s} {lbl[6:13]:7s} | {sa(ea, 'B', lbl, 'seed_agreement_physio'):9.3f} "
                  f"{sa(eb, 'B', lbl, 'seed_agreement_physio'):6.3f} | {sa(ea, 'C', lbl, 'seed_agreement_physio'):9.3f} "
                  f"{sa(eb, 'C', lbl, 'seed_agreement_physio'):6.3f} | "
                  f"{au(aa, 'B', lbl)['mean']:.3f}/{au(ab, 'B', lbl)['mean']:.3f}      | "
                  f"{au(aa, 'C', lbl)['mean']:.3f}/{au(ab, 'C', lbl)['mean']:.3f}")
    print(f"\nTreatment-stream seed agreement, final era   [A | B]")
    for tag in RATES:
        print(f"  lr {tag:5s} " + "  ".join(
            f"{arm}-{lbl[6:10]} {sa(A['runs'][tag]['explanations'], arm, lbl, 'seed_agreement_treat'):.3f}|"
            f"{sa(B[tag]['explanations'], arm, lbl, 'seed_agreement_treat'):.3f}"
            for arm in ARMS for lbl in LABEL_COLS))
    print(f"\nSaved -> {OUT}/fixedbudget_results.json  ({res['minutes']} min)")


if __name__ == "__main__":
    main()
