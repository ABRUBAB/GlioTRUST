"""Trust layer of the final GlioTRUST on data version 2 (calibration, conformal sets, answer-or-refer;
plus the decision curves and subgroup checks). Saved predictions only: no GPU, no fresh-test data.

  python scripts/evaluate/trust_v2.py [--n-boot 1000]

Models with saved validation predictions (needed for calibration and conformal sets):
  GlioTRUST (final, dn121v2_rad), GlioTRUST without the expert (dn121v2), standard DenseNet-121 and ResNet-18 (image only).
Settings: LOCO = each hospital never seen in training (primary), test folds (cv), UCSD first scans (external; the 5
cv-fold models). Calibration data are always the run's own inner-validation patients, who come from the training
hospitals only: never a test, held-out-hospital or external patient. The validation patients differ between seeds,
so everything is fitted per seed and then averaged.
1. Calibration of the IDH probability and the WHO type: raw, and after temperature scaling (one temperature per seed,
   fitted on that seed's validation patients), 3-seed mean of the probabilities. Per hospital and pooled: n, mutant
   rate, mean predicted, ECE (15 equal-width bins), Brier, calibration slope and intercept (logistic recalibration),
   WHO type NLL and classwise ECE. Pooled LOCO: patient bootstrap (stratified by hospital) CIs for ECE and Brier and
   the paired Brier difference from GlioTRUST. Reliability-curve data (10 bins).
2. Conformal sets at 90 % (alpha 0.1) for the WHO type and IDH, one seed at a time, each calibrated on its own
   validation patients: LAC, APS, class-conditional LAC, hospital-conditional LAC (an unseen hospital falls back to
   the pooled calibration set) and covariate-shift weighted LAC (clinical_eval.shift_weights). Coverage, mean set
   size, singleton rate and singleton accuracy per hospital, pooled and UCSD; mean over seeds 0-2 (with min and max).
3. Answer or refer: risk-coverage of the IDH call (confidence max(p, 1 - p), cut-off 0.5) and of the WHO type
   (arg-max) for the 3-seed ensembles at unseen hospitals, every model of the main table; AURC, accuracy at 90 / 80 /
   60 % coverage, the paired AURC difference from GlioTRUST (bootstrap as in 1); curve data for the figure.
4. Decision curves (clinical_eval.decision_curves): IDH-mutant, glioblastoma (IDH-wildtype), MGMT methylated;
   LOCO and test folds; net-benefit differences from GlioTRUST at 0.1 / 0.2 / 0.3 / 0.5.
5. Subgroups (clinical_eval.subgroups: age band, sex, field strength, vendor, tumour volume, hospital): AUROC and the
   equalised-odds gaps of the IDH call; test folds and LOCO.
Writes $GLIOTRUST_RESULTS/v2/analysis/trust_*.csv and trust_tables.md. Reads the aggregated predictions of
scripts/evaluate/analyze.py (see docs/PIPELINE.md for the results folder layout).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
sys.path.insert(0, str(Path(__file__).resolve().parent))      # sibling scripts
import clinical_eval as ce  # noqa: E402
import story_tables as st  # noqa: E402
from gliotrust import metrics, paths, uq  # noqa: E402

RES = paths.RESULTS / "v2"
OUT = RES / "analysis"
INDEX = RES / "index_v2.csv"
STORE = paths.META / "radiomics_store_v2.npz"
OURS, CLIN, FLOOR = st.OURS, st.CLIN, st.FLOOR
T3 = ["p_t3_0", "p_t3_1", "p_t3_2"]
COHORTS = ["tcga", "ucsf", "upenn", "utsw"]
SEEDS = (0, 1, 2)
RUNS = {OURS: "lab/fusion/runs/dn121v2_rad/dn121v2_rad", "densenet121": "lab/dn121v2/runs/dn121v2/dn121v2",
        "std:densenet121": "lab/std_dn121/runs/std_dn121/std_dn121", "std:resnet18": "lab/std_r18/runs/std_r18/std_r18"}
JOBS = ([("LOCO", "loco", c, "test") for c in COHORTS] + [("test folds", "cv", k, "test") for k in range(5)]
        + [("UCSD first scans", "cv", k, "external") for k in range(5)])
REFER = [OURS, "densenet121", "std:densenet121", "std:resnet18", "classical:all:catboost", "radiomics expert",
         "brain2vec", CLIN, FLOOR]
ALPHA = 0.1


def name(m):
    return st.NAMES.get(m, m)


def load_run(m, split, key, seed, part, lab):
    d = pd.read_csv(RES / f"{RUNS[m]}_{split}{key}_s{seed}_pred_{part}.csv", low_memory=False)
    return d.drop(columns=["idh", "type3", "cohort"], errors="ignore").merge(lab, on="pid", how="left")


def strat_boot(groups, n_boot, rng):
    """Index draws of a patient bootstrap stratified by hospital."""
    idx = [np.where(groups == g)[0] for g in np.unique(groups)]
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(i, len(i)) for i in idx])


# ----------------------------------------------------------------------------------------------- 1. calibration
def classwise_ece(y, P):
    return float(np.mean([metrics.ece((y == c).astype(float), P[:, c]) for c in range(P.shape[1])]))


def nll3(y, P):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-7, 1)).mean())


def calibrated_predictions(lab, first):
    """Per model and setting: one row per patient with raw and temperature-scaled 3-seed mean probabilities."""
    out, temps = [], []
    for m in RUNS:
        for setting, split, key, part in JOBS:
            seeds = []
            for s in SEEDS:
                va, te = load_run(m, split, key, s, "val", lab), load_run(m, split, key, s, part, lab)
                if part == "external":
                    te = te[te.pid.isin(first)]
                v = va[va.idh.notna()]
                t_idh = uq.fit_temperature(uq.logit(v.p_idh.values), v.idh.values)
                v3 = va[va.type3.notna()]
                t_t3 = uq.fit_temperature(np.log(np.clip(v3[T3].values, 1e-7, 1)), v3.type3.values)
                temps.append({"model": m, "split": f"{split}{key}", "seed": s, "T_idh": t_idh, "T_type3": t_t3})
                P3 = uq.apply_temperature_multi(te[T3].values, t_t3)
                seeds.append(pd.DataFrame({"pid": te.pid.values, "raw_idh": te.p_idh.values,
                                           "cal_idh": uq.apply_temperature_binary(te.p_idh.values, t_idh),
                                           **{f"raw_t3_{c}": te[T3[c]].values for c in range(3)},
                                           **{f"cal_t3_{c}": P3[:, c] for c in range(3)}}))
            d = pd.concat(seeds).groupby("pid", as_index=False).mean()
            out.append(d.assign(model=m, setting=setting, split=f"{split}{key}"))
    d = pd.concat(out, ignore_index=True)
    ext = d.setting.eq("UCSD first scans")                     # one prediction per patient: mean of the 5 fold models
    d = pd.concat([d[~ext], d[ext].groupby(["model", "setting", "pid"], as_index=False).mean(numeric_only=True)])
    return d.merge(lab, on="pid", how="left"), pd.DataFrame(temps)


def calib_row(g):
    r = {"n": len(g)}
    k = g.idh.notna()
    y = g.idh[k].values.astype(int)
    r.update(idh_n=len(y), idh_rate=float(y.mean()) if len(y) else np.nan)
    for v in ("raw", "cal"):
        p = g[f"{v}_idh"][k].values
        if len(y) and 0 < y.sum() < len(y):
            a, b = metrics.calibration_slope_intercept(y, p)
            r.update({f"{v}_mean_p": float(p.mean()), f"{v}_ece": metrics.ece(y, p), f"{v}_brier": float(np.mean((p - y) ** 2)),
                      f"{v}_slope": b, f"{v}_intercept": a})
    t = g[g.type3.notna()]
    if len(t) and t.type3.nunique() > 1:
        y3 = t.type3.values.astype(int)
        for v in ("raw", "cal"):
            P = t[[f"{v}_t3_{c}" for c in range(3)]].values
            r.update({f"{v}_t3_nll": nll3(y3, P), f"{v}_t3_cw_ece": classwise_ece(y3, P)})
    return pd.Series(r)


def calibration(d, n_boot, rng):
    keys = ["setting", "model"]
    per = d.groupby(keys + ["cohort"]).apply(calib_row).reset_index()
    pooled = d[d.setting.ne("UCSD first scans")].groupby(keys).apply(calib_row).reset_index().assign(cohort="all")
    tab = pd.concat([per, pooled], ignore_index=True)
    boot = []                                                   # pooled LOCO CIs + paired Brier difference
    loco = d[d.setting.eq("LOCO") & d.idh.notna()]
    ref = loco[loco.model.eq(OURS)].set_index("pid")
    for m in RUNS:
        x = loco[loco.model.eq(m)].set_index("pid").loc[ref.index]
        y, g = x.idh.values.astype(int), x.cohort.values
        for v in ("raw", "cal"):
            p, pr = x[f"{v}_idh"].values, ref[f"{v}_idh"].values
            b = np.array([(metrics.ece(y[i], p[i]), np.mean((p[i] - y[i]) ** 2), np.mean((pr[i] - y[i]) ** 2) - np.mean((p[i] - y[i]) ** 2))
                          for i in strat_boot(g, n_boot, rng)])
            delta = np.mean((pr - y) ** 2) - np.mean((p - y) ** 2)
            boot.append({"model": m, "version": v, "ece": metrics.ece(y, p), "ece_lo": np.quantile(b[:, 0], 0.025),
                         "ece_hi": np.quantile(b[:, 0], 0.975), "brier": float(np.mean((p - y) ** 2)),
                         "brier_lo": np.quantile(b[:, 1], 0.025), "brier_hi": np.quantile(b[:, 1], 0.975),
                         "brier_ours_minus_model": delta, "delta_lo": np.quantile(b[:, 2], 0.025),
                         "delta_hi": np.quantile(b[:, 2], 0.975),
                         "delta_p": min(1.0, 2 * min((b[:, 2] <= 0).mean(), (b[:, 2] >= 0).mean())) if m != OURS else np.nan})
    curve = []
    edges = np.linspace(0, 1, 11)
    for (setting, m), g in d[d.idh.notna()].groupby(["setting", "model"]):
        y = g.idh.values.astype(int)
        for v in ("raw", "cal"):
            p = g[f"{v}_idh"].values
            b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, 9)
            for k in range(10):
                if (b == k).any():
                    curve.append({"setting": setting, "model": m, "version": v, "bin": k, "n": int((b == k).sum()),
                                  "mean_p": float(p[b == k].mean()), "observed": float(y[b == k].mean())})
    return tab, pd.DataFrame(boot), pd.DataFrame(curve)


# ------------------------------------------------------------------------------------------------- 2. conformal
def conformal(ix, R, lab, first):
    rec, wcache = [], {}
    for m in RUNS:
        for setting, split, key, part in JOBS:
            for s in SEEDS:
                cal, te = load_run(m, split, key, s, "val", lab), load_run(m, split, key, s, part, lab)
                if part == "external":
                    te = te[te.pid.isin(first)]
                ck = (split, key, s, part)
                if ck not in wcache:                            # the same patients for every model of one seed
                    wcache[ck] = ce.shift_weights(cal.pid.values, te.pid.values, R)
                wc, wt = wcache[ck]
                for task in ("type3", "idh"):
                    c, t = cal[cal[task].notna()], te[te[task].notna()]
                    y = t[task].values.astype(int)
                    for v, kw in ce.VARIANTS.items():
                        kw = dict(kw)
                        if kw.pop("weighted", False):
                            kw.update(w_cal=wc.reindex(c.pid).values, w_test=wt.reindex(t.pid).values)
                        if kw.pop("site", False):
                            kw.update(mondrian_cal=c.cohort.values, mondrian_test=t.cohort.values)
                        sets = uq.conformal_sets(ce.probs(c, task), c[task].values.astype(int), ce.probs(t, task), ALPHA, **kw)
                        rec.append(pd.DataFrame({"setting": setting, "model": m, "task": task, "variant": v, "seed": s,
                                                 "split": f"{split}{key}", "group": t.cohort.values,
                                                 "covered": sets[np.arange(len(y)), y], "size": sets.sum(1)}))
    r = pd.concat(rec, ignore_index=True)

    def summ(g):
        one = g["size"].eq(1)
        return pd.Series({"n": len(g), "coverage": g.covered.mean(), "mean_set_size": g["size"].mean(),
                          "singleton_rate": one.mean(), "singleton_accuracy": g.covered[one].mean() if one.any() else np.nan,
                          "empty_rate": g["size"].eq(0).mean()})
    keys = ["setting", "model", "task", "variant"]
    inside = r[r.setting.ne("UCSD first scans")]
    per = inside.groupby(keys + ["seed", "group"]).apply(summ).reset_index()
    pooled = inside.groupby(keys + ["seed"]).apply(summ).reset_index().assign(group="all")
    ucsd = (r[r.setting.eq("UCSD first scans")].groupby(keys + ["seed", "split"]).apply(summ).reset_index()
            .groupby(keys + ["seed"]).mean(numeric_only=True).reset_index().assign(group="ucsd"))
    t = pd.concat([per, pooled, ucsd], ignore_index=True)
    agg = t.groupby(keys + ["group"]).agg(n=("n", "mean"), coverage=("coverage", "mean"), coverage_min=("coverage", "min"),
                                          coverage_max=("coverage", "max"), mean_set_size=("mean_set_size", "mean"),
                                          singleton_rate=("singleton_rate", "mean"),
                                          singleton_accuracy=("singleton_accuracy", "mean"),
                                          empty_rate=("empty_rate", "mean"), seeds=("seed", "nunique")).reset_index()
    return agg


# ------------------------------------------------------------------------------------------- 3. answer or refer
def refer(s, n_boot, rng):
    grid = np.round(np.arange(0.05, 1.0001, 0.01), 2)
    curves, rows = [], []
    loco = s["loco"]
    ref = ce.get(s, "loco", OURS).set_index("pid")
    for task in ("idh", "who_type"):
        col = "idh" if task == "idh" else "type3"
        base = ref[ref[col].notna()]
        for m in REFER:
            d = ce.get(s, "loco", m)
            if d.empty:
                continue
            x = d.set_index("pid").reindex(base.index)
            ok_rows = x[T3 if task == "who_type" else ["p_idh"]].notna().all(axis=1).values
            b, x = base[ok_rows], x[ok_rows]
            y = b[col].values.astype(int)

            def conf_ok(z):
                if task == "idh":
                    p = z.p_idh.values
                    return np.maximum(p, 1 - p), ((p >= 0.5).astype(int) == y)
                P = z[T3].values
                return P.max(1), (P.argmax(1) == y)
            c, ok = conf_ok(x)
            cr, okr = conf_ok(b)
            rc = uq.risk_coverage(c, ok)
            acc = lambda cov, cc, oo: float(np.mean(oo[np.argsort(-cc, kind="stable")][: int(round(cov * len(oo)))]))
            for g in grid:
                curves.append({"task": task, "model": m, "coverage": g, "accuracy": acc(g, c, ok)})
            aurc = lambda cc, oo: float(uq.risk_coverage(cc, oo)["aurc"])
            bs = np.array([aurc(c[i], ok[i]) - aurc(cr[i], okr[i]) for i in strat_boot(b.cohort.values, n_boot, rng)])
            rows.append({"task": task, "model": m, "name": name(m), "n": len(y), "aurc": rc["aurc"],
                         "acc_100": float(ok.mean()), "acc_90": acc(0.9, c, ok), "acc_80": acc(0.8, c, ok),
                         "acc_60": acc(0.6, c, ok), "aurc_model_minus_ours": aurc(c, ok) - aurc(cr, okr),
                         "lo": np.quantile(bs, 0.025), "hi": np.quantile(bs, 0.975),
                         "p": min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())) if m != OURS else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(curves)


# ---------------------------------------------------------------------------------- 4-5. decision curves, subgroups
def configure_ce():
    ce.FULL = [OURS]
    ce.IMAGING = ["densenet121", "std:densenet121", "std:resnet18", "classical:all:catboost"]
    ce.FAMILIES = {"full system": (OURS, ["densenet121", "std:densenet121", "std:resnet18", "classical:all:catboost", CLIN, FLOOR])}


def per_setting(fn, s, *args):
    """Run a clinical_eval function (written for the keys cv / primary) once on the test folds and once on LOCO."""
    out = []
    for setting in ("loco", "cv"):
        empty = s[setting].iloc[:0]
        r = fn({"cv": s[setting], "primary": empty, "loco": empty}, *args)
        r = r if isinstance(r, tuple) else (r,)
        out.append(tuple(x.assign(setting=setting) for x in r))
    return tuple(pd.concat(parts, ignore_index=True) for parts in zip(*out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    ix = pd.read_csv(INDEX, low_memory=False, dtype={"timepoint": str})
    lab = ix[["pid", "idh", "type3", "cohort"]].drop_duplicates("pid")
    e = ix[ix.role.eq("external")]
    first = set(e.assign(patient=e.cohort + "-" + e.subject.astype(str)).sort_values("timepoint").groupby("patient").pid.first())
    R = ce.store(ix, STORE)
    s = st.load(RES, INDEX, STORE)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)

    d, temps = calibrated_predictions(lab, first)
    cal, cal_boot, cal_curve = calibration(d, a.n_boot, rng)
    for k, t in (("calibration", cal), ("calibration_pooled_ci", cal_boot), ("calibration_curve", cal_curve), ("temperatures", temps)):
        t.to_csv(OUT / f"trust_{k}.csv", index=False)
    print(cal[cal.setting.eq("LOCO")][["model", "cohort", "idh_n", "idh_rate", "raw_mean_p", "raw_ece", "cal_ece",
                                        "raw_brier", "cal_brier", "raw_slope", "cal_slope"]].round(3).to_string(index=False), flush=True)
    print(cal_boot.round(4).to_string(index=False), flush=True)

    conf = conformal(ix, R, lab, first)
    conf.to_csv(OUT / "trust_conformal.csv", index=False)
    show = conf[conf.group.isin(["all", "ucsd"]) | conf.setting.eq("LOCO")]
    print(show.pivot_table(index=["setting", "group", "task", "variant"], columns="model", values="coverage").round(3).to_string(), flush=True)

    rr, rc = refer(s, a.n_boot, rng)
    rr.to_csv(OUT / "trust_aurc.csv", index=False)
    rc.to_csv(OUT / "trust_refer_curve.csv", index=False)
    print(rr.round(4).to_string(index=False), flush=True)

    configure_ce()
    curves, delta = per_setting(lambda x: ce.decision_curves(x, a.n_boot, rng), s)
    sub, gaps = per_setting(lambda x: ce.subgroups(x, ce.attributes(ix, R)), s)
    for k, t in (("dca", curves), ("dca_delta", delta), ("subgroups", sub), ("subgroup_gaps", gaps)):
        t.to_csv(OUT / f"trust_{k}.csv", index=False)
    print(delta[delta.question.ne("MGMT methylated")].round(4).to_string(index=False), flush=True)
    print(gaps.round(3).to_string(index=False), flush=True)
    write_md(cal, cal_boot, conf, rr, delta, gaps)


def write_md(cal, cal_boot, conf, rr, delta, gaps):
    f = lambda t: t.round(3).to_markdown(index=False)
    lines = ["# Trust layer of the final GlioTRUST (data version 2; scripts/evaluate/trust_v2.py)", "",
             "## Calibration of the IDH probability at unseen hospitals (3-seed mean; temperature fitted on validation only)", "",
             f(cal[cal.setting.eq("LOCO")][["model", "cohort", "idh_n", "idh_rate", "raw_mean_p", "raw_ece", "cal_ece", "raw_brier",
                                             "cal_brier", "raw_slope", "cal_slope", "raw_t3_cw_ece", "cal_t3_cw_ece"]]),
             "", "## Pooled unseen hospitals: CIs and the Brier difference from GlioTRUST (positive = GlioTRUST worse)", "",
             f(cal_boot), "", "## Conformal sets at 90 %: pooled and UCSD (mean of seeds 0-2)", "",
             f(conf[conf.group.isin(["all", "ucsd"])][["setting", "model", "task", "variant", "group", "coverage", "coverage_min",
                                                       "coverage_max", "mean_set_size", "singleton_rate", "singleton_accuracy"]]),
             "", "## Conformal sets at 90 %: each unseen hospital", "",
             f(conf[conf.setting.eq("LOCO") & conf.group.ne("all")][["model", "task", "variant", "group", "coverage", "mean_set_size",
                                                                      "singleton_accuracy"]]),
             "", "## Answer or refer at unseen hospitals (AURC: lower is better; difference = model minus GlioTRUST)", "",
             f(rr.drop(columns=["model"])), "", "## Decision curves: net-benefit difference, GlioTRUST minus model", "",
             f(delta), "", "## Subgroup gaps (IDH call at 0.5)", "", f(gaps)]
    (OUT / "trust_tables.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
