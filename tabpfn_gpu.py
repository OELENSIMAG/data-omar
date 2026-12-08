"""
TabPFN model for the EasyVista challenge (SLA violation + resolution time) - GPU version.

Same protocol as sla_model.py, so the numbers are directly comparable with its table:
  - features : the full engineered set FE (v3: causal target encodings + load state), creation-time only
  - split    : train < 2024-01-01 | validation = 2024 Q1 | test >= 2024-04-01 (whole test set, not a sample)
  - threshold: chosen on validation, then the model is refitted on train + validation
  - metrics  : sla_model.report (AUC, PR-AUC, F1, Brier, MAE_log, MedAE_h)

TabPFN has no training: it reads a "context" of labelled tickets at prediction time. The context is capped
(--n-ctx), so all the history is used by bagging: bag 0 = the most recent tickets (closest to the test period,
matters because of drift), the other bags = random samples of the whole history. Predictions are averaged.
  classifier context: tickets with a known SLA label      -> P(sla_violated)
  regressor  context: closed tickets, target log(hours)   -> median resolution time
(TabPFN cannot use censored tickets: unlike the joint survival model, still-open tickets are dropped here.)

Files needed in the same folder: sla_model.py, raw_EV_data_challenge.csv
Optional (for the blends)      : test_predictions.csv, test_predictions_tcn.csv

Install:  pip install tabpfn==9.2.0 lightgbm pandas scikit-learn      (+ a CUDA build of torch)
Check  :  python3 tabpfn_gpu.py --smoke          (1-2 min, tiny sizes, only checks that everything runs)
Run    :  python3 tabpfn_gpu.py                  (writes test_predictions_tabpfn.csv and prints the table)
Options:  --n-ctx 10000 --n-bags 4 --n-estimators 8 --chunk 4000 --version v2 --device cuda
          out of GPU memory -> lower --chunk first, then --n-ctx
"""
import argparse, os, time, numpy as np, pandas as pd, torch
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion
from sla_model import load, features, report, best_thr, FE, CAT

ap = argparse.ArgumentParser()
ap.add_argument("--n-ctx", type=int, default=10000, help="tickets per context (v2 was pretrained up to 10k rows)")
ap.add_argument("--n-bags", type=int, default=4, help="number of contexts averaged")
ap.add_argument("--n-estimators", type=int, default=8, help="TabPFN internal ensemble size per context")
ap.add_argument("--chunk", type=int, default=4000, help="test rows per forward pass")
ap.add_argument("--version", default="v2", choices=[v.value for v in ModelVersion])
ap.add_argument("--device", default="cuda")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--features", default=None, help="optional pickle of the feature table (skips feature building)")
ap.add_argument("--smoke", action="store_true", help="tiny sizes, to check the script runs end to end")
A = ap.parse_args()
if A.smoke: A.n_ctx, A.n_bags, A.n_estimators, A.chunk = 500, 2, 1, 500
if A.device.startswith("cuda") and not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU visible to torch. Install a CUDA build of torch, or pass --device cpu (very slow).")
VERSION = ModelVersion(A.version)
HERE = os.path.dirname(os.path.abspath(__file__))
CAT_IDX = [FE.index(c) for c in CAT]


def num(d):
    """TabPFN input: float matrix, categories as integer codes, inf -> NaN (TabPFN handles NaN itself)."""
    X = d[FE].copy()
    for c in CAT: X[c] = X[c].cat.codes.replace(-1, np.nan)
    return X.replace([np.inf, -np.inf], np.nan).astype(np.float32).values


def contexts(pool):
    """bag 0 = most recent tickets; other bags = random samples of the whole history."""
    if len(pool) <= A.n_ctx: return [pool]
    return [pool.tail(A.n_ctx)] + [pool.sample(A.n_ctx, random_state=A.seed + b).sort_index() for b in range(1, A.n_bags)]


def predict(kind, pool, target, test, tag):
    """Average over the bags of P(violated) (kind='clf') or of the median log resolution time (kind='reg')."""
    Xt, out, bags = num(test), np.zeros(len(test)), contexts(pool)
    for b, ctx in enumerate(bags):
        t0 = time.time()
        cls = TabPFNClassifier if kind == "clf" else TabPFNRegressor
        m = cls.create_default_for_version(VERSION, n_estimators=A.n_estimators, device=A.device,
                                           categorical_features_indices=CAT_IDX, ignore_pretraining_limits=True,
                                           random_state=A.seed + b)
        y = ctx[target].values
        m.fit(num(ctx), y.astype(int) if kind == "clf" else y.astype(np.float32))
        for s in range(0, len(Xt), A.chunk):
            x = Xt[s:s + A.chunk]
            out[s:s + A.chunk] += m.predict_proba(x)[:, 1] if kind == "clf" else m.predict(x, output_type="median")
        del m
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        print(f"  {tag}: bag {b + 1}/{len(bags)} ({len(ctx)} tickets) done in {time.time() - t0:.0f}s", flush=True)
    return out / len(bags)


if __name__ == "__main__":
    T0 = time.time()
    if A.features: df = pd.read_pickle(A.features)
    else: df, _ = load(os.path.join(HERE, "raw_EV_data_challenge.csv")); df = features(df)
    print(f"features ready ({len(FE)} columns, {time.time() - T0:.0f}s) | TabPFN {A.version} on {A.device}", flush=True)

    t1, t2 = pd.Timestamp("2024-01-01"), pd.Timestamp("2024-04-01")           # same split as sla_model.py
    tr, va, te = df[df.SUBMIT_DATE_UT < t1], df[(df.SUBMIT_DATE_UT >= t1) & (df.SUBMIT_DATE_UT < t2)], df[df.SUBMIT_DATE_UT >= t2]
    full = pd.concat([tr, va])
    c = lambda d: d[d.viol.notna()]; e = lambda d: d[d.event]                  # labelled / closed tickets
    if A.smoke: va, te = va.sample(500, random_state=0).sort_index(), te.sample(500, random_state=0).sort_index()
    print(f"train {len(tr)}  val {len(va)}  test {len(te)}", flush=True)

    # 1) decision threshold on validation (context = train only)
    thr = best_thr(c(va).viol.values, predict("clf", c(tr), "viol", c(va), "threshold (val)"))
    print(f"threshold chosen on validation: {thr:.2f}", flush=True)

    # 2) final predictions on the whole test set (context = train + validation)
    p = predict("clf", c(full), "viol", te, "P(violation)")
    r = predict("reg", e(full), "logres", te, "resolution time")
    pd.DataFrame(dict(REQUEST_ID=te.REQUEST_ID.values, p_tabpfn=p, pred_h_tabpfn=np.exp(r), thr_tabpfn=thr)).to_csv(
        os.path.join(HERE, "test_predictions_tabpfn_smoke.csv" if A.smoke else "test_predictions_tabpfn.csv"), index=False)

    rows = []
    report(f"TabPFN {A.version} ({A.n_bags} x {A.n_ctx} tickets, {len(FE)} feat.)", te, p, r, thr, rows)

    # 3) comparison and blends with the models already run (their predictions were saved by sla_model.py / tcn_model.py).
    #    For blends, compare AUC / PR_AUC / F1_max / MAE: the F1 column uses an averaged threshold, not a tuned one.
    def saved(name):
        f = os.path.join(HERE, name)
        return pd.read_csv(f).set_index("REQUEST_ID").reindex(te.REQUEST_ID.values) if os.path.exists(f) else None

    g, n = saved("test_predictions.csv"), saved("test_predictions_tcn.csv")
    if g is not None and g.p_joint.notna().all():
        pj, rj, tj = g.p_joint.values, np.log(g.pred_h_joint.values), g.thr_joint.iloc[0]
        report("LightGBM joint survival", te, pj, rj, tj, rows)
        report("TabPFN + joint blend", te, (p + pj) / 2, (r + rj) / 2, (thr + tj) / 2, rows)
        if n is not None and n.p_tcn.notna().all():
            report("TabPFN + joint + TCN blend", te, (p + pj + n.p_tcn.values) / 3,
                   (r + rj + np.log(n.pred_h_tcn.values)) / 3, (thr + tj) / 2, rows)
    else:
        print("test_predictions.csv not found next to the script: blends skipped")

    pd.set_option("display.width", 250)
    print("\n" + pd.DataFrame(rows).round(4).to_string(index=False))
    print(f"\ntotal {(time.time() - T0) / 60:.1f} min")
