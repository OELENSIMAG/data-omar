"""
EasyVista data challenge - SLA violation + resolution time, predicted jointly.

Model: discrete-time survival model fitted with LightGBM ("survival stacking").
One model outputs the full distribution of the resolution time T of a ticket:
    resolution_time = median of T
    P(sla_violated) = P(T > deadline) = S(deadline)
It also uses the still-open tickets (right-censored) instead of dropping them.

Only information available when the ticket is created is used as input
(nb_actions, LAST_DONE_BY_ID and STATUS_EN are post-creation => leakage).

Run:  python3 sla_model.py
"""
import numpy as np, pandas as pd, lightgbm as lgb, warnings
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (precision_score, recall_score, roc_auc_score, average_precision_score, f1_score,
                             brier_score_loss, mean_absolute_error, r2_score)
warnings.filterwarnings("ignore")
SEED, K = 0, 48
H = lambda td: td.dt.total_seconds() / 3600


# ----------------------------------------------------------------- data ---
def load(path="raw_EV_data_challenge.csv"):
    df = pd.read_csv(path, sep=";")
    for c in ["SUBMIT_DATE_UT", "MAX_RESOLUTION_DATE_UT", "END_DATE_UT"]:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df.loc[df.END_DATE_UT < df.SUBMIT_DATE_UT, "END_DATE_UT"] = pd.NaT  # 1900-01-01 sentinel
    df = df.sort_values("SUBMIT_DATE_UT").reset_index(drop=True)
    snap = max(df.SUBMIT_DATE_UT.max(), df.END_DATE_UT.max())           # extraction date
    df["event"] = df.END_DATE_UT.notna()
    df["res_h"] = H(df.END_DATE_UT.fillna(snap) - df.SUBMIT_DATE_UT).clip(lower=1 / 60)
    df["dl_h"] = H(df.MAX_RESOLUTION_DATE_UT - df.SUBMIT_DATE_UT)
    # label: closed tickets -> END > MAX ; open tickets already past deadline -> violated
    v = np.where(df.event, df.END_DATE_UT > df.MAX_RESOLUTION_DATE_UT, True).astype(float)
    v[df.MAX_RESOLUTION_DATE_UT.isna() | (~df.event & (snap <= df.MAX_RESOLUTION_DATE_UT))] = np.nan
    df["viol"] = v
    return df, snap


def causal_mean(df, key, val, name, prior=20):
    """Mean of `val` over tickets of the same `key` that were CLOSED before this one was submitted."""
    out_m, out_n = np.full(len(df), np.nan), np.zeros(len(df))
    ok = df.event & df[val].notna()
    gmean = df.loc[ok, val].mean()
    sub = df.SUBMIT_DATE_UT.values.astype("int64"); end = df.END_DATE_UT.values.astype("int64")
    y = df[val].values
    for _, idx in df.groupby(key, dropna=False).indices.items():
        c = idx[ok.values[idx]]
        if len(c) == 0: continue
        o = np.argsort(end[c]); cs = np.cumsum(y[c][o])
        n = np.searchsorted(end[c][o], sub[idx], "left")
        s = np.where(n > 0, cs[np.maximum(n - 1, 0)], 0.0)
        out_m[idx] = (s + prior * gmean) / (n + prior); out_n[idx] = n
    df[name] = out_m; df[name + "_n"] = out_n


def causal_recent(df, key, val, name, w=200):
    """Mean of `val` over the last `w` tickets of the same `key` closed before submission (captures drift)."""
    out = np.full(len(df), np.nan); ok = (df.event & df[val].notna()).values
    sub = df.SUBMIT_DATE_UT.values.astype("int64"); end = df.END_DATE_UT.values.astype("int64"); y = df[val].values
    for _, idx in df.groupby(key, dropna=False).indices.items():
        c = idx[ok[idx]]
        if len(c) == 0: continue
        o = np.argsort(end[c]); cs = np.concatenate([[0], np.cumsum(y[c][o])])
        n = np.searchsorted(end[c][o], sub[idx], "left"); lo = np.maximum(n - w, 0)
        out[idx] = np.where(n > 0, (cs[n] - cs[lo]) / np.maximum(n - lo, 1), np.nan)
    df[name] = out


def agent_activity(df):
    """How many tickets the submitter has himself closed (as LAST_DONE_BY) before submitting: is he a support agent?"""
    out = np.zeros(len(df)); ev = df[df.event & df.LAST_DONE_BY_ID.notna()]
    ends = {k: np.sort(g.values.astype("int64")) for k, g in ev.groupby("LAST_DONE_BY_ID").END_DATE_UT}
    sub = df.SUBMIT_DATE_UT.values.astype("int64")
    for k, idx in df.groupby("SUBMITTED_BY_ID").indices.items():
        if k in ends: out[idx] = np.searchsorted(ends[k], sub[idx], "left")
    df["sub_agent_n"] = out


def load_state(df):
    """Inter-case 'load state' of the service desk when the ticket is created (Gunnarsson et al. 2022,
    Senderovich et al. 2017): what is in the queue, how much of it is due before this ticket, current capacity."""
    n = len(df); sub = df.SUBMIT_DATE_UT.values.astype("int64") / 3.6e12
    end = np.where(df.event, df.END_DATE_UT.values.astype("int64") / 3.6e12, np.inf)
    dl = np.where(df.MAX_RESOLUTION_DATE_UT.notna(), df.MAX_RESOLUTION_DATE_UT.values.astype("int64") / 3.6e12, np.nan)
    urg = df.URGENCY_VALUE.values; kc = pd.factorize(df.k_cat)[0]
    names = ["open_24h", "open_7d", "open_overdue", "open_due_before", "open_due_between", "open_same_urg",
             "open_same_kcat", "open_age_7d", "agents_24h", "agents_7d", "closed_1h", "closed_7d"]
    out = np.full((n, len(names)), np.nan); live = np.empty(0, int)
    ev = np.flatnonzero(df.event.values); o = ev[np.argsort(end[ev])]; es = end[o]
    ag = df.LAST_DONE_BY_ID.fillna(-1).values[o]
    for i in range(n):
        t = sub[i]
        if i % 256 == 0: live = live[end[live] > t]
        c = live[end[live] > t]; rec = sub[c] > t - 168
        with np.errstate(invalid="ignore"):
            due_b = (dl[c] < dl[i]).sum() if dl[i] == dl[i] else np.nan
            due_w = ((dl[c] >= t) & (dl[c] < dl[i])).sum() if dl[i] == dl[i] else np.nan
            a, b7, b1, b0 = np.searchsorted(es, [t - 24, t - 168, t - 1, t])
            out[i] = ((sub[c] > t - 24).sum(), rec.sum(), (dl[c] < t).sum(), due_b, due_w, (urg[c] == urg[i]).sum(),
                      (kc[c] == kc[i]).sum(), (t - sub[c][rec]).mean() if rec.any() else np.nan,
                      len(np.unique(ag[a:b0])), len(np.unique(ag[b7:b0])), b0 - b1, b0 - b7)
        live = np.append(live, i)
    for j, nm in enumerate(names): df[nm] = out[:, j]
    df["load_per_agent"] = df.open_7d / df.agents_24h.clip(lower=1)        # queue length per active agent
    df["flow_ratio_24h"] = df.arr_24h / df.closed_24h.clip(lower=1)        # arrivals vs closures: is the queue growing?
    df["flow_ratio_7d"] = df.arr_168h / df.closed_7d.clip(lower=1)
    return names + ["load_per_agent", "flow_ratio_24h", "flow_ratio_7d"]


def features(df):
    t = df.SUBMIT_DATE_UT; ts = t.values.astype("int64") / 3.6e12  # hours
    df["hour"] = t.dt.hour + t.dt.minute / 60; df["dow"] = t.dt.dayofweek
    df["month"] = t.dt.month; df["dom"] = t.dt.day
    df["off_hours"] = ((df.hour < 7) | (df.hour > 18) | (df.dow >= 5)).astype(int)
    df["log_dl"] = np.log(df.dl_h); df["dl_ratio"] = df.dl_h / df.SLA_DELAY
    m = df.MAX_RESOLUTION_DATE_UT
    df["dl_hour"] = m.dt.hour + m.dt.minute / 60; df["dl_dow"] = m.dt.dayofweek
    df["prio"] = df.URGENCY_VALUE * df.IMPACT_VALUE
    df["sub_missing"] = df.SUBMITTED_BY_ID.isna().astype(int)
    # --- creation quirks: all known when the ticket is created ---
    df["ms_zero"] = (t.dt.microsecond == 0).astype(int)                 # typed-in vs system timestamp
    df["dl_snapped"] = ((m.dt.minute == 0) & (m.dt.second == 0)).astype(int)
    df["dl_wkend_days"] = [np.busday_count(a, b, weekmask="0000011") if pd.notna(b) else np.nan
                           for a, b in zip(t.values.astype("datetime64[D]"), m.values.astype("datetime64[D]"))]
    df["h_to_18"] = 18 - df.hour
    # REQUEST_ID is assigned at creation: an id far ahead of its submit date = ticket logged after the fact
    o = np.argsort(df.REQUEST_ID.values, kind="stable")
    d = np.empty(len(df)); d[o] = np.maximum.accumulate(ts[o]) - ts[o]; df["backdated_h"] = d
    g_ = np.empty(len(df)); g_[o] = np.diff(df.REQUEST_ID.values[o], prepend=np.nan); df["id_gap"] = g_
    df["id_ahead"] = df.REQUEST_ID - df.REQUEST_ID.cummax().shift()
    df["self"] = np.where(df.LAST_DONE_BY_ID.notna(), (df.LAST_DONE_BY_ID == df.SUBMITTED_BY_ID).astype(float), np.nan)
    df["nact"] = np.log1p(df.nb_actions)
    df["logres"] = np.log(df.res_h)
    # workload at submission time (all causal)
    for h in (1, 24, 168):
        df[f"arr_{h}h"] = np.arange(len(df)) - np.searchsorted(ts, ts - h, "left")
    ends = np.sort(df.END_DATE_UT.dropna().values.astype("int64") / 3.6e12)
    df["backlog"] = np.arange(len(df)) - np.searchsorted(ends, ts, "left")
    df["closed_24h"] = np.searchsorted(ends, ts) - np.searchsorted(ends, ts - 24)
    g = df.groupby("SUBMITTED_BY_ID")
    df["sub_cnt"] = g.cumcount()
    df["sub_gap_h"] = H(t - g.SUBMIT_DATE_UT.shift())
    df["burst"] = df.groupby(["SUBMITTED_BY_ID", t.dt.floor("10min")]).cumcount()
    # causal target encodings
    df["k_cat"] = (df.SD_CATALOG_PATH_EN.astype(str) + "|" + df.REQUEST_ORIGIN.astype(str) + "|"
                   + df.SLA_DELAY.astype(str) + "|" + df.URGENCY_VALUE.astype(str))
    df["k_sub"] = df.SUBMITTED_BY_ID.fillna(-1)
    df["k_all"] = 0
    df["k_subcat"] = df.k_sub.astype(str) + "|" + df.SD_CATALOG_PATH_EN.astype(str)
    df["k_c0"] = df.SD_CATALOG_PATH_EN.astype(str)
    df["k_time"] = df.k_c0 + "|" + t.dt.hour.astype(str) + "|" + (df.dow >= 5).astype(str)
    df["k_org"] = df.REQUEST_ORIGIN.astype(str) + "|" + df.k_c0
    for key in ("k_sub", "k_cat", "k_subcat", "k_time", "k_org"):
        causal_mean(df, key, "logres", f"te_res_{key}"); causal_mean(df, key, "viol", f"te_viol_{key}")
    # past behaviour of the submitter / category on closed tickets (history only, never the ticket itself)
    for key in ("k_sub", "k_cat"):
        causal_mean(df, key, "self", f"te_self_{key}"); causal_mean(df, key, "nact", f"te_nact_{key}")
        causal_recent(df, key, "logres", f"rc_res_{key}", 20 if key == "k_sub" else 200)
        causal_recent(df, key, "viol", f"rc_viol_{key}", 20 if key == "k_sub" else 200)
    for key in ("k_all", "k_c0"):
        causal_recent(df, key, "viol", f"rc_viol_{key}", 500)
    causal_recent(df, "k_c0", "logres", "rc_res_k_c0", 500)
    agent_activity(df)
    df["sub_open"] = df.sub_cnt - df.te_res_k_sub_n                     # submitter's tickets still open
    df["cat_gap_h"] = H(t - df.groupby("k_c0").SUBMIT_DATE_UT.shift())
    df["cat_open"] = 0.0; df["cat_arr_24h"] = 0.0                       # per-catalog backlog and arrivals
    for _, idx in df.groupby("k_c0").indices.items():
        e_ = np.sort(df.END_DATE_UT.values[idx][df.event.values[idx]].astype("int64") / 3.6e12)
        df.loc[df.index[idx], "cat_open"] = np.arange(len(idx)) - np.searchsorted(e_, ts[idx], "left")
        df.loc[df.index[idx], "cat_arr_24h"] = np.arange(len(idx)) - np.searchsorted(ts[idx], ts[idx] - 24, "left")
    # recent global level (drift): last 500 tickets closed before submission
    o = np.argsort(df.END_DATE_UT.values.astype("int64")[df.event.values])
    e = df.END_DATE_UT.values.astype("int64")[df.event.values][o] / 3.6e12
    cs = np.concatenate([[0], np.cumsum(df.logres.values[df.event.values][o])])
    n = np.searchsorted(e, ts, "left"); lo = np.maximum(n - 500, 0)
    df["recent_res"] = (cs[n] - cs[lo]) / np.maximum(n - lo, 1)
    load_state(df)
    for c in CAT: df[c] = df[c].astype("category")
    return df


CAT = ["SD_CATALOG_PATH_EN", "REQUEST_ORIGIN"]
RAW = CAT + ["URGENCY_VALUE", "IMPACT_VALUE", "SLA_DELAY", "hour", "dow"]
FE = RAW + ["month", "dom", "off_hours", "log_dl", "dl_ratio", "dl_hour", "dl_dow", "prio", "sub_missing",
            "arr_1h", "arr_24h", "arr_168h", "backlog", "closed_24h", "sub_cnt", "sub_gap_h", "burst",
            "te_res_k_sub", "te_res_k_sub_n", "te_viol_k_sub", "te_res_k_cat", "te_res_k_cat_n",
            "te_viol_k_cat", "recent_res",
            "ms_zero", "dl_snapped", "dl_wkend_days", "h_to_18", "backdated_h", "id_gap", "id_ahead",
            "te_res_k_subcat", "te_res_k_subcat_n", "te_viol_k_subcat", "te_res_k_time", "te_viol_k_time",
            "te_res_k_org", "te_viol_k_org", "te_self_k_sub", "te_nact_k_sub", "te_self_k_cat", "te_nact_k_cat",
            "rc_res_k_sub", "rc_viol_k_sub", "rc_res_k_cat", "rc_viol_k_cat", "rc_viol_k_all", "rc_viol_k_c0",
            "rc_res_k_c0", "sub_agent_n", "sub_open", "cat_open", "cat_arr_24h", "cat_gap_h"]
FE1 = FE[:FE.index("ms_zero")]   # first version of the engineered features
FE2 = list(FE)
FE = FE2 + ["open_24h", "open_7d", "open_overdue", "open_due_before", "open_due_between", "open_same_urg",
            "open_same_kcat", "open_age_7d", "agents_24h", "agents_7d", "closed_1h", "closed_7d",
            "load_per_agent", "flow_ratio_24h", "flow_ratio_7d"]   # v3: + inter-case load state
P = dict(learning_rate=0.03, num_leaves=63, min_child_samples=40, subsample=0.8, subsample_freq=1,
         colsample_bytree=0.7, reg_lambda=5, cat_smooth=10, verbose=-1, seed=SEED, n_jobs=8)


def fit_lgb(Xtr, ytr, Xva, yva, objective, **kw):
    m = lgb.LGBMRegressor if objective != "binary" else lgb.LGBMClassifier
    m = m(objective=objective, n_estimators=3000, **{**P, **kw})
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


# ------------------------------------------------- joint survival model ---
def stack(df, cols, edges, train=True):
    """Person-period expansion: one row per (ticket, time bin) while the ticket is still open."""
    n = len(df); b = np.minimum(np.searchsorted(edges, df.res_h.values, "left"), K - 1)
    last = np.where(df.event.values, b, b - 1) if train else np.full(n, K - 1)   # censored: fully survived bins only
    cnt = last + 1
    i = np.repeat(np.arange(n), cnt); k = np.concatenate([np.arange(c) for c in cnt])
    X = df[cols].iloc[i].reset_index(drop=True)
    X["bin"] = k; X["log_t"] = np.log(edges[k]); X["t_vs_dl"] = X.log_t.values - np.log(df.dl_h.values[i])
    y = ((k == b[i]) & df.event.values[i]).astype(int)
    return X, y, i, k


def predict_joint(model, df, cols, edges):
    X, _, i, k = stack(df, cols, edges, train=False)
    h = model.predict_proba(X)[:, 1].reshape(len(df), K); h[:, -1] = 1.0
    S = np.concatenate([np.ones((len(df), 1)), np.cumprod(1 - h, 1)], 1)       # S at grid points
    lg = np.concatenate([[np.log(1 / 120)], np.log(edges)])                    # log-time grid
    r = np.arange(len(df))
    # P(T > deadline): interpolate S in log-time
    x = np.log(df.dl_h.fillna(1).values); j = np.clip(np.searchsorted(lg, x, "right") - 1, 0, K - 1)
    w = np.clip((x - lg[j]) / (lg[j + 1] - lg[j]), 0, 1)
    p_viol = S[r, j] * (1 - w) + S[r, j + 1] * w
    # median resolution time: where S crosses 0.5
    j = np.clip((S > 0.5).sum(1) - 1, 0, K - 1)
    w = (S[r, j] - 0.5) / np.maximum(S[r, j] - S[r, j + 1], 1e-9)
    med = lg[j] + np.clip(w, 0, 1) * (lg[j + 1] - lg[j])
    return p_viol, med


# ------------------------------------------------------------- metrics ---
def report(name, te, p=None, r=None, thr=None, rows=[]):
    d = dict(model=name)
    if p is not None:
        m = te.viol.notna().values; y = te.viol.values[m]; q = p[m]
        d.update(AUC=roc_auc_score(y, q), PR_AUC=average_precision_score(y, q),
                 F1=f1_score(y, q > thr), Prec=precision_score(y, q > thr), Rec=recall_score(y, q > thr),
                 F1_max=max(f1_score(y, q > t) for t in np.linspace(0.05, 0.95, 91)), Brier=brier_score_loss(y, q))
    if r is not None:
        m = te.event.values; y = te.logres.values[m]
        d.update(MAE_log=mean_absolute_error(y, r[m]), R2_log=r2_score(y, r[m]),
                 MedAE_h=np.median(np.abs(np.exp(y) - np.exp(r[m]))))
    rows.append(d); return rows


def best_thr(y, p):
    g = np.linspace(0.05, 0.95, 91); return g[np.argmax([f1_score(y, p > t) for t in g])]


if __name__ == "__main__":
    df, snap = load(); df = features(df)
    c = lambda d: d[d.viol.notna()]; e = lambda d: d[d.event]
    # two-stage idea of Haw et al. 2022 (predicted "extremity" fed to the final model), done without leakage:
    # each quarter is scored by first-stage models trained only on tickets submitted before that quarter
    df["s_p"] = np.nan; df["s_r"] = np.nan
    for a in pd.date_range("2023-04-01", "2024-07-01", freq="QS"):
        past, cur = df[df.SUBMIT_DATE_UT < a], df[(df.SUBMIT_DATE_UT >= a) & (df.SUBMIT_DATE_UT < a + pd.DateOffset(months=3))]
        if a >= pd.Timestamp("2024-04-01"): past = df[df.SUBMIT_DATE_UT < "2024-04-01"]   # test: one model, as in deployment
        mc = lgb.LGBMClassifier(objective="binary", n_estimators=400, **P).fit(c(past)[FE], c(past).viol)
        mr = lgb.LGBMRegressor(objective="l1", n_estimators=600, **P).fit(e(past)[FE], e(past).logres)
        df.loc[cur.index, "s_p"] = mc.predict_proba(cur[FE])[:, 1]; df.loc[cur.index, "s_r"] = mr.predict(cur[FE])
    df["s_margin"] = df.s_r - df.log_dl
    FE4 = FE + ["s_p", "s_r", "s_margin"]
    t1, t2 = pd.Timestamp("2024-01-01"), pd.Timestamp("2024-04-01")   # time-based split
    tr, va, te = df[df.SUBMIT_DATE_UT < t1], df[(df.SUBMIT_DATE_UT >= t1) & (df.SUBMIT_DATE_UT < t2)], df[df.SUBMIT_DATE_UT >= t2]
    print(f"train {len(tr)}  val {len(va)}  test {len(te)}  | test violation rate {te.viol.mean():.3f}")
    vy = c(va).viol.values

    full = pd.concat([tr, va])          # final models are refitted on train+val (most recent data matters: drift)

    def refit(m, X, y):
        cls = lgb.LGBMClassifier if isinstance(m, lgb.LGBMClassifier) else lgb.LGBMRegressor
        return cls(**{**m.get_params(), "n_estimators": int(m.best_iteration_ * 1.15)}).fit(X, y)

    def separate(cols):
        """two independent LightGBM models -> (test proba, test log-time, val proba)"""
        clf = fit_lgb(c(tr)[cols], c(tr).viol, c(va)[cols], vy, "binary")
        reg = fit_lgb(e(tr)[cols], e(tr).logres, e(va)[cols], e(va).logres, "l1")
        pv = clf.predict_proba(c(va)[cols])[:, 1]
        clf, reg = refit(clf, c(full)[cols], c(full).viol), refit(reg, e(full)[cols], e(full).logres)
        return clf.predict_proba(te[cols])[:, 1], reg.predict(te[cols]), pv

    def joint_model(cols):
        """one survival model -> both targets"""
        Xs, ys, _, _ = stack(tr, cols, edges); Xv, yv, _, _ = stack(va, cols, edges)
        m = fit_lgb(Xs, ys, Xv, yv, "binary", num_leaves=127, min_child_samples=100)
        pv, _ = predict_joint(m, c(va), cols, edges)
        Xf, yf, _, _ = stack(full, cols, edges); m = refit(m, Xf, yf)
        return (*predict_joint(m, te, cols, edges), pv, m, Xf.columns)

    # 1) linear baselines on raw features
    pre = lambda: make_column_transformer((OneHotEncoder(handle_unknown="ignore"), CAT),
                                          (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), RAW[2:]))
    lr = make_pipeline(pre(), LogisticRegression(max_iter=2000)).fit(c(tr)[RAW], c(tr).viol)
    rd = make_pipeline(pre(), Ridge()).fit(e(full)[RAW], e(full).logres)
    thr = best_thr(vy, lr.predict_proba(c(va)[RAW])[:, 1]); lr.fit(c(full)[RAW], c(full).viol)
    rows = report("B1 logistic + ridge (raw)", te, lr.predict_proba(te[RAW])[:, 1], rd.predict(te[RAW]), thr)

    # 2) two separate LightGBM models: raw / first feature set / full feature set
    for name, cols in (("B2 2x LightGBM (raw)", RAW), ("B3 2x LightGBM (features v1)", FE1),
                       ("B4 2x LightGBM (features v2)", FE2), ("B5 2x LightGBM (v3: + load state)", FE),
                       ("B6 2x LightGBM (v3 + two-stage)", FE4)):
        p_sep, r_sep, pv_sep = separate(cols)
        report(name, te, p_sep, r_sep, best_thr(vy, pv_sep))

    # 3) joint survival model
    edges = np.unique(np.quantile(e(tr).res_h, np.linspace(0, 1, K + 1)[1:])); K = len(edges)
    p_j, r_j, pv_j, joint, names = joint_model(FE4)
    report("J  joint survival (v3 + two-stage)", te, p_j, r_j, best_thr(vy, pv_j))

    # 4) blend joint + separate
    report("J+B6 blend", te, (p_j + p_sep) / 2, (r_j + r_sep) / 2, best_thr(vy, (pv_j + pv_sep) / 2))

    # leakage check: what nb_actions (known only after the ticket is worked on) would add
    clf = fit_lgb(c(tr)[FE + ["nb_actions"]], c(tr).viol, c(va)[FE + ["nb_actions"]], vy, "binary")
    report("(leaky) B5 + nb_actions", te, clf.predict_proba(te[FE + ["nb_actions"]])[:, 1], None, 0.5)

    # per-class view of the final model + predictions saved for later analysis
    from sklearn.metrics import classification_report, confusion_matrix
    m = te.viol.notna().values; thr_j = best_thr(vy, pv_j); yhat = (p_j[m] > thr_j).astype(int)
    print(f"\nJoint model, threshold {thr_j:.2f} (chosen on validation), {m.sum()} labelled test tickets")
    print(classification_report(te.viol.values[m], yhat, target_names=["respected", "violated"], digits=3))
    print("confusion matrix [rows = true respected/violated, cols = predicted]:\n", confusion_matrix(te.viol.values[m], yhat))
    pd.DataFrame(dict(REQUEST_ID=te.REQUEST_ID, viol=te.viol, p_joint=p_j, p_sep=p_sep, res_h=te.res_h, event=te.event,
                      pred_h_joint=np.exp(r_j), pred_h_sep=np.exp(r_sep), thr_joint=thr_j)).to_csv("test_predictions.csv", index=False)

    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    imp = pd.Series(joint.booster_.feature_importance("gain"), index=names).sort_values(ascending=False)
    print("\nTop features (joint model, gain %):\n", (100 * imp / imp.sum()).round(1).head(25).to_string())
