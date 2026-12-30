"""Clinical trial tasks. Fit outcome models in trial space, then transfer
predictions to sites via a competing-trial completion model.
"""

import gc
import sys

import numpy as np
import pandas as pd
from common import SEED, Data, cat, log, tab_context, xgb
from groups import keys
from scipy import sparse
from scipy.special import expit, logit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import normalize
from trial_features import load


def study_frame(X, t, index, dates):
    z = X.reindex(index).copy()
    days = (
        pd.Series(dates, index=index)
        if isinstance(dates, pd.Timestamp)
        else pd.Series(np.array(dates), index=index)
    )
    ages = (days - t.start_date.reindex(index)).dt.days.values.astype("float32")
    z["elapsed"] = ages
    z["log_elapsed"] = np.log1p(np.maximum(0, ages))
    z["age_year"] = np.floor((ages + 180) / 365)
    z["speed"] = z.enrollment / (np.maximum(0, ages) + 182)
    z["speed_site"] = z.per_fac / (np.maximum(0, ages) + 182)
    z["vintage"] = days.dt.year.to_numpy(dtype="float32")
    z["era"] = (days.dt.year >= 2017).to_numpy(dtype="float32")
    return z.astype("float32")


def problem(d, records, task):
    X, _docs, t, _maps, finish, res = records
    # Fixed inference population from the database, independent of which
    # trials (or sites) are queried. fit_transform is restricted to training.
    idx = X.index.difference(finish.index)
    q = study_frame(X, t, idx, d.cut)
    if task == "adverse":
        data = d.train("study-adverse").set_index("nct_id")
        y = data.num_of_adverse_events.values
        x = study_frame(X, t, data.index, data.timestamp)
    else:
        data = d.train("study-outcome").set_index("nct_id").sort_index()
        # Also include short studies for the more general all-endpoints problem.
        tr = res.index
        orig = data.timestamp.reindex(tr).fillna(t.start_date.reindex(tr))
        y = res.loc[tr, ["any", "all"]].to_numpy(dtype="int32")
        x = study_frame(X, t, tr, orig)
    return x, q, y


def study_wts(x):
    return (0.65 + 0.35 * np.exp(np.minimum(0, (x.vintage.values - 2019) * 0.13))).astype("float32")


def adverse_scale(x):
    return x.enrollment.fillna(50).values.clip(1, 1e8)


def large_guard(p, x):
    # Very large, often database-wide, cohorts are qualitatively different
    # from trials monitoring every participant longitudinally.
    a = adverse_scale(x)
    single = x.nfac.fillna(0).values < 8
    p = p.clip(0, 1.9 * a)
    p = np.where((a > 100000) & single, 0, p)
    p = np.where((a > 15000) & single, np.minimum(p, 750.0), p)
    return p


def text_sets(docs):
    core = (
        docs.brief_title
        + " "
        + docs.official_title
        + " "
        + docs.conditions
        + " "
        + docs.interventions
    )
    yield "title", core, 40000, 2
    yield (
        "words",
        docs.brief_title
        + " "
        + docs.brief_summaries
        + " "
        + docs.baseline_population
        + " "
        + docs.source,
        50000,
        2,
    )
    yield (
        "elig",
        docs.criteria.str.slice(0, 3200) + " " + docs.detailed_descriptions.str.slice(0, 2300),
        50000,
        1,
    )


def label_matrix(y, x):
    if np.ndim(y) > 1:
        return np.asarray(y, dtype="float32")
    n = adverse_scale(x)
    return np.stack(
        [
            np.log((y + 1) / (n + 15)).clip(-7, 1),
            np.sqrt(np.clip(y / n, 0, 2)),
            (y > 0).astype(float),
            np.log1p(y).clip(0, 8),
        ],
        axis=1,
    ).astype("float32")


def folds(x, q, n=5):
    k = KFold(n_splits=n, shuffle=True, random_state=SEED)
    for i, j in k.split(x):
        yield i, j
    yield np.arange(len(x)), np.arange(len(q)) + len(x)


def relation_predictions(x, q, y, records):
    # Cross-fitted graph aggregation. Each row's supervised features come
    # exclusively from other trials in the training data.
    X, _docs, t, maps, _finish, _res = records
    vals = label_matrix(y, x)
    n = len(X)
    total = len(x) + len(q)
    ind = np.r_[x.index, q.index]
    allcols = {}
    for key in ["conditions", "interventions", "sponsors", "facilities", "source"]:
        if key == "source":
            v = np.arange(n)
            k = keys(t.source.values)
        else:
            a = maps[key].drop_duplicates()
            v = a.nct_id.to_numpy()
            k = a.iloc[:, 1].to_numpy(dtype="int32")
        nkey = k.max() + 1

        def sum1(j, w=None, nkey=nkey):
            return np.bincount(j, weights=w, minlength=nkey)

        def sum2(j, w=None):
            return np.bincount(j, weights=w, minlength=n)

        cols = {}
        for i, j in folds(x, q):
            # restrict edges to the respective source and target trials
            z = np.full(n, -1, np.int32)
            z[ind[i]] = i
            mask = z[v] >= 0
            vk = z[v[mask]]
            kk = k[mask]
            z.fill(-1)
            z[ind[j]] = j
            mask = z[v] >= 0
            vd = v[mask]
            kd = k[mask]
            nrel = np.maximum(1, sum2(vd))
            ntr = sum1(kk)
            c = ntr[kd]
            D = {"exposure": sum2(vd, c) / nrel, "seen": sum2(vd, c > 0) / nrel}
            for b in range(vals.shape[1]):
                raw = sum1(kk, vals[vk, b])[kd]
                prior = vals[i, b].mean()
                sm = (raw + prior * 4) / (c + 4)
                D[f"mean{b}"] = (sum2(vd, raw) + prior * 2) / (sum2(vd, c) + 2)
                D[f"shrunk{b}"] = sum2(vd, sm) / nrel
                lo = np.full(n, np.inf)
                hi = np.full(n, -np.inf)
                np.minimum.at(lo, vd, sm)
                np.maximum.at(hi, vd, sm)
                D[f"lo{b}"] = np.where(np.isfinite(lo), lo, np.nan)
                D[f"hi{b}"] = np.where(np.isfinite(hi), hi, np.nan)
            for name, val in D.items():
                if name not in cols:
                    cols[name] = np.zeros(total, dtype="float32")
                cols[name][j] = val[ind[j]]
        allcols.update({key + "_" + k: z for k, z in cols.items()})
    log("graph", len(allcols))
    return pd.DataFrame(allcols)


def similarity_features(matrix, values):
    # k-NN smoother with leave-one-out training rows. Rows are compared only
    # to the supervised training set. Matrix products in blocks on the GPU.
    import torch

    torch.set_num_threads(6)
    n = len(values)
    total = matrix.shape[0]
    device = "cuda"

    def as_tensor(a):
        return torch.sparse_csr_tensor(
            torch.tensor(a.indptr, device=device),
            torch.tensor(a.indices, device=device),
            torch.tensor(a.data, device=device),
            size=a.shape,
            device=device,
        )

    ref = matrix[:n]
    # Sparse-dense dot products with training text. Bound peak storage.
    B = as_tensor(ref.T.tocsr()).to_dense()
    v = torch.tensor(values, dtype=torch.float32, device=device)
    features = []
    for lo in range(0, total, 2048):
        hi = min(total, lo + 2048)
        m = as_tensor(matrix[lo:hi])
        sim = torch.sparse.mm(m, B)
        if lo < n:
            j = torch.arange(min(n, hi) - lo, device=device)
            sim[j, j + lo] = -2
        score, ids = sim.topk(80, dim=1)
        row = [score[:, [0, 1, 4, 19, 79]]]
        label = v[ids]
        for a in [1.0, 4.0, 10.0]:
            w = (score + 0.005) ** a
            w = w / w.sum(1, keepdim=True)
            row.append((label * w[:, :, None]).sum(1))
            row.append((w**2).sum(1, keepdim=True))
        row.append(label[:, 0, :])
        row.append(label[:, :5, :].mean(1))
        features.append(torch.cat(row, dim=1).cpu().numpy())
    del B
    torch.cuda.empty_cache()
    return np.concatenate(features)


def text_predictions(x, q, y, records, knn=True):
    docs = records[1]
    values = label_matrix(y, x)
    cols = {}
    for name, doc, maxfeat, ngram in text_sets(docs):
        v = TfidfVectorizer(
            sublinear_tf=True,
            min_df=3,
            max_df=0.45,
            ngram_range=(1, ngram),
            stop_words="english",
            max_features=maxfeat,
            dtype=np.float32,
        )
        train = v.fit_transform(doc.loc[x.index])
        test = v.transform(doc.loc[q.index])
        M = sparse.vstack([train, test], format="csr")
        M.sort_indices()
        log("tfidf", name, M.shape, M.nnz)
        P = np.empty((M.shape[0], values.shape[1]), np.float32)
        for i, j in folds(x, q, 4):
            model = Ridge(alpha=2.8, solver="lsqr", tol=0.005, max_iter=40)
            model.fit(train[i], values[i])
            P[j] = model.predict(M[j])
        for j in range(values.shape[1]):
            cols[name + "ridge" + str(j)] = P[:, j]
        if knn and name != "elig":
            # drop very small weights on common terms
            M.data[M.data < 0.025] = 0
            M.eliminate_zeros()
            M = normalize(M)
            # Quantize just the k-NN copy. With these nonnegative, unit-norm
            # rows, dot products are then integer multiples of 2**-22 whose
            # sums fit exactly in FP32, even with parallel CSR accumulation.
            # Otherwise tiny summation differences can change tree splits.
            M.data = np.rint(M.data * 2048) / 2048
            F = similarity_features(M, values)
            for j in range(F.shape[1]):
                cols[name + "knn" + str(j)] = F[:, j]
        log("text model", name)
    return pd.DataFrame(cols)


def enriched(d, records, task):
    x, q, y = problem(d, records, task)
    f = d.work / (task + "_enc.parquet")
    if f.exists():
        more = pd.read_parquet(f)
    else:
        more = pd.concat(
            [relation_predictions(x, q, y, records), text_predictions(x, q, y, records)], axis=1
        )
        more.to_parquet(f)
    a = more.iloc[: len(x)].set_axis(x.index)
    b = more.iloc[len(x) :].set_axis(q.index)
    x = pd.concat([x, a], axis=1)
    q = pd.concat([q, b], axis=1)
    return x, q, y


def reporting_features(records, tau, train=True):
    X, _docs, t, _maps, finish, res = records
    eligible = (
        (t.start_date <= tau)
        & (finish.reindex(t.index).isna() | (finish.reindex(t.index) > tau))
        & (X.nfac.fillna(0) > 0)
    )
    ind = t.index[eligible]
    yy = None
    if train:
        event = res.end.reindex(ind)
        yy = event.notna() & (event <= tau + pd.Timedelta(days=365))
        keep = yy.values | (np.random.default_rng(SEED + tau.year).random(len(ind)) < 0.125)
        ind = ind[keep]
        yy = yy.values[keep]
    h = study_frame(X, t, ind, tau)

    def history(c, name):
        z = pd.DataFrame(
            {
                "v": c,
                "done": (finish.reindex(t.index) <= tau) * 1.0,
                "test": (res.end.reindex(t.index) <= tau) * 1.0,
                "n": (t.start_date <= tau) * 1.0,
            }
        )
        gr = z.groupby("v").sum()
        ds = gr.done / np.maximum(1, gr.n)
        ps = (gr.test + 1) / (gr.done + 4)
        vi = z.v.loc[ind]
        h[name + "test"] = vi.map(ps)
        h[name + "done"] = vi.map(ds)
        h[name + "n"] = vi.map(gr.n)

    history(t.source, "source")
    history(X.conditions_id, "condition")
    history(X.interventions_id, "intervention")
    return h.astype("float32"), yy


def predict_report(d, records):
    # Poisson-binomial mixing weights: estimate the hazard of a primary
    # statistical readout in the next year for every open study.
    f = d.work / "report.parquet"
    if f.exists():
        return pd.read_parquet(f).p
    years = [d.cut - pd.Timedelta(days=365 * i) for i in range(1, 12)]
    dfs, ys = zip(*(reporting_features(records, t) for t in years))
    tr = pd.concat(dfs)
    y = np.concatenate(ys)
    v, _ = reporting_features(records, d.cut, False)
    log("training hazard", tr.shape, y.mean(), v.shape)
    w = np.exp(0.08 * (tr.vintage.values - d.cut.year))
    a = cat(tr, y, v, it=390, depth=7, lr=0.08, wt=w, params={"rsm": 0.5, "border_count": 96})
    b = xgb(tr, y, v, it=200, depth=6, lr=0.08, wt=w, params={"max_bin": 96})
    p = expit(0.55 * logit(a) + 0.45 * logit(b) + np.log(0.125))
    v = pd.DataFrame({"p": p}, index=v.index)
    v.to_parquet(f)
    return v.p


def project_site(d, records, pr, ps, temperature=1.0, offset=0.0, soft=0.045, return_extra=False):
    _X, _docs, _t, maps, _finish, _res = records
    fs = maps["facilities"].drop_duplicates()
    use = fs[fs.nct_id.isin(pr.index)]
    ids = use.facility_id.to_numpy()
    ix = use.nct_id.to_numpy()
    r = pr.reindex(ix).values.clip(1e-7, 0.96).astype("float64")
    s = ps.reindex(ix).fillna(0.408).values.astype("float64")
    s = expit(logit(s.clip(1e-5, 1 - 1e-5)) * temperature + offset)
    n = int(fs.facility_id.max()) + 1

    def agg(y):
        return np.bincount(ids, weights=y, minlength=n)

    def none(y):
        return np.exp(agg(np.log1p(-y)))

    empty = none(r)
    valid = 1 - empty
    p0 = (none(r * s) - empty) / np.maximum(1e-8, valid)
    p1 = (none(r * (1 - s)) - empty) / np.maximum(1e-8, valid)
    mean = agg(r * s) / np.maximum(1e-8, agg(r))
    # Below and above are posterior masses at the edges of [0,1].
    # For L1 use the median, smoothed close to the borderline. Work over
    # all sites, not just ones in the inference batch.
    mid = 0.65 * 0.5 + 0.35 * mean
    a = expit((p0 - 0.5) / soft)
    b = expit((p1 - 0.5) / soft)
    pred = (1 - a - b) * mid + b
    pred = np.where(valid > 1e-7, pred, 0.34)
    if return_extra:
        return pd.DataFrame(dict(mu=mean, p0=p0, p1=p1, valid=valid, n=agg(r), score=pred))
    return pd.Series(pred).reindex(d.query("site-success").facility_id).fillna(0.34).to_numpy()


def outcome_site(d, records):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer

    x, q, y = enriched(d, records, "out")
    log("outcomes", x.shape, q.shape)
    results = []
    for j in [0, 1]:
        cats = []
        for i in [0, 1, 2]:
            p = cat(
                x,
                y[:, j],
                q,
                it=[152, 190, 115][i],
                depth=[5, 6, 4][i],
                lr=0.07,
                wt=study_wts(x),
                params=dict(rsm=0.55, border_count=64, l2_leaf_reg=4.5),
                seed=i + 1,
            )
            cats.append(p)
        tree = np.mean(cats, axis=0)
        et = (
            ExtraTreesClassifier(
                n_estimators=260, max_features=0.18, min_samples_leaf=6, n_jobs=9, random_state=SEED
            )
            .fit(x.fillna(-1), y[:, j])
            .predict_proba(q.fillna(-1))[:, 1]
        )
        boost = xgb(
            x,
            y[:, j],
            q,
            it=115,
            depth=4,
            lr=0.08,
            wt=study_wts(x),
            params={"max_bin": 48, "min_child_weight": 8},
        )
        if j == 0:
            linear = make_pipeline(
                QuantileTransformer(
                    n_quantiles=250, output_distribution="normal", random_state=SEED
                ),
                SimpleImputer(strategy="median"),
                LogisticRegression(C=0.0009, max_iter=500),
            ).fit(x, y[:, j])
            lr = linear.predict_proba(q)[:, 1]
            log("training in-context classifiers")
            cols = list(records[0].columns) + ["elapsed", "speed", "speed_site", "vintage"]
            tab = tab_context(x[cols], y[:, j], q[cols])
            tab2 = tab_context(x, y[:, j], q)
            final = 0.20 * tree + 0.14 * et + 0.11 * boost + 0.13 * lr + 0.27 * tab + 0.15 * tab2
        else:
            final = 0.52 * tree + 0.22 * et + 0.26 * boost
        results.append(pd.Series(final, index=q.index))
    pr = predict_report(d, records)
    sites = project_site(d, records, pr, results[1], offset=0.015, soft=0.015)
    d.output("site-success", sites)
    d.output(
        "study-outcome", results[0].reindex(d.query("study-outcome").nct_id).fillna(0.58), True
    )


def adverse(d, records):
    x, q, _y = enriched(d, records, "adverse")
    # Mortality reporting became much more complete late in the series.
    # Use two components so an unreported death count isn't treated as zero.
    r = d.db(
        "reported_event_totals", "date", ["nct_id", "event_type", "subjects_affected"]
    ).to_pandas()
    r = (
        r.groupby(["nct_id", "event_type"])
        .agg(n=("subjects_affected", "sum"), reported=("subjects_affected", "count"))
        .unstack()
        .reindex(x.index)
    )
    ys = r.n.serious.fillna(0).values
    yd = r.n.deaths.fillna(0).values
    death = (r.reported.deaths > 0).values
    n = adverse_scale(x)
    b = adverse_scale(q)
    wt = study_wts(x) * (n.clip(15, 4000) / 100) ** 0.27
    log("training adverse event rates", x.shape)
    pred = []
    for i in [0, 1, 2, 3]:
        parts = []
        for y0, s in [(yd, death), (ys, n > 0)]:
            yy = (y0 / n).clip(0, 2)
            if i == 0:
                target = np.sqrt(yy)
                obj = "RMSE"
            if i == 1:
                target = np.log((y0 + 1) / (n + 15))
                obj = "MAE"
            if i == 2:
                target = yy**0.6
                obj = "MAE"
            if i == 3:
                target = np.arcsinh(yy * 10)
                obj = "RMSE"
            pv = cat(
                x[s],
                target[s],
                q,
                False,
                depth=7,
                it=480,
                lr=0.077,
                seed=i,
                wt=wt[s],
                params={"rsm": 0.55, "border_count": 96},
                loss=obj,
            )
            if i == 0:
                p = pv.clip(0) ** 2 * b
            if i == 1:
                p = (np.exp(pv) * (b + 15) - 1).clip(0)
            if i == 2:
                p = pv.clip(0) ** (1 / 0.6) * b
            if i == 3:
                p = np.sinh(pv.clip(0)) * b / 10
            parts.append(p)
        pred.append(large_guard(parts[0] + parts[1], q))
    a = np.average(pred, axis=0, weights=[0.50, 0.12, 0.26, 0.12])
    # Scale adjustments for secular changes in reporting and case mix.
    mult = np.where(
        q.observational == 1,
        0.86,
        np.where((q.maincancer + q.mainsevere) > 0, 1.15, np.where(q.docinfect == 1, 1, 1.08)),
    )
    pred = pd.Series(np.rint(a * mult), index=q.index)
    d.output("study-adverse", pred.reindex(d.query("study-adverse").nct_id).fillna(0))


if __name__ == "__main__":
    d = Data("trial", "--val" in sys.argv)
    records = load(d)
    outcome_site(d, records)
    gc.collect()
    adverse(d, records)
