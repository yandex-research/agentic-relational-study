"""Clinical trial end point prediction from the registry.
All predictions are first computed for the whole *database*. Labels for sites
use a different significance criterion from StudyOutcome; address this at the
study level, then propagate via the facility-study incidence graph.
"""

import numpy as np
import polars as pl
import scipy.sparse as sp
from core import cat, log, mat
from sklearn.preprocessing import normalize

c = pl.col
N = "nct_id"


def prepare(d):
    s = d.db("studies").sort(N)
    n = len(s)
    assert np.array_equal(s[N].to_numpy(), np.arange(n))
    for key in ["designs", "eligibilities"]:
        s = s.join(d.db(key).drop("id", "date"), on=N, how="left", maintain_order="left")
    fs = d.db("facilities_studies").select(N, "facility_id")
    f = fs.join(d.db("facilities"), on="facility_id")
    f = f.with_columns(pl.len().over("facility_id").alias("trials"))
    sf = f.group_by(N).agg(
        pl.len().alias("sites"),
        c("country").n_unique().alias("countries"),
        c("city").n_unique().alias("cities"),
        c("state").n_unique().alias("states"),
        c("name").n_unique().alias("names"),
        c("name").count().alias("named"),
        (c("country") == "United States").mean().alias("us"),
        (c("country") == "China").mean().alias("cn"),
        (c("country") == "Japan").mean().alias("jp"),
        c("country")
        .is_in(["France", "Italy", "Spain", "Germany", "United Kingdom", "Belgium", "Netherlands"])
        .mean()
        .alias("eu"),
        c("name").str.contains("(?i)univer|college|institut").mean().alias("academic"),
        c("name").str.contains("(?i)cancer|oncol").mean().alias("onc_site"),
        c("name").str.contains("(?i)site|investigat").mean().alias("anon_site"),
        c("trials").mean().alias("experienced"),
        c("trials").max().alias("biggest"),
        (c("trials") == 1).mean().alias("single_use"),
    )
    s = s.join(sf, on=N, how="left", maintain_order="left")
    sponsor = d.db("sponsors_studies").join(d.db("sponsors"), on="sponsor_id")
    s = s.join(
        sponsor.group_by(N).agg(
            pl.len().alias("sponsors"),
            (c("agency_class") == "INDUSTRY").sum().alias("corp"),
            (c("agency_class") == "NIH").sum().alias("nih"),
        ),
        on=N,
        how="left",
        maintain_order="left",
    )
    connections = {"spon": sponsor.select(N, "sponsor_id"), "fac": fs}
    for k in ["condition", "intervention"]:
        key = k + "_id"
        e = (
            d.db(k + "s_studies")
            .join(d.db(k + "s"), on=key)
            .sort([N, key])
            .with_columns(pl.len().over(key).alias("freq"))
        )
        connections[k] = e.select(N, key)
        s = s.join(
            e.group_by(N).agg(
                c("mesh_term").str.join(" ; ").alias(k),
                pl.len().alias(k + "_n"),
                c("freq").min().alias(k + "_min"),
                c("freq").max().alias(k + "_max"),
                c("freq").mean().alias(k + "_avg"),
            ),
            on=N,
            how="left",
            maintain_order="left",
        )
    # Compact text fields for lexical models, and semantic description for BERT.
    sem = s.select(
        pl.concat_str(
            [pl.coalesce("official_title", "brief_title"), pl.lit(". "), "brief_summaries"],
            ignore_nulls=True,
        )
    )[:, 0].to_list()
    brief = pl.concat_str(
        ["condition", "intervention", "source", "brief_title", "official_title"],
        separator=" ",
        ignore_nulls=True,
    )
    bow = s.select(
        pl.concat_str(
            [
                brief,
                brief,
                c("brief_summaries").str.slice(0, 800),
                c("criteria").str.slice(0, 600),
                c("baseline_population").str.slice(0, 320),
            ],
            separator=" ",
            ignore_nulls=True,
        )
    )[:, 0].to_list()
    graph = {}
    for k, r in connections.items():
        a, b = [r[j].to_numpy() for j in r.columns]
        graph[k] = sp.csr_matrix((np.ones(len(r), np.float32), (a, b)), shape=(n, int(b.max() + 1)))
    # numerical and categorical covariates
    feats = []
    for k in [
        "study_type",
        "phase",
        "enrollment_type",
        "source_class",
        "gender",
        "healthy_volunteers",
        "allocation",
        "intervention_model",
        "primary_purpose",
        "masking",
        "plan_to_share_ipd",
    ]:
        for j, key in enumerate(sorted(set(s[k].drop_nulls().unique()))):
            feats.append((c(k) == key).fill_null(False).alias(k + str(j)))
    for k in [
        "child",
        "adult",
        "older_adult",
        "has_dmc",
        "is_fda_regulated_drug",
        "is_fda_regulated_device",
        "is_unapproved_device",
        "is_us_export",
        "subject_masked",
        "caregiver_masked",
        "investigator_masked",
        "outcomes_assessor_masked",
    ]:
        feats.append((c(k) == "t").alias(k))
    for k in [
        "target_duration",
        "acronym",
        "source",
        "brief_title",
        "official_title",
        "criteria",
        "masking_description",
        "intervention_model_description",
        "baseline_population",
        "brief_summaries",
        "detailed_descriptions",
        "biospec_description",
        "baseline_type_units_analyzed",
        "population",
        "intervention",
        "condition",
    ]:
        feats.append(c(k).str.len_chars().alias("len_" + k))
    for k in ["minimum_age", "maximum_age"]:
        feats.append(
            pl.when(c(k).str.contains("Year"))
            .then(c(k).str.extract(r"(\d+)", 1).cast(pl.Float32))
            .when(c(k).is_not_null())
            .then(pl.lit(0.5))
            .alias(k)
        )
    for k in ["criteria", "brief_summaries", "detailed_descriptions", "baseline_population"]:
        for j, word in enumerate([r"\d+", r"~", "%"]):
            feats.append(c(k).str.count_matches(word).alias("count" + k + str(j)))
    for k in [
        "enrollment",
        "number_of_arms",
        "number_of_groups",
        "sites",
        "countries",
        "cities",
        "states",
        "names",
        "named",
        "us",
        "cn",
        "jp",
        "eu",
        "academic",
        "onc_site",
        "anon_site",
        "experienced",
        "biggest",
        "single_use",
        "sponsors",
        "corp",
        "nih",
        "condition_n",
        "condition_min",
        "condition_max",
        "condition_avg",
        "intervention_n",
        "intervention_min",
        "intervention_max",
        "intervention_avg",
    ]:
        feats.append(c(k))
    en = c("enrollment")
    start = c("start_date")
    arm = c("number_of_arms").fill_null(1).clip(1, None)
    feats.extend(
        [
            start.dt.year().alias("start_year"),
            start.dt.month().alias("month"),
            start.dt.day().alias("day"),
            (c("sites") / c("countries")).alias("site_per_country"),
            (en / (c("sites").fill_null(0) + 1)).alias("per_site"),
            (en / arm).alias("per_arm"),
            (en / (arm * (c("sites").fill_null(0) + 1))).alias("per_sitearm"),
            (en / arm % 1).alias("evenarms"),
            (en % 10).alias("round10"),
            (en % 100).alias("round100"),
            (en % 2).alias("even"),
            pl.len().over("source").alias("company"),
            en.median().over("source").alias("typical"),
            (en / (en.median().over("source") + 1)).alias("scaled_n"),
            c("baseline_population").is_not_null().mean().over("source").alias("source_base"),
            (c("official_title") == c("brief_title")).alias("same_title"),
        ]
    )
    words = [
        "cancer|tumor|tumour|carcinoma|neoplasm|melanoma|lymphoma|leukemia",
        "metast|unresectable|refractory|relapsed|advanced",
        "survival",
        "death|mortal",
        "healthy",
        "diabet",
        "heart|coronary|cardiac|cardiovascular|myocardial",
        "pediatric|children|childhood|infant|adolescent",
        "hepat|liver|cirrho",
        "renal|kidney|dialysis",
        "stroke",
        "pain",
        "vaccin|immuniz",
        "arthritis",
        "pulmonary|asthma|respiratory",
        "depress|psych|schizophrenia",
        "device|implant",
        "surg|operation",
        "smok|tobacco",
        "placebo",
        "random",
        "double.blind",
        "open.label",
        "compar",
        "versus| vs[. ]",
        "parallel",
        "efficacy",
        "safety",
        "dose",
        "tolerab",
        "extension|long.term",
        "pharmacokinet",
        "pilot|feasibility",
        "prevent",
        "primary",
        "equivalen|non.inferior",
        "superior",
        "observational|registry|retrospective",
        "treatment.naive",
        "adjuvant",
        "chemotherap",
        "exercise|training|education|behavior|lifestyle",
        "diagnos|screening",
        "mg",
        "elder|older",
        "chronic",
        "severe",
        "days?\\b",
        "weeks?\\b",
        "months?\\b",
        "years?\\b",
        "follow.up",
        "quality of life",
        "cohort",
        "progression",
    ]
    s = s.with_columns(
        pl.concat_str(
            ["brief_title", "official_title", "condition", "brief_summaries"],
            separator=" ",
            ignore_nulls=True,
        )
        .str.to_lowercase()
        .alias("doc")
    )
    for j, k in enumerate(words):
        feats.append(c("doc").str.contains(k).alias("w" + str(j)))
    for j, k in enumerate(
        [
            "inclusion",
            "exclusion",
            "ecog|karnofsky",
            "creatinine",
            "survival|life expectancy",
            "hiv",
            "prior",
            "pregnan",
            "healthy",
            "abnormal",
        ]
    ):
        feats.append(c("criteria").str.count_matches("(?i)" + k).alias("cri" + str(j)))
    for j, k in enumerate(
        [
            "random",
            "treat|dose",
            "enroll",
            "early|terminat|discontinu|stopped",
            "analysis",
            "exclu",
            "complet",
        ]
    ):
        feats.append(c("baseline_population").str.contains("(?i)" + k).alias("base" + str(j)))
    df = s.select(feats).select(pl.all().cast(pl.Float32))
    return df, sem, bow, s["start_date"].to_numpy().astype("datetime64[D]"), graph, fs


def training(d, n):
    # full outcome analyses; strict success is ALL p-values <.05, while study
    # outcome uses ANY p-value <=.05
    oa = d.db("outcome_analyses").filter(
        c("p_value").is_between(0, 1) & (c("p_value_modifier") != ">").fill_null(True)
    )
    oa = oa.join(
        d.scan("outcomes")
        .filter(c("outcome_type") == "Primary")
        .select(c("id").alias("outcome_id"))
        .collect(),
        on="outcome_id",
    )
    res = oa.group_by(N, "date").agg(
        (c("p_value").max() < 0.05).alias("strict"),
        (c("p_value").min() <= 0.05).alias("any"),
        pl.len().alias("pvals"),
    )
    ac = d.train("study-adverse").rename({"num_of_adverse_events": "adverse"})
    tr = d.train("study-outcome").join(res, on=N)
    assert (tr["any"].cast(pl.Int64) == tr["outcome"]).all()
    y = np.full((n, 4), np.nan, dtype=np.float32)
    y[ac[N].to_numpy(), 0] = ac["adverse"].to_numpy()
    y[tr[N].to_numpy(), 1:] = tr.select("outcome", "strict", "pvals").to_numpy()
    start = np.full(n, np.datetime64(d.cut, "D"))
    for x in (ac, tr):
        start[x[N].to_numpy()] = x["timestamp"].to_numpy().astype("datetime64[D]")
    ends = (
        pl.concat(
            [
                d.scan(k).select(N, "date").collect()
                for k in [
                    "outcomes",
                    "reported_event_totals",
                    "outcome_analyses",
                    "drop_withdrawals",
                ]
            ]
        )
        .group_by(N)
        .agg(c("date").min())
    )
    end = np.full(n, np.datetime64("2100-01-01", "D"))
    end[ends[N].to_numpy()] = ends["date"].to_numpy().astype("datetime64[D]")
    return y, start, end


def text_graph_features(y, emb, graph, bow, en):
    # K-fold stacking. Entire studies, not individual labels, are held out.
    import torch
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge

    n = len(y)
    fold = np.random.default_rng(128).integers(0, 5, n)
    has = np.isfinite(y[:, :2]).any(axis=1)
    features = {}
    tf = TfidfVectorizer(
        max_features=65000, min_df=5, strip_accents=None, sublinear_tf=True, dtype=np.float32
    ).fit_transform(bow)
    lograte = np.log((y[:, 0] + 0.6) / (en + 15)).clip(-7, 1)
    code = emb - emb.mean(axis=0)
    code = normalize(code)
    z = torch.as_tensor(code, dtype=torch.float16, device="cuda")
    for j in range(2):
        valid = np.isfinite(y[:, j])
        label = (
            np.c_[lograte, (y[:, 0] > 0), np.sqrt(np.clip(y[:, 0] / (en + 0.1), 0, 1.8))]
            if not j
            else np.c_[y[:, 1], y[:, 2], np.log(y[:, 3])]
        )
        gw = {k: normalize(g, norm="l1") for k, g in graph.items()}
        for f in range(6):
            train = np.flatnonzero(valid & (fold != f))
            idx = np.flatnonzero((has & (fold == f)) if f < 5 else ~has)
            b = label[train].astype(np.float32)

            def store(name, q):
                q = q.reshape(len(idx), -1)
                for a in range(q.shape[1]):
                    key = str(j) + name + str(a)
                    if key not in features:
                        features[key] = np.zeros(n, np.float32)
                    features[key][idx] = q[:, a]

            for k, g in graph.items():
                # aggregate neighbour responses, smoothing rare groups
                gt = g[train].T
                cnt = np.asarray(gt.sum(axis=1)).ravel()
                r = (gt @ b + 2 * b.mean(0)) / (cnt[:, None] + 2)
                gq = gw[k][idx]
                store(k, gq @ np.c_[r, np.log1p(cnt)])
            pred = (
                Ridge(alpha=2.8, solver="lsqr", tol=1e-3, max_iter=40)
                .fit(tf[train], b)
                .predict(tf[idx])
            )
            store("lex", pred)
            pred = Ridge(alpha=13, solver="cholesky").fit(code[train], b).predict(code[idx])
            store("semantic", pred)
            # nearest neighbours by meaning
            simtri = z[train].T.contiguous()
            vals = torch.as_tensor(b, device="cuda")
            parts = []
            for block in np.array_split(idx, max(1, len(idx) // 1536)):
                val, ix = (z[block] @ simtri).topk(64)
                val = val.float()
                ys = vals[ix]
                parts.append(
                    torch.cat(
                        [
                            val[:, [0, 4, 63]],
                            ys[:, 0],
                            ys[:, :8].mean(1),
                            ys.mean(1),
                            (ys * torch.softmax(val * 24, dim=1)[:, :, None]).sum(1),
                        ],
                        dim=1,
                    )
                    .cpu()
                    .numpy()
                )
            store("knn", np.concatenate(parts))
        log("auxiliary features", j)
    return pl.DataFrame(features)


def site_times(d, df, start, end, cut, y):
    # Model the hazard of observing primary-outcome results. We do not use
    # the future study or site query lists (even as unlabelled examples).
    static = df.to_numpy()
    birth = start.astype("int64")
    es = end.astype("int64")
    dates = np.unique(cut[np.isfinite(y[:, 1])]).astype("int64")
    rng = np.random.default_rng(692)
    arr = []
    labs = []
    for t in [*dates[-8:], np.datetime64(d.cut, "D").astype("int64")]:
        keep = (birth <= t) & (es > t) & (df["enrollment"].fill_null(0).to_numpy() > 0)
        last = t > dates[-1]
        if not last:
            keep &= rng.random(len(keep)) < 0.55
        ix = np.flatnonzero(keep)
        delta = (t - birth[ix]).astype(np.float32)
        features = np.column_stack(
            [static[ix], delta, delta / (1 + df["enrollment"].to_numpy()[ix])]
        )
        if not last:
            arr.append(features)
            labs.append((es[ix] <= t + 365) & np.isfinite(y[ix, 1]))
    train = np.concatenate(arr)
    response = np.concatenate(labs)
    out = np.zeros(len(y))
    log("timing", train.shape)
    timing = cat(train, response, features, n=420, depth=7, lr=0.08, seed=5)
    out[ix] = timing
    return out


def site_aggregate(d, fs, p, timing):
    x = fs.with_columns(
        p=pl.Series(p[fs[N].to_numpy()]), weight=pl.Series(timing[fs[N].to_numpy()])
    )
    x = x.group_by("facility_id").agg(
        c("weight").sum().alias("mass"),
        (c("p") * c("weight")).sum().alias("score"),
        c("weight").max().alias("max"),
    )
    x = (
        d.query("site-success")
        .select("facility_id")
        .join(x, on="facility_id", how="left", maintain_order="left")
        .fill_null(0)
    )
    mass = x["mass"].to_numpy()
    score = x["score"].to_numpy()
    peak = x["max"].to_numpy()
    mu = (score + 0.0006) / (mass + 0.0016)
    # A single outcome has a binary median; multi-study sites regress
    # towards a fractional prediction, since they average more trials.
    spread = mass - peak
    lo = 0.5 - 0.27 * np.minimum(spread, 0.95)
    res = np.where(mu < lo, 0, np.where(mu > 1 - lo, 1, 0.5))
    res = np.where(spread > 1.3, mu, res)
    return res


def tree_models(d, x, y, en, ns):
    ix = np.flatnonzero(np.isfinite(y[:, 1]))
    eff = y[ix]
    advix = np.flatnonzero(np.isfinite(y[:, 0]))
    adv = y[advix, 0]
    sz = en[advix]
    ps = []
    strict = []
    for j in range(7):
        depth = [4, 5, 6][j % 3]
        w = (ns[ix] + 1) ** (0.16 if j % 2 else 0)
        w = w / w.mean()
        for yy, li in [(eff[:, 1], ps), (eff[:, 2], strict)]:
            li.append(
                cat(
                    x[ix],
                    yy,
                    x,
                    n=180,
                    lr=0.06,
                    depth=depth,
                    weight=w,
                    seed=21 + j,
                    l2_leaf_reg=5,
                    random_strength=1.1,
                )
            )
    lo = np.log((adv + 0.6) / (sz + 15)).clip(-8, 1.3)
    rt = np.sqrt(adv / (sz + 2)).clip(0, 1.7)
    pa = []
    for i in range(8):
        a = i % 4
        depth = [6, 7, 5][i % 3]
        weight = (sz + 10).clip(max=8000) ** (0.2 if i % 2 else 0.0)
        pred = cat(
            x[advix],
            lo if a < 2 else rt,
            x,
            loss="MAE",
            n=650,
            depth=depth,
            lr=0.068,
            seed=50 + i,
            weight=weight / weight.mean(),
        )
        pa.append(
            (np.exp(pred) * (en + 15) - 0.6).clip(0) if a < 2 else pred.clip(0) ** 2 * (en + 2)
        )
    return np.mean(ps, axis=0), np.mean(strict, axis=0), np.median(pa, axis=0)


def neural(x, emb, y, en):
    # Shared multilayer model for severe event rates, incidence & significance.
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.preprocessing import QuantileTransformer

    device = "cuda"
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(86)
    sel = np.flatnonzero(np.isfinite(y[:, :2]).any(axis=1))
    x = (
        QuantileTransformer(
            n_quantiles=256, output_distribution="normal", random_state=5, subsample=None
        )
        .fit(x[sel])
        .transform(x)
    )
    x = np.nan_to_num(x).clip(-2.8, 2.8)
    emb = (emb - emb[sel].mean(axis=0)) / (emb[sel].std(axis=0) + 0.004)
    tab = torch.as_tensor(x, device=device, dtype=torch.float32)
    vec = torch.as_tensor(emb, device=device, dtype=torch.float32)
    a = y[:, 0]
    lo = np.log((a + 0.6) / (en + 15)).clip(-8, 1)
    rt = np.sqrt(a / (en + 2)).clip(0, 1.7)
    targ = np.c_[
        (lo + 3.0) / 1.6,
        (rt - 0.2) * 3,
        (a > 0),
        (a > 3),
        (a > 20),
        y[:, 1],
        y[:, 2],
        (y[:, 3] > 1),
    ]
    targ[~np.isfinite(a), :5] = np.nan
    targ[~np.isfinite(y[:, 1]), 5:] = np.nan
    truth = torch.as_tensor(targ, device=device, dtype=torch.float32)
    weights = torch.as_tensor(
        ((en + 20).clip(0, 3000) / 150) ** 0.18, device=device, dtype=torch.float32
    )

    class Net(nn.Module):
        def __init__(self, width, drop):
            super().__init__()
            self.e = nn.Sequential(
                nn.Dropout(drop), nn.Linear(768, 128), nn.BatchNorm1d(128), nn.SiLU()
            )
            self.m = nn.Sequential(nn.BatchNorm1d(x.shape[1]), nn.Dropout(0.08))
            self.mlp = nn.Sequential(
                nn.Linear(128 + x.shape[1], width),
                nn.BatchNorm1d(width),
                nn.SiLU(),
                nn.Dropout(drop),
                nn.Linear(width, 128),
                nn.BatchNorm1d(128),
                nn.SiLU(),
                nn.Dropout(drop * 0.7),
                nn.Linear(128, 8),
            )

        def forward(self, i):
            return self.mlp(torch.cat([self.m(tab[i]), self.e(vec[i])], dim=1))

    pred = []
    rng = np.random.default_rng(0)
    for j in range(12):
        model = Net([256, 384][j % 2], [0.35, 0.45, 0.28][j % 3]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.04)
        for epoch in range(19):
            model.train()
            for i in torch.as_tensor(rng.permutation(sel), device=device).split(512):
                if len(i) < 2:
                    continue
                f = model(i)
                ans = truth[i]
                m = ans.isfinite().float()
                ans = ans.nan_to_num(0)
                loss = (
                    torch.cat(
                        [
                            F.smooth_l1_loss(f[:, :2], ans[:, :2], reduction="none", beta=0.1),
                            F.binary_cross_entropy_with_logits(
                                f[:, 2:], ans[:, 2:], reduction="none"
                            ),
                        ],
                        dim=1,
                    )
                    * m
                )
                loss = (
                    loss[:, :2].sum(1) * (weights[i] if j % 2 else 1)
                    + 0.3 * loss[:, 2:5].sum(1)
                    + 2.0 * loss[:, 5:].sum(1)
                ).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if epoch == 11:
                opt.param_groups[0]["lr"] = 0.0007
            if epoch in [5, 10, 14, 18]:
                model.eval()
                with torch.no_grad():
                    out = (
                        torch.cat(
                            [model(ix) for ix in torch.arange(len(x), device=device).split(8192)]
                        )
                        .cpu()
                        .numpy()
                    )
                pred.append(out)
    pred = np.mean(pred, axis=0)
    ma = (np.exp(pred[:, 0] * 1.6 - 3) * (en + 15) - 0.6).clip(0)
    mb = (pred[:, 1] / 3 + 0.2).clip(0) ** 2 * (en + 2)
    return 1 / (1 + np.exp(-pred[:, 5])), 1 / (1 + np.exp(-pred[:, 6])), 0.5 * (ma + mb)


def evaluate(d, df, aux, emb, y, start, cut, end, fs):
    en = df["enrollment"].fill_null(1).to_numpy().clip(1)
    ns = df["sites"].fill_null(0).to_numpy()
    x = mat(df.hstack(aux), df.columns + aux.columns)
    age = (cut - start).astype(np.float32)
    x = np.column_stack([x, age, age / (en + 10), age * (ns + 1) / (en + 5)])
    log("model features", x.shape)

    def save(name, p):
        idx = d.query(name)[N].to_numpy()
        d.save(name, p[idx])

    tm = site_times(d, df, start, end, cut, y)
    from pfn import tab

    log("representation learner")
    n_any, n_all, n_adv = neural(x, emb, y, en)
    log("boosting")
    t_any, t_all, t_adv = tree_models(d, x, y, en, ns)
    # Use a fixed population drawn from the registry, independent of all
    # query files. Predict only for studies with no recorded completion.
    active = end > np.datetime64(d.cut, "D")
    train = np.isfinite(y[:, 1])

    def efficacy(j):
        p = np.full(len(y), 0.4)
        p[active] = tab(x[train], y[train, j].astype(int), x[active], estimators=4)
        return p

    p = 0.55 * t_any + 0.32 * efficacy(1) + 0.13 * n_any
    s = 0.5 * t_all + 0.45 * efficacy(2) + 0.05 * n_all
    save("study-outcome", p)
    d.save("site-success", site_aggregate(d, fs, s, tm))
    # Death reporting is much more frequent in recent registry records.
    # Correct underprediction in high incidence trials, and also fit a
    # recent-only model with an explicit reporting era variable.
    both = 0.5 * n_adv + 0.5 * t_adv
    adj = both * (1 + np.clip((both / en - 0.25) * 1.25, 0, 0.32))
    yr = cut.astype("datetime64[Y]").astype("int") + 1970
    xf = np.column_stack([x, yr, yr >= 2017, yr >= 2018]).astype(np.float32)
    train = np.isfinite(y[:, 0]) & (yr >= 2016)
    rate = np.sqrt((y[train, 0] / (en[train] + 2)).clip(0, 2.4))
    recent = tab(xf[train], rate, xf[active], estimators=6, reg=True)
    adj[active] = 0.68 * adj[active] + 0.32 * recent.clip(0) ** 2 * (en[active] + 2)
    # Very large population/database studies frequently report none;
    # avoid unbounded extrapolation of a per-subject estimate.
    adj *= np.minimum(1, 90000 / en)
    save("study-adverse", adj)


def run(d):
    from embed import embed

    df, sem, bow, start, graph, fs = prepare(d)
    y, cut, end = training(d, len(df))
    log("trial features", df.shape)
    emb = embed(sem)
    log("encoded")
    aux = text_graph_features(y, emb, graph, bow, df["enrollment"].fill_null(1).to_numpy())
    evaluate(d, df, aux, emb, y, start, cut, end, fs)
