"""Clinical trial tasks. The study is the predictive unit even for a site.
We learn separate endpoints for any vs all significant primary tests, and
combine study forecasts at a facility using a prospective reporting model.
"""

import gc
import warnings

import numpy as np
import pandas as pd
import polars as pl
from common import DEV, SEED, TD, Data, cat, lgb, log, pfn, score
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
C = pl.col
ID = "nct_id"


def get_all(db):
    fp = db.cache / "tr.pkl"
    if DEV and fp.exists():
        return pd.read_pickle(fp)

    def read(name, cols=None):
        return db.table(name, "date", cols)

    s = db.table("studies", "start_date").set_index(ID).sort_index()
    for key in ["designs", "eligibilities"]:
        y = read(key).set_index(ID).drop(columns=["id", "date"])
        s = s.join(y[~y.index.duplicated()])
    n = len(s)
    assert np.array_equal(s.index, np.arange(n))
    # multi-valued clinical vocabularies and sponsors
    rels = {}
    fts = {}
    docs = {}
    for k, j in [("conditions", "condition"), ("interventions", "intervention"), ("sponsors", "sponsor")]:
        key = j + "_id"
        e = read(k + "_studies")
        e = e[e.nct_id < n]
        meta = db.table(k).set_index(key)
        g = e.groupby(ID)[key]
        fts[j + "s"] = g.nunique()
        pop = e[key].map(e[key].value_counts())
        fts[j + "pop"] = pop.groupby(e.nct_id).max()
        fts[j + "rare"] = pop.groupby(e.nct_id).min()
        term = e[key].map(meta.name if j == "sponsor" else meta.mesh_term).fillna("")
        docs[j] = term.groupby(e.nct_id).agg(", ".join).reindex(s.index).fillna("")
        if j == "sponsor":
            cc = e[key].map(meta.agency_class)
            fts["cosponsor_industry"] = (cc == "INDUSTRY").groupby(e.nct_id).sum()
            fts["cosponsor_nih"] = (cc == "NIH").groupby(e.nct_id).sum()
        else:
            large = pop.groupby(e.nct_id).transform("max") == pop
            fts[j + "_primary"] = e[large].groupby(ID)[key].min()
        rels[j] = e[[ID, key]].to_numpy(dtype=np.int32)
    # Geographical breadth and characteristic facility sophistication.
    links = read("facilities_studies", [ID, "facility_id"])
    links = links[links.nct_id < n].dropna()
    rels["facility"] = links.to_numpy(dtype=np.int32)
    fac = db.table("facilities").set_index("facility_id")
    fi = links.facility_id
    fg = links.nct_id
    fts["sites"] = links.groupby(ID).size()
    fts["nfac"] = links.groupby(ID).facility_id.nunique()
    country = fi.map(fac.country)
    fts["countries"] = country.groupby(fg).nunique()
    fts["cities"] = fi.map(fac.city).groupby(fg).nunique()
    fts["states"] = fi.map(fac.state).groupby(fg).nunique()
    pop = fi.map(fi.value_counts())
    for k, v in [
        ("us", country == "United States"),
        ("canada", country == "Canada"),
        ("asia", country.isin(["China", "Korea, Republic of", "Japan", "India"])),
        ("europe", country.isin(["France", "Germany", "United Kingdom", "Belgium", "Spain", "Italy"])),
        ("china", country == "China"),
        ("japan", country == "Japan"),
        ("unique", pop == 1),
        ("siteLarge", pop >= 50),
        ("siteLog", np.log1p(pop)),
    ]:
        fts[k] = v.groupby(fg).mean()
    for k, pattern in [
        ("univ", "univer|college|institut|academ|school"),
        ("clinic", "clinic|hospital|health"),
        ("research", "research|study|site|investig"),
    ]:
        fts[k] = fi.map(fac.name.fillna("").str.contains(pattern, case=False).astype("f")).groupby(fg).mean()
    fts["sitemax"] = pop.groupby(fg).max()
    fts["sitemin"] = pop.groupby(fg).min()
    fts["siteidmin"] = fi.groupby(fg).min()
    fts["percenter"] = s.enrollment / fts["sites"].clip(1)
    fts["siteratio"] = fts["nfac"] / fts["sites"]
    fts["bycountry"] = fts["sites"] / fts["countries"].clip(1)
    fts["sponsorsites"] = fts["sites"] / fts["sponsors"].clip(1)
    fts["idrange"] = fi.groupby(fg).max() - fts["siteidmin"]
    log("graph", n)
    # Structured start-of-study fields
    cats = [
        "phase",
        "study_type",
        "source_class",
        "enrollment_type",
        "has_dmc",
        "is_fda_regulated_drug",
        "is_fda_regulated_device",
        "is_unapproved_device",
        "is_ppsd",
        "is_us_export",
        "biospec_retention",
        "plan_to_share_ipd",
        "allocation",
        "intervention_model",
        "observational_model",
        "primary_purpose",
        "time_perspective",
        "masking",
        "subject_masked",
        "caregiver_masked",
        "investigator_masked",
        "outcomes_assessor_masked",
        "gender",
        "sampling_method",
        "healthy_volunteers",
        "adult",
        "child",
        "older_adult",
    ]
    for k in cats:
        fts[k] = pd.factorize(s[k].fillna("~"), sort=True)[0]
    for k in [
        "source",
        "phase",
        "masking",
        "allocation",
        "study_type",
        "source_class",
        "primary_purpose",
        "intervention_model",
    ]:
        fts[k + "freq"] = s[k].map(s[k].value_counts())
    for k in ["source", "source_class", "phase", "primary_purpose"]:
        g = s.groupby(k)
        fts[k + "meanN"] = g.enrollment.transform("median")
        fts[k + "relN"] = s.enrollment / fts[k + "meanN"].clip(1)
    for k in ("minimum_age", "maximum_age"):
        val = s[k].str.extract(r"(\d+)", expand=False).astype("f")
        fts[k] = val.where(s[k].str.contains("Year", na=True), 0.0)
    fts["industry"] = s.source_class == "INDUSTRY"
    fts["treatment"] = s.primary_purpose == "Treatment"
    fts["random"] = s.allocation == "Randomized"
    fts["official"] = s.official_title.notna()
    fts["nsource"] = s.source.str.len()
    fts["srcid"] = pd.factorize(s.source)[0]
    fts["acron"] = s.acronym.notna()
    fts["studyYear"] = s.start_date.dt.year
    fts["studyMonth"] = s.start_date.dt.month
    fts["studyDay"] = s.start_date.dt.day
    fts["startweekday"] = s.start_date.dt.weekday
    fts["exactdate"] = s.start_date.dt.day != 1
    fts["dateknown"] = s.start_date.map(s.start_date.value_counts())
    for k in ("enrollment", "number_of_arms", "number_of_groups"):
        fts[k] = s[k]
    en = s.enrollment.fillna(0)
    arms = s.number_of_arms.fillna(1).clip(1)
    fts["log_en"] = np.log1p(en.clip(0))
    fts["perarm"] = en / arms
    fts["persitearm"] = fts["percenter"] / arms
    fts["percountry"] = en / fts["countries"].clip(1)
    fts["sizeadj"] = np.log1p(en) / (1 + np.log1p(fts["sites"].fillna(1)))
    fts["even"] = en % 2
    fts["modarms"] = en % arms
    fts["multiple10"] = en % 10
    fts["roundN"] = en % 10 == 0
    fts["round100"] = en % 100 == 0
    fts["armround"] = fts["perarm"] % 10 == 0
    fts["roundness"] = np.minimum(en % 50, 50 - en % 50) / en.clip(1)
    fts["multsite"] = fts["nfac"] > 1
    fts["small"] = en < 25
    fts["density"] = fts["sites"] / (en + 1)
    # Text processing. Compute feature maps on all studies; the learned text
    # models below use only historical labels for fitting.
    for k in [
        "brief_title",
        "official_title",
        "brief_summaries",
        "detailed_descriptions",
        "criteria",
        "baseline_population",
        "masking_description",
        "intervention_model_description",
        "acronym",
        "target_duration",
        "baseline_type_units_analyzed",
        "population",
    ]:
        z = s[k].fillna("")
        fts[k + "len"] = z.str.len()
        if k not in [
            "detailed_descriptions",
            "masking_description",
            "intervention_model_description",
            "acronym",
            "target_duration",
            "baseline_type_units_analyzed",
            "population",
        ]:
            u = pl.Series(z)
            for i, pat in enumerate([r"\d+", r"[A-Z]", r"[;:()\-/]", r"\s", r"\d+\.\d+"]):
                fts[k + "f" + str(i)] = u.str.count_matches(pat).to_numpy()
    title = s.brief_title.fillna("")
    official = s.official_title.fillna("")
    summary = s.brief_summaries.fillna("")
    base = s.baseline_population.fillna("")
    cri = s.criteria.fillna("")
    clinical = docs["condition"] + " " + docs["intervention"]
    main = title + " " + official + " " + clinical
    terms = {
        "tumor": "cancer|lymphoma|leukemia|tumou?r|neoplasm|myeloma|sarcoma|carcinoma|oncolog|melanoma|malignan|glioma",
        "late": "advanced|metast|relaps|refractory|unresectable|recurrent|stage (iv|iii|3|4)|progressi|second.line|palliative",
        "chemo": "radiation|chemotherap|chemoradi|radiotherap|platin|infusion|autologous|stem.cell|high.dose",
        "survival": "survival|mortality|deaths?|disease.free|life.threatening|terminal",
        "heart": "cardio|myocardi|heart|coronary|ventricular|infarct|atrial|aortic|stent|arterial|angina",
        "vascular": "vascular|stroke|embol|artery|thrombo|ischemi|infarct|bleeding|coagula|cerebr",
        "diabetes": "diabet|glucose|insulin|glycemic|metabolic|lipid|cholesterol|obes",
        "highrisk": "high.risk|elevated risk|at risk|severe|failure|injury|acute|resistant|critically|hospitali|illness|complicated|emergency",
        "htn": "hypertens|blood pressure",
        "renal": "kidney|renal|dialysis|nephro",
        "liver": "liver|hepat|cirrho",
        "lung": "respiratory|pulmonary|asthma|bronch|copd|lung|pneumon",
        "transplant": "transplant|graft|donor",
        "immuno": "immun|virus|hiv|viral|syndrome|infect|aids",
        "vaccine": "vaccin|immunogenic|immunizat|inoculation|influenza",
        "covid": "covid|sars.cov|coronavirus",
        "pain": "pain|analgesi|anesth|osteoarth|migraine|headache",
        "surgery": "surg|resection|operative|implant|replacement|repair|procedure|undergoing|perioper|intervention device",
        "psych": "depress|mental|behavior|smok|addict|alcohol|anxiety|stress|opioid|psycho|substance|schizophren|bipolar",
        "neuro": "neuro|brain|alzheimer|parkinson|multiple sclerosis|epilep|seizure|dementia",
        "pregnant": "pregnan|birth|infant|neonat|newborn|childbirth|preterm|maternal",
        "children": "child|pediatric|adolescent|juvenile|youth|boys|girls|students?",
        "elder": "elder|older|frail|geriatric|aged|aging",
        "eye": "ophthalm|ocular|eye |macular|retina|vision|cataract",
        "skin": "skin|dermat|psoria|acne|cosmetic|topical|eczema|alopecia",
        "immune": "arthriti|lupus|autoimmune|crohn|rheumat|colitis|inflammatory|allerg",
        "healthy": "healthy|normal (adult|volunteer)|bioequiv|pharmacokinet|tolerability|food effect|bioavailability",
        "diet": "fitness|exercise|physical activity|nutrition|lifestyle|diet|supplement|weight loss|walking",
        "behavior": "counsel|education|intervention|training|program|support|mindful|caregiver|mobile|pilot|feasibility",
        "safety": "safety|adverse|toxicity|tolerability|dose.escalation|side effect|complication",
        "success": "efficacy|effective|superiority|benefit|evaluate|effect of|impact of|response|efficiency",
        "device": "device|system|monitor|catheter|pacemaker|valve|defibrill|ablation|implant|diagnostic",
        "active_comp": "active.control|non.inferior|noninferior|equivalence|head.to.head|standard (of )?care|usual care|sham",
        "placebo": "placebo|vehicle.control|negative control",
        "compare": "comparison|versus|comparative|compare|\\bvs\\b",
        "controlled": "controlled|double.blind|multicent|parallel.group|randomi",
        "open": "open.label|extension|long.term|follow.up|observational|registry|prospective|real.world",
        "dose": "dose|dosing|milligram|mg\\b|daily|weekly",
        "therapy": "treatment|therap|investigational|patients?|subjects?",
        "short": "single dose|single.dose|crossover|cross.over|cross.sectional|hours?|short.term",
        "blinded": "mask|blind|stratified|pivotal|multi.national",
        "phase3": "phase (iii|3)|phase(iii|3)",
        "parallel": "parallel|compar|group|two.arm",
        "longterm": "year|long.term|surveillance|outcomes|prevention|events|prevalence|registry|cohort",
        "antibody": "mab\\b|nib\\b|immunotherapy|biologic|inhibitor",
        "combo": "combination|plus|add.on|adjunct|added|\\+",
        "terminated": "terminat|suspend|premature|discontinu|stopped|futility|halted|early clos|insufficient",
        "positive": "significan|improv|reduce|better|superior|effective|beneficial",
    }
    for prefix, v in [("title", main), ("summary", summary)]:
        strcol = pl.Series(v.str.lower())
        for k, r in terms.items():
            fts[prefix + "_" + k] = strcol.str.contains(r).to_numpy()
    for k, r in [
        ("itt", "itt|intent.to|intention.to|randomi"),
        ("exposed", "receiv|dos|treated|medication|drug|expos"),
        ("dna", "excluded|at least|withdraw|fail|only|not |eligible|complete|includ|protocol"),
        ("early", terms["terminated"]),
        ("safe", "safe|toler|adverse"),
    ]:
        fts["base" + k] = pl.Series(base.str.lower()).str.contains(r).to_numpy()
    for k, txt in [
        ("main", main + " " + summary),
        ("desc", s.detailed_descriptions.fillna("").str[:1800]),
        ("criteria", cri.str[:1500]),
    ]:
        duration = pl.Series(txt.str.lower())
        yy = []
        for term, factor in [("years?", 365), ("months?", 30), ("weeks?", 7), ("days?", 1)]:
            raw = (
                duration.str.extract_all(r"\b\d{1,3}[- ]" + term + r"\b")
                .list.eval(pl.element().str.extract("(\\d+)", 1).cast(pl.Int32))
                .list.max()
                .fill_null(0)
                .to_numpy()
                * factor
            )
            yy.append(raw)
        fts[k + "_dur"] = np.maximum.reduce(yy)
    fts["earlyEnd"] = (
        pl.Series((base + " " + summary + " " + s.detailed_descriptions.fillna("")).str.lower())
        .str.contains(terms["terminated"])
        .to_numpy()
    )
    docs["short"] = clinical + " " + title + " " + official
    docs["medical"] = title + ". " + clinical + ". " + summary.str[:1300] + " " + official
    docs["long"] = summary.str[:1800] + " " + s.detailed_descriptions.fillna("").str[:1600] + " " + base
    docs["elig"] = cri.str[:2400]
    docs["risk"] = title + ". " + clinical + ". " + cri.str[:1300]
    docs["source"] = s.source.fillna("") + " " + docs["sponsor"]
    docs["combo"] = pd.Series([""] * n)
    for k in cats:
        docs["combo"] += k + "_" + s[k].fillna("na").str.replace("[^A-Za-z0-9]", "", regex=True) + " "
    log("structured and clinical features", len(fts))
    # Dates on these four tables represent the end of the trial. Use them
    # as *historical* labels/censoring times, never prospective features.
    o = read("outcomes", ["id", ID, "outcome_type", "date"])
    oa = read("outcome_analyses", [ID, "outcome_id", "p_value", "p_value_modifier", "date"])
    dr = read("drop_withdrawals", [ID, "date"])
    rt = read("reported_event_totals", [ID, "date", "event_type", "subjects_affected"])
    end = pd.concat([z[[ID, "date"]] for z in [o, oa, dr, rt]]).groupby(ID).date.min().reindex(s.index)
    primary = oa[
        (oa.p_value_modifier != ">")
        & oa.p_value.between(0, 1)
        & oa.outcome_id.isin(o.loc[o.outcome_type == "Primary", "id"])
    ]
    p = primary.groupby(ID).p_value.agg(["min", "max", "size"]).reindex(s.index)
    y = pd.DataFrame(index=s.index)
    y["start"] = s.start_date
    y["end"] = end
    y["success"] = (p["min"] <= 0.05).where(p["size"].notna()).astype(float)
    y["all"] = (p["max"] < 0.05).where(p["size"].notna()).astype(float)
    y["analyses"] = p["size"]
    y["loggedp"] = -np.log10(p["min"].clip(1.0e-6, 1))
    y["severe"] = (
        rt[rt.event_type.isin(["serious", "deaths"]) & rt.subjects_affected.notna()]
        .groupby(ID)
        .subjects_affected.sum()
    )
    y["eligible"] = s.start_date <= end
    numeric = pd.DataFrame(fts, index=s.index).astype("f").replace([np.inf, -np.inf], np.nan)
    out = numeric, y, docs, rels
    if DEV:
        pd.to_pickle(out, fp)
    return out


def vectors(db, docs):
    fp = db.cache / "vectors.npz"
    if DEV and fp.exists():
        return dict(np.load(fp))
    import torch
    from medical import Encoder, Tokenizer, embed

    torch.manual_seed(SEED)
    tok = Tokenizer()
    model = Encoder().eval().to("cuda", dtype=torch.bfloat16)
    vec = {}
    for key, n in [("medical", 208), ("risk", 176)]:
        ids = tok.encode(docs[key], n)
        log("tokenized", key, ids.shape)
        if DEV:
            np.save(db.cache / (key + "tokens.npy"), ids)
        vec[key] = embed(model, ids)
        log("encoded", key, vec[key].shape)
    if DEV:
        np.savez(fp, **vec)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return vec


def ridge_fit(X, Y, lamb=0.7, steps=22):
    # Sparse multi-target ridge by simultaneous conjugate gradients in the
    # dual. X is already row-normalized. The handles are training-only.
    b = Y.mean(0)
    r = (Y - b).astype("f")
    p = r.copy()
    alpha = np.zeros_like(p)
    rs = np.sum(r * r, 0, dtype="d")
    mt = X.T.tocsr()
    for _ in range(steps):
        h = X @ (mt @ p) + lamb * p
        a = rs / np.maximum(np.sum(h * p, axis=0, dtype="d"), 1e-12)
        alpha += a * p
        r -= a * h
        rs1 = np.sum(r * r, 0, dtype="d")
        p[:] = r + p * (rs1 / np.maximum(rs, 1e-12))
        rs = rs1
    return mt @ alpha, b


def add_ridge(g, Y, train, folds, reg):
    # Predictions for each training row come from other studies.
    out = np.empty_like(Y, dtype="f")
    for i, (tr, va) in enumerate(folds):
        if not len(va):
            continue
        w, b = ridge_fit(g[tr], Y[tr], lamb=reg)
        out[va] = g[va] @ w + b
    return out


def dense_summary(vec, y, folds):
    import torch

    torch.set_float32_matmul_precision("high")
    E = torch.tensor(vec, device="cuda")
    yn = torch.tensor(y, dtype=torch.float32, device="cuda")
    p = torch.empty((len(vec), 4 * y.shape[1] + 1), device="cuda")
    with torch.inference_mode():
        for tr, va in folds:
            if not len(va):
                continue
            train = E[tr]
            label = yn[tr]
            bar = label.mean(0)
            emb = train.mean(0)
            x = train - emb
            zt = label - bar
            reg = 1.1
            w = torch.linalg.solve(x.T @ x + reg * torch.eye(x.shape[1], device="cuda"), x.T @ zt)
            for i in range(0, len(va), 4096):
                j = va[i : i + 4096]
                a = E[j]
                s = a @ train.T
                sim, inds = torch.topk(s, 64, 1)
                pred = label[inds]
                sm = (pred * torch.softmax(23 * sim, dim=1)[:, :, None]).sum(1)
                p[j] = torch.cat([bar + (a - emb) @ w, sm, pred[:, :5].mean(1), pred.mean(1), sim[:, :1]], 1)
    out = p.cpu().numpy()
    del p, E, yn
    torch.set_float32_matmul_precision("highest")
    return out


def encodings(db, X, Y, docs, rels, vec):
    fp = db.cache / "extra.pkl"
    if DEV and fp.exists():
        return pd.read_pickle(fp)
    n = len(X)
    en = X.enrollment.fillna(0).clip(1).to_numpy()
    target = {}
    for k in ("success", "severe"):
        idx = Y[k].notna().values
        train = np.flatnonzero(idx)
        test = np.flatnonzero(~idx)
        if k == "success":
            v = Y.loc[:, ["success", "all", "analyses"]].to_numpy(dtype="f")
            v[:, 2] = np.log1p(v[:, 2])
            names = ["best", "strict", "tests"]
        else:
            count = Y.severe.values
            rate = (count + 0.2) / (en + 2)
            v = np.stack(
                [np.arcsinh(22 * rate).clip(0, 5), np.sqrt(np.minimum(1, rate)), np.log1p(count).clip(0, 7)],
                1,
            ).astype("f")
            names = ["risk", "rate", "logcount"]
        folds = [
            (train[a], train[b]) for a, b in KFold(n_splits=5, shuffle=True, random_state=SEED).split(train)
        ] + [(train, test)]
        target[k] = train, v, folds, names
    log("cross-fitted stack")
    out = {}
    for key, edges in rels.items():
        mat = sparse.csr_matrix((np.ones(len(edges), "f"), edges.T), shape=(n, int(edges[:, 1].max()) + 1))
        mat.data[:] = 1
        for k, (train, v, folds, names) in target.items():
            result = np.empty((n, len(names) + 2), "f")
            for tr, va in folds:
                sub = mat[tr].T.tocsr()
                cnt = sub @ np.ones(len(tr), "f")
                total = sub @ v[tr]
                den = mat[va] @ cnt
                avg = (mat[va] @ total + v[tr].mean(0) * 2) / (den[:, None] + 2)
                result[va, : len(names)] = avg
                result[va, -2] = den
                result[va, -1] = mat[va] @ (cnt > 0).astype("f")
            for j, name in enumerate(names + ["cnt_" + k, "known_" + k]):
                out[key + "_" + name] = result[:, j]
    for key, V in vec.items():
        for k, (train, v, folds, names) in target.items():
            stack = dense_summary(V, v, folds)
            for j in range(4):
                for i, name in enumerate(names):
                    out[key + "_" + name + "_" + str(j)] = stack[:, j * len(names) + i]
            out[key + "_sim_" + k] = stack[:, -1]
        log("biomed oof", key)
    # Multiple TF-IDF views, including a categorical/sponsor vocabulary.
    for key in ["short", "combo", "elig", "long"]:
        if key == "combo":
            s = docs[key] + " " + docs["source"] + " " + docs["condition"] + " " + docs["intervention"]
        else:
            s = docs[key]
        common = Y.severe.notna() | Y.success.notna()
        tf = TfidfVectorizer(
            sublinear_tf=True,
            min_df=3 if key in ["short", "combo"] else 8,
            ngram_range=(1, 2) if key in ["short", "combo"] else (1, 1),
            max_features=85000,
            dtype=np.float32,
        )
        tf.fit(s[common])
        mat = tf.transform(s)
        for k, (train, v, folds, names) in target.items():
            stack = add_ridge(mat, v, train, folds, 0.85)
            for i, name in enumerate(names):
                out["words_" + key + "_" + name] = stack[:, i]
        del mat
        gc.collect()
        log("tfidf stack", key)
    extra = pd.DataFrame(out)
    if DEV:
        extra.to_pickle(fp)
    return extra


def with_time(X, age, year):
    z = X.copy()
    z["days"] = age
    z["est_duration"] = z.days.clip(lower=0) + 172
    z["year"] = year
    z["recruit"] = z.enrollment / z.est_duration
    z["per_center_day"] = z.percenter / z.est_duration
    z["enroll_time"] = z.enrollment * z.est_duration / 365
    z["riskyrs"] = z.est_duration / 365 * z.older_adult
    z["ratearm"] = z.perarm / z.est_duration
    z["dur_ratio"] = z.main_dur / z.est_duration
    z["dur_diff"] = z.main_dur - z.est_duration
    return z.astype("f")


def hazard(db, X, Y):
    cache = db.cache / "hazard.npy"
    if DEV and cache.exists():
        return np.load(cache)
    # Model which ongoing trials will be reporting primary tests within a year
    # (including the probability of reporting any results at all).
    dates = [db.cut - TD(days=365 * j) for j in range(9, -1, -1)]
    mats = []
    targets = []
    rng = np.random.default_rng(SEED)
    important = [
        k
        for k in X
        if not k.startswith(
            (
                "title_",
                "summary_",
                "criteriaf",
                "official_titlef",
                "brie",
                "sourcefreq",
                "siteid",
                "srcid",
                "idrange",
            )
        )
        or k.endswith(
            ("cancer", "late", "phase3", "controlled", "placebo", "open", "longterm", "survival", "safety")
        )
    ]
    for t in dates:
        age = (t - Y.start).dt.days
        alive = ((Y.end > t) | Y.end.isna()) & (age >= 0)
        if t == db.cut:
            z = with_time(X[important], age, t.year)
            break
        report = Y.success.notna() & (Y.end <= t + TD(days=365))
        keep = alive & (report | (rng.random(len(Y)) < 0.32))
        mats.append(with_time(X.loc[keep, important], age[keep], t.year))
        targets.append(report[keep].values)
    train = pd.concat(mats, ignore_index=True)
    y = np.concatenate(targets)
    log("publication model", train.shape, y.mean())
    models = []
    for j in range(2):
        prob = cat(train, y, z, n=405, d=6 + j, lr=0.082, l2=5, seed=50 + j, gpu=True, imp=j == 0)
        models.append(prob * 0.32 / (1 - prob + prob * 0.32))
    q = np.mean(models, 0) * alive.to_numpy()
    if DEV:
        np.save(cache, q)
    return q


class Site:
    def __init__(self, db, links, h):
        self.db = db
        self.task = "site-success"
        self.tv = db.y(self.task)
        ids = db.query(self.task).facility_id.to_numpy(int)
        n = len(db.table("facilities", cols=["facility_id"]))
        # All aggregations are over the database. Facility queries do not
        # supply any features to one another or to the study-level models.
        self.ii = ids
        self.mix = sparse.csr_matrix((np.ones(len(links)), (links[:, 1], links[:, 0])), shape=(n, len(h)))
        self.w = h**0.9
        self.total = self.mix @ self.w
        # Approximate volume of additional reports beyond the single
        # likeliest one. A sole trial's outcome is binary regardless of
        # its chance of reporting; multiple reports yield a fraction.
        top = self.mix.multiply(h).tocsr().max(axis=1).toarray().ravel()
        others = self.mix @ h - top
        self.temperature = np.minimum(0.88, 0.045 + 0.58 * others)

    def estimate(self, p):
        avg = (self.mix @ (p * self.w) + 0.0004 * 0.42) / (self.total + 0.0004)
        # Interpolate from a binary median decision to a weighted mean.
        return np.clip(0.5 + (avg - 0.485) / self.temperature, 0, 1)[self.ii]

    def evaluate(self, p, title):
        if self.tv is not None:
            score(self.task, self.tv, self.estimate(p), title)

    def emit(self, p):
        self.db.emit(self.task, self.estimate(p))


def pf_select(train, y, reg, maxcols):
    # Fit the column selector solely on historical labelled examples.
    from catboost import CatBoostClassifier, CatBoostRegressor

    model = (CatBoostRegressor if reg else CatBoostClassifier)(
        iterations=155,
        depth=5,
        learning_rate=0.09,
        l2_leaf_reg=3,
        thread_count=8,
        verbose=False,
        allow_writing_files=False,
        random_seed=SEED,
    )
    model.fit(train, y)
    ix = np.argsort(-model.feature_importances_)[:maxcols]
    return list(train.columns[ix])


def pf_study(x, tr, ev, y, reg, seed=0, n=8):
    cols = pf_select(x.iloc[tr], y, reg, 165)
    log("context", len(tr), len(ev), len(cols))
    # Use a fixed population from the database, independent of the query list.
    p = pfn(x.iloc[tr][cols], y, x.iloc[ev][cols], not reg, n=n, seed=seed, fit_mode="fit_with_cache")
    u = np.zeros(len(x))
    u[ev] = p
    return u


def study_matrix(db, X, Y):
    real = Y.end.fillna(db.cut + TD(days=183))
    years = (real.dt.year + real.dt.dayofyear / 365.0).values
    # mimic the coarsened durations available at scoring
    endgap = (db.cut - real).dt.days.values % 365
    ref = real - pd.to_timedelta(365 - endgap, unit="D")
    ref[Y.end.isna()] = db.cut
    age = (ref - Y.start).dt.days
    return with_time(X, age, np.floor(years))


def outcomes(db, X, Y, extra, site):
    x = study_matrix(db, pd.concat([X, extra], axis=1), Y)
    task = "study-outcome"
    tv = db.y(task)
    ii = db.query(task).nct_id.to_numpy(int)
    tr = np.where(Y.success.notna() & Y.eligible)[0]
    ev = np.where(Y.end.isna())[0]

    def check(p, title):
        score(task, tv, p[ii], title)

    log("outcome", len(tr), len(ev), x.shape)
    for key in ["success", "all"]:
        checker = check if key == "success" else site.evaluate
        y = Y[key].values[tr]
        w = np.clip(1.0 - (db.cut.year - x.year.values[tr]) * 0.043, 0.38, 1)
        if key == "all":
            wx = (0.5 + np.log1p(x.nfac.fillna(1).to_numpy()[tr])) ** 0.56
            w = w * wx
        w = w / w.mean()
        trees = []
        cache = db.cache / (key + "trees.npy")
        if DEV and cache.exists():
            trees = list(np.load(cache))
        else:
            for i, (d, n, lr) in enumerate(
                [
                    (5, 280, 0.052),
                    (6, 295, 0.041),
                    (4, 360, 0.047),
                    (7, 225, 0.049),
                    (5, 410, 0.039),
                    (6, 330, 0.04),
                ]
            ):
                cols = (
                    list(x)
                    if i not in (2, 4)
                    else [c for c in x if "words_" not in c and c not in extra.columns]
                )
                p = cat(
                    x[cols].iloc[tr],
                    y,
                    x[cols],
                    n=n,
                    d=d,
                    lr=lr,
                    w=w if i % 2 else None,
                    l2=4,
                    seed=10 + i,
                    imp=i == 0,
                    rsm=0.68,
                )
                trees.append(p)
                checker(p, "cat" + str(i))
            trees.append(
                lgb(x.iloc[tr], y, x, n=147, lr=0.045, leaves=13, mcs=100, ff=0.48, lambda_l2=3, w=w)
            )
            if DEV:
                np.save(cache, np.stack(trees))
        pred = np.mean(trees, 0)
        checker(pred, "catavg")
        if key == "all":
            # The effective number of independent site labels is the
            # number of reporting studies, not the number of facilities.
            # The two temporal holdouts favored shallower trees here.
            shallow = [trees[0]]
            for i, d, n, lr, l2 in [
                (0, 5, 280, 0.052, 4),
                (1, 4, 360, 0.048, 5),
                (3, 5, 235, 0.045, 6),
                (4, 4, 340, 0.044, 3),
                (5, 5, 355, 0.043, 6),
                (6, 5, 270, 0.052, 4),
            ]:
                shallow.append(cat(x.iloc[tr], y, x, n=n, d=d, lr=lr, l2=l2, seed=62 + i, rsm=0.68))
            site.emit(0.4 * pred + 0.6 * np.mean(shallow, 0))
            continue
        f = db.cache / (key + "_pfn.npy")
        if DEV and f.exists():
            pf = np.load(f)
        else:
            pf = pf_study(x, tr, ev, y, False, seed=7)
            if DEV:
                np.save(f, pf)
        checker(pf, "pfn")
        pred = 0.68 * pred + 0.32 * pf
        db.emit(task, pred[ii])


def adverse(db, X, Y, extra):
    x = study_matrix(db, pd.concat([X, extra], axis=1), Y)
    task = "study-adverse"
    tv = db.y(task)
    ii = db.query(task).nct_id.to_numpy(int)
    tr = np.where(Y.severe.notna() & Y.eligible)[0]
    ev = np.where(Y.end.isna())[0]
    log("adverse", len(tr), len(ev), x.shape)
    en = x.enrollment.fillna(0).clip(1).values
    v = Y.severe.values[tr]
    pop = en[tr]
    age = x.year.values[tr]

    def check(p, title):
        if DEV:
            np.save(db.cache / ("adv_" + title + ".npy"), p)
        score(task, tv, p[ii], title)

    y = np.arcsinh(18 * v / (pop + 2)).clip(0, 5)
    recency = np.exp(np.clip((age - db.cut.year) * 0.093, -1.7, 0))
    w = recency * (np.minimum(pop, 3000) / 100) ** 0.24
    w /= w.mean()

    def count(lograte):
        return (np.sinh(lograte) / 18 * (en + 2)).clip(0)

    def forecast(label, loss, d, n, lr, wt, seed):
        return cat(
            x.iloc[tr],
            label,
            x,
            False,
            n=n,
            d=d,
            lr=lr,
            loss=loss,
            l2=5,
            w=wt,
            gpu=True,
            seed=seed,
            imp=seed == 0,
            border_count=96,
        )

    # Work in rates, not counts. Use two variance-stabilising transforms,
    # damp sensitivity to the largest database studies and invert at the end.
    y2 = np.sqrt((v / (pop + 2)).clip(0, 1.8))
    ps = []
    for i, (d, n) in enumerate([(6, 730), (7, 540)]):
        ps.append(count(forecast(y, "MAE", d, n, 0.058, w if i == 0 else recency, i + 1)))
    for j in range(3):
        p = forecast(y2, "MAE", [6, 6, 7][j], [700, 740, 585][j], 0.064, [w, recency, w**0.65][j], 12 + j)
        ps.append(p.clip(0) ** 2 * (en + 2))
    catp = np.mean(ps, 0)
    check(catp, "mean")
    foundation = []
    for i, seed in enumerate([0, 29, 26]):
        rng = np.random.default_rng(SEED + seed)
        logw = np.log(w) + rng.gumbel(size=len(w))
        sel = logw.argsort()[-(18500 if not i else 20000) :]
        if not i:
            pf = count(pf_study(x, tr[sel], ev, y[sel], True, seed=3, n=8))
        else:
            rate = pf_study(x, tr[sel], ev, y2[sel], True, seed=16 if i == 1 else 13, n=7)
            pf = rate.clip(0) ** 2 * (en + 2)
        foundation.append(pf)
        check(pf, "pfn" + str(i))
    pf = np.mean(foundation, 0)
    pred = (0.41 * catp + 0.59 * pf) * 1.045
    # Very large observational cohorts usually do not track safety events
    # in the same way as trials; scale down extreme extrapolations.
    pred *= np.where((en > 100000) & (x.number_of_arms.isna()), 0.12, 1.0)
    db.emit(task, np.round(pred[ii]))


def main():
    db = Data("trial")
    X, Y, docs, rels = get_all(db)
    vec = vectors(db, docs)
    extra = encodings(db, X, Y, docs, rels, vec)
    del vec, docs
    gc.collect()
    sites = Site(db, rels["facility"], hazard(db, X, Y))
    outcomes(db, X, Y, extra, sites)
    adverse(db, X, Y, extra)


if __name__ == "__main__":
    main()
