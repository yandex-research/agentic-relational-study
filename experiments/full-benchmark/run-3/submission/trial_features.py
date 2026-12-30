"""Study-start, geographic and trial network features. No outcome-table input to
static_features. Text is from the study and eligibility records in the snapshot.
"""

import numpy as np
import pandas as pd
import polars as pl
from common import log
from groups import keys

# Clinical subpopulations and design / statistical language
CONCEPTS = {
    "cancer": "cancer|oncolog|neoplas|carcin|tumou?r|lymphoma|leukemia|melanoma|sarcoma|myelom|glioma|malignan|blastoma|myeloid",
    "solid": "solid tum|melanoma|adenocarcinoma|sarcoma|pancrea|squamous|renal cell|breast cancer",
    "heme": "hematolog|myel|hodgkin|leuk|lymph|marrow|b.cell|t.cell|anemia|sickle cell",
    "transplant": "transplant|graft|donor|stem cell|engraft",
    "kidney": "kidney|renal|nephro|dialysis|glomerul",
    "liver": "liver|hepat|cirrho",
    "icu": "critical|intensive care|sepsis|septic|ventilat|shock|\\bicu\\b|trauma|life.threatening|pneumonia",
    "severe": "severe|advanced|high.risk|failure|hospitaliz|metasta|recurrent|refractory|progressive|relapse|end.stage|resistant|palliative|fatal|terminal",
    "advanced": "metasta|advanced|stage (iii|iv|3|4)|unresectable|relapse|refractory|inoperable",
    "mild": "mild|early.stage|stage (i|1)\\b|uncomplicated|stable",
    "cardio": "cardi|vascular|coronary|stroke|ischemi|valve|aortic|angiop|infarct|fibrillation|heart|arrhythmi|arteri|venous|thrombo|myocard",
    "intervention": "stent|bypass|device|prosthe|implant|catheter|pacemaker|defibrill|valve",
    "hf": "heart failure|cardiomyopathy|myocardial|ventricular|infarct",
    "resp": "respiratory|bronch|pulmon|asthma|copd|cystic fibrosis|lung",
    "infect": "viral|virus|infect|hiv|hepatitis|pneumonia|malaria|bacter|tuberculosis|sars|covid|herpes",
    "covid": "covid|sars.cov|coronavirus",
    "cog": "alzheimer|dementia|cognitive|cognition|parkinson",
    "neuro": "neuro|brain|schizophren|depress|psych|autism|migraine|epilep|multiple sclerosis|seizure|bipolar|anxiety",
    "pain": "pain|anesth|anaesth|analges|opioid|headache",
    "surg": "surgery|surgical|perioperative|operative|resection|arthro|undergoing",
    "preg": "pregnan|maternal|birth|infant|neonat|newborn|preterm|prematur|obstetric",
    "child": "pediatric|children|childhood|adolescen|paediatr|infant",
    "aged": "elderly|older adult|geriatric|aged|frail|aging",
    "healthy": "healthy|normal volunteer|non.smok|bioequiv|healthy volunteer",
    "prevention": "prevent|prophyl|early detect|screening",
    "vaccine": "vaccin|immuniz|immunis|immunogenic|inoculat",
    "metabolic": "diabet|metabolic|obes|overweight|weight loss|insulin|glucose|cholesterol|hypertension|lipid",
    "autoimmune": "autoimmune|arthrit|sclero|crohn|colitis|lupus|inflammatory|rheumat",
    "derm": "psoria|skin|acne|dermat|alopecia",
    "eyes": "retin|ophthalm|ocular|eye |macular|vision|cataract|glaucoma|visual acuity",
    "dent": "dental|tooth|gingiv|teeth|caries",
    "diet": "nutrition|exercise|physical activity|fitness|weight loss|diet|lifestyle",
    "behavior": "behavior|counsel|training|education|online|digital|social|school|smoking|tobacco|alcohol|wearable|web.based|telephone|caregiver|quality of life|mobile|internet",
    "meds": "chemotherapy|radiation|radiotherapy|immunotherapy|monoclonal|antibody|mab\\b|nib\\b|cytotoxic|anti-pd",
    "imaging": "imaging|magnetic resonance|mri|scan|pet/ct|biomarker|laboratory|genetic|sample|blood draw",
    "pk": "pharmacokinet|pharmacodynam|bioavailab|bioequiv|single.dose|food effect|dose.escalation|first.in.human|maximum tolerated",
    "survival": "survival|mortality|death|morbidity|progression.free|hospitalization|composite|hazard|fatal",
    "sae": "serious adverse|severe adverse|adverse events|adverse reaction",
    "single": "single dose|single visit|one dose|single administration|single ascending|day 1\\b",
    "followup": "extension|follow.up|long.term|open.label|years|safety monitoring|registry|prospective",
    "retro": "retrospective|chart review|claims|medical record|electronic health|post.marketing|surveillance|database",
    "random": "randomi|randomly",
    "blind": "double.blind|quadruple|double.mask|masked",
    "control": "control(led)?|comparator|versus|vs\\.? |compared with|in comparison",
    "placebo": "placebo|sham",
    "safety": "safety|tolerability|toxicity",
    "efficacy": "effica|effectiveness",
    "dose": "dose|dosing|mg |mg/| mg|mcg|injection",
    "pilot": "pilot|exploratory|preliminary|feasibility|proof.of.concept",
    "ni": "non.?inferior|equivalence|comparable|as effective|similar to",
    "stats": "statistical|significant|power|sample size|confidence interval|p.value",
    "confirm": "superior|primary (endpoint|outcome|objective)|confirmatory|pivotal|multi.?cent|international|phase (iii|3)",
    "terminated": "terminat|discontinu|stopped|withdraw|prematurely|early closure|accrual",
    "protocol": "protocol|protocol amendment|dose expansion|substudy|sub.study|cohort",
    "time": "months?|weeks?|years?",
    "study": "patients|subjects|participants",
    "active": "active comparator|active.control|standard (of )?care|active treatment",
    "phase": "phase (ii|iii|2|3)|phase (i|1)[ /](ii|2)",
}


def static_features(d):
    s = d.db("studies", "start_date").sort("nct_id")
    n = len(s)
    assert s["nct_id"].max() == n - 1
    di = d.db("designs", "date").drop("id", "date")
    el = d.db("eligibilities", "date").drop("id", "date")
    s = s.join(di, on="nct_id", how="left").join(el, on="nct_id", how="left").sort("nct_id")
    assert len(s) == n
    docs = []
    maps = {}
    X = {}
    for key in ["conditions", "interventions"]:
        name = key[:-1] + "_id"
        e = (
            d.db(key + "_studies", "date", ["nct_id", name])
            .drop_nulls()
            .join(d.db(key), on=name, how="left")
        )
        maps[key] = e[["nct_id", name]].to_pandas()
        e = e.with_columns(pl.len().over(name).alias("freq"))
        a = e.group_by("nct_id").agg(
            pl.len().alias(key + "_n"),
            pl.col("mesh_term").sort().str.join(" ; ").alias(key),
            *[getattr(pl.col("freq"), k)().alias(key + k) for k in ("mean", "max", "min")],
        )
        s = s.join(a, on="nct_id", how="left").sort("nct_id")
        lab = e.to_pandas()
        X[key + "_id"] = lab.groupby("nct_id")[name].min().reindex(np.arange(n)).to_numpy()
    log("direct records", s.shape)
    t = (
        s.select(
            [
                "nct_id",
                "start_date",
                "enrollment",
                "source",
                "number_of_arms",
                "number_of_groups",
                "study_type",
                "source_class",
                "phase",
            ]
        )
        .to_pandas()
        .set_index("nct_id")
    )
    t["start"] = t.start_date.dt.year + (t.start_date.dt.dayofyear - 1) / 365.25
    X.update(
        start=t.start.values,
        year=t.start_date.dt.year.values,
        month=t.start_date.dt.month.values,
        day=t.start_date.dt.day.values,
    )
    X["precision"] = (t.start_date.dt.day == 1).values
    X["eom"] = t.start_date.dt.is_month_end.values
    for k in [
        "enrollment",
        "number_of_arms",
        "number_of_groups",
        "conditions_n",
        "interventions_n",
        "conditionsmin",
        "conditionsmean",
        "conditionsmax",
        "interventionsmin",
        "interventionsmean",
        "interventionsmax",
    ]:
        X[k] = s[k].to_numpy()
    N = t.enrollment.fillna(0).to_numpy()
    arm = t.number_of_arms.fillna(1).clip(lower=1).to_numpy()
    X["per_arm"] = N / arm
    X["remainder"] = N % arm
    for r in [2, 3, 5, 10, 25, 50, 100]:
        X["mod" + str(r)] = N % r
    X["round"] = np.minimum(N % 100, 100 - N % 100)
    X["logn"] = np.log1p(N)
    X["industry"] = (t.source_class == "INDUSTRY").values
    X["observational"] = t.study_type.str.startswith("Observ").to_numpy()
    for k in [
        "study_type",
        "phase",
        "enrollment_type",
        "source",
        "has_dmc",
        "is_fda_regulated_drug",
        "is_fda_regulated_device",
        "is_unapproved_device",
        "is_us_export",
        "source_class",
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
        "sampling_method",
        "gender",
        "healthy_volunteers",
        "adult",
        "child",
        "older_adult",
    ]:
        c = s[k].to_numpy()
        v = keys(c)
        X[k] = v
        X[k + "_missing"] = s[k].is_null().to_numpy()
        if k in ["source", "phase", "intervention_model", "masking", "primary_purpose"]:
            X[k + "_freq"] = np.bincount(v)[v]
        if k in ["phase", "intervention_model", "primary_purpose", "allocation", "masking"]:
            for i, val in enumerate(np.unique(v)):
                X[k + "_is" + str(i)] = v == val
    for k in ["minimum_age", "maximum_age"]:
        age = s[k].str.extract("([0-9.]+)").cast(pl.Float32, strict=False).to_numpy()
        for unit, r in [("Month", 12), ("Week", 52), ("Day", 365), ("Hour", 8760)]:
            mask = s[k].str.contains(unit).fill_null(False).to_numpy()
            age = np.where(mask, age / r, age)
        X[k] = age
    for k in [
        "brief_title",
        "official_title",
        "acronym",
        "source",
        "baseline_population",
        "brief_summaries",
        "detailed_descriptions",
        "masking_description",
        "intervention_model_description",
        "population",
        "criteria",
        "gender_description",
        "conditions",
        "interventions",
        "target_duration",
    ]:
        v = s[k].fill_null("")
        X[k + "_len"] = v.str.len_chars().to_numpy()
        if k in [
            "brief_title",
            "official_title",
            "baseline_population",
            "brief_summaries",
            "detailed_descriptions",
            "criteria",
        ]:
            X[k + "_digits"] = v.str.count_matches(r"\d+").to_numpy()
            X[k + "_words"] = v.str.count_matches(" ").to_numpy()
            X[k + "_caps"] = v.str.count_matches("[A-Z]").to_numpy()
            X[k + "_lines"] = v.str.count_matches("~").to_numpy()
    # sample size and follow-up cues: number ever randomized vs reported enrollment
    textcols = [
        "brief_title",
        "official_title",
        "conditions",
        "interventions",
        "brief_summaries",
        "baseline_population",
        "detailed_descriptions",
        "criteria",
    ]

    def text(cols):
        return pl.concat_str(
            [pl.col(c).fill_null("") for c in cols], separator=" "
        ).str.to_lowercase()

    pat = r"(\d{2,6}) (?:evaluable |adult |healthy |eligible |randomized )?(?:patients?|subjects?|participants?|individuals?|volunteers?|people|men |women |children|adults?)"
    script = s.select(
        text(["brief_summaries", "detailed_descriptions", "baseline_population"])
        .str.replace_all(",", "")
        .alias("v")
    )["v"]
    plan = script.str.extract(pat, 1).cast(pl.Float32).to_numpy()
    X["planned"] = plan
    X["filled"] = (N + 1) / (plan + 1)
    X["shortfall"] = plan - N
    X["plan_exact"] = N == plan
    for unit in ["month", "week", "year", "day"]:
        X["nb" + unit] = script.str.extract(r"(\d{1,2})[ -]" + unit, 1).cast(pl.Float32).to_numpy()
    core = s.select(text(textcols[:4]).alias("text"))
    summary = s.select(text(textcols[:6]).alias("text"))
    for label, frame in [("main", core), ("doc", summary)]:
        out = frame.select(
            [pl.col("text").str.contains(pattern).alias(k) for k, pattern in CONCEPTS.items()]
        )
        for c in out.columns:
            X[label + c] = out[c].to_numpy()
    # texts for symptom and drug similarity
    docs = (
        s.select(
            [
                "brief_title",
                "official_title",
                "conditions",
                "interventions",
                "brief_summaries",
                "baseline_population",
                "source",
                "criteria",
                "detailed_descriptions",
            ]
        )
        .fill_null("")
        .to_pandas()
    )
    X = pd.DataFrame(X, dtype="float32")
    log("text", X.shape)
    # sponsors
    sp = d.db("sponsors_studies", "date", ["nct_id", "sponsor_id", "lead_or_collaborator"]).join(
        d.db("sponsors"), on="sponsor_id", how="left"
    )
    maps["sponsors"] = sp[["nct_id", "sponsor_id"]].drop_nulls().to_pandas()
    sp = (
        sp.with_columns(pl.len().over("sponsor_id").alias("nf"))
        .group_by("nct_id")
        .agg(
            pl.len().alias("nsponsor"),
            pl.col("nf").max().alias("max_spon"),
            pl.col("nf").min().alias("min_spon"),
            pl.col("nf").mean().alias("avg_spon"),
            (pl.col("agency_class") == "INDUSTRY").sum().alias("nind"),
            (pl.col("agency_class") == "NIH").sum().alias("nnih"),
        )
    )
    X = X.join(sp.to_pandas().set_index("nct_id"))
    # geography, site organization and country coverage
    f = d.db("facilities_studies", "date", ["nct_id", "facility_id"]).drop_nulls()
    maps["facilities"] = f.to_pandas()
    fac = d.db("facilities")
    f = f.join(fac, on="facility_id", how="left").with_columns(
        pl.len().over("facility_id").alias("freq"),
        pl.len().over("country").alias("nc"),
        pl.col("country").fill_null("NA"),
    )
    country = pl.col("country")
    site = pl.col("name").fill_null("").str.to_lowercase()
    ag = f.group_by("nct_id").agg(
        pl.len().alias("nfac"),
        pl.col("facility_id").n_unique().alias("nfac_dist"),
        pl.col("country").n_unique().alias("ncountries"),
        pl.col("state").n_unique().alias("nstates"),
        pl.col("city").n_unique().alias("ncities"),
        pl.col("city").is_null().mean().alias("city_mis"),
        pl.col("name").is_null().mean().alias("fac_mis"),
        pl.col("name").str.len_chars().mean().alias("site_len"),
        pl.col("freq").mean().alias("site_freq"),
        pl.col("freq").min().alias("site_min"),
        pl.col("freq").max().alias("site_max"),
        pl.col("nc").mean().alias("country_freq"),
        (country == "United States").mean().alias("us"),
        (country == "United States").sum().alias("usnum"),
        (country == "China").mean().alias("china"),
        (country == "Japan").mean().alias("japan"),
        country.is_in(
            ["Japan", "Korea, Republic of", "China", "India", "Taiwan", "Singapore", "Thailand"]
        )
        .mean()
        .alias("asia"),
        country.is_in(
            [
                "France",
                "Germany",
                "United Kingdom",
                "Italy",
                "Spain",
                "Netherlands",
                "Sweden",
                "Belgium",
            ]
        )
        .mean()
        .alias("europe"),
        site.str.contains("cancer|oncolog|tumor|tumour|hematol").mean().alias("cancersite"),
        site.str.contains("hospital|medical|clinic").mean().alias("hospital"),
        site.str.contains("univ|college|institut|academ").mean().alias("academic"),
        site.str.contains("site|research|investigat").mean().alias("generic"),
    )
    X = X.join(ag.to_pandas().set_index("nct_id"))
    X["per_fac"] = X.enrollment / X.nfac
    X["per_country"] = X.enrollment / X.ncountries
    X["per_city"] = X.enrollment / X.ncities
    X["site_div"] = X.nfac_dist / X.nfac
    X["armfac"] = X.per_arm / X.nfac
    X = X.astype("float32")
    log("study features", X.shape)
    return X, docs, t, maps


def trial_outcomes(d):
    oa = d.db(
        "outcome_analyses", "date", ["nct_id", "outcome_id", "p_value", "p_value_modifier", "date"]
    )
    o = d.db("outcomes", "date", ["id", "nct_id", "outcome_type", "date"])
    r = d.db("reported_event_totals", "date", ["nct_id", "event_type", "date", "subjects_affected"])
    finish = (
        pl.concat(
            [
                tbl.select("nct_id", "date")
                for tbl in [oa, o, r, d.db("drop_withdrawals", "date", ["nct_id", "date"])]
            ]
        )
        .group_by("nct_id")
        .agg(pl.col("date").min().alias("end"))
        .to_pandas()
        .set_index("nct_id")
        .end
    )
    a = oa.filter(
        (pl.col("p_value_modifier").fill_null("") != ">") & pl.col("p_value").is_between(0, 1)
    ).join(
        o.filter(pl.col("outcome_type") == "Primary").select("id"),
        left_on="outcome_id",
        right_on="id",
        how="inner",
    )
    res = (
        a.group_by("nct_id")
        .agg(
            (pl.col("p_value").min() <= 0.05).alias("any"),
            (pl.col("p_value").max() < 0.05).alias("all"),
            pl.len().alias("n_p"),
            pl.col("date").max().alias("end"),
        )
        .sort("nct_id")
        .to_pandas()
        .set_index("nct_id")
    )
    return finish, res


def load(d):
    return static_features(d) + trial_outcomes(d)
