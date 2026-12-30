"""Study-level features, clinical history targets and sparse text features."""
from common import *
import pyarrow as pa
import pyarrow.compute as pc
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize
from sklearn.model_selection import KFold
B = Bench('trial')
ID = 'nct_id'


def endpoints():
    # Separate any significant primary hypothesis from the much stricter
    # definition used for the site task (ALL primary p-values below .05).
    a = B.read('outcome_analyses', ['outcome_id', ID, 'p_value_modifier', 'p_value', 'date'], 'date')
    o = B.read('outcomes', ['id', 'outcome_type', 'date'], 'date')
    ok = a.outcome_id.isin(o.loc[o.outcome_type == 'Primary', 'id']) & a.p_value.between(0,
        1) & a.p_value_modifier.ne('>')
    a = a[ok].groupby(ID).agg(date=('date', 'max'), best=('p_value', 'min'), worst=('p_value', 'max'),
        tests=('p_value', 'size'))
    a['any'] = (a.best <= .05) * 1.
    a['all'] = (a.worst < .05) * 1.
    r = B.read('reported_event_totals', timecol='date')
    r = r[r.event_type.isin(['serious', 'deaths'])]
    r['deaths'] = r.subjects_affected * (r.event_type == 'deaths')
    s = r.groupby(ID).agg(date=('date', 'max'), affected=('subjects_affected', 'sum'), deaths=('deaths', 'sum'),
        reported=('subjects_affected', 'count'))
    s = s[s.reported > 0]
    end = pd.concat([s.date, a.date], axis=1).min(axis=1)
    return a, s, end


def studydata():
    stud = B.read('studies', timecol='start_date').set_index(ID).sort_index()
    design = B.read('designs', timecol='date').set_index(ID).drop(columns=['date', 'id'])
    elig = B.read('eligibilities', timecol='date').set_index(ID).drop(columns=['date', 'id'])
    st = stud.join(design).join(elig)
    f = {}
    for k in ['number_of_arms', 'number_of_groups', 'enrollment']:
        f[k] = st[k]
    for k in ['phase', 'study_type', 'enrollment_type', 'source_class', 'has_dmc', 'is_fda_regulated_drug',
        'is_fda_regulated_device', 'is_unapproved_device', 'plan_to_share_ipd', 'is_ppsd', 'is_us_export',
        'gender', 'healthy_volunteers', 'sampling_method', 'adult', 'child', 'older_adult', 'allocation',
        'intervention_model', 'primary_purpose', 'time_perspective', 'masking', 'subject_masked',
        'caregiver_masked', 'investigator_masked', 'outcomes_assessor_masked', 'observational_model']:
        f[k] = pd.factorize(st[k], sort=True)[0]
        if st[k].nunique() > 2:
            for i, lev in enumerate(st[k].value_counts().index[:10]):
                f[k + str(i)] = (st[k] == lev)
    f['industry'] = st.source_class.eq('INDUSTRY')
    f['ph3'] = st.phase.eq('Phase 3')
    f['ph234'] = st.phase.map({'Early Phase 1': .5, 'Phase 1': 1, 'Phase 1/Phase 2': 1.5, 'Phase 2': 2,
        'Phase 2/Phase 3': 2.5, 'Phase 3': 3, 'Phase 4': 4})
    for k in ['minimum_age', 'maximum_age']:
        age = st[k].str.extract(r'(\d+\.?\d*)\s*(\w+)?')
        f[k] = age[0].astype(float) * age[1].str.lower().str[:1].map({'y': 1, 'm': 1 / 12, 'w': 1 / 52,
            'd': 1 / 365, 'h': 1 / 8760})
    f['agerange'] = f['maximum_age'].fillna(90) - f['minimum_age'].fillna(0)
    s = st.start_date
    f['start'] = s.dt.year + (s.dt.month - 1) / 12
    f['month'] = s.dt.month
    f['endmonth'] = s.dt.is_month_end
    f['day'] = s.dt.day
    f['perarm'] = st.enrollment / st.number_of_arms.replace(0, np.nan)
    f['even'] = st.enrollment % 2
    for k in [10, 100]:
        f['round' + str(k)] = st.enrollment % k == 0
    f['enr_arms'] = (st.enrollment % st.number_of_arms.replace(0, np.nan)) == 0
    for k in ('acronym', 'target_duration', 'brief_title', 'official_title', 'brief_summaries',
        'detailed_descriptions', 'criteria', 'source', 'baseline_population', 'masking_description',
        'population', 'intervention_model_description', 'baseline_type_units_analyzed'):
        f['len_' + k] = st[k].str.len().fillna(0)
    f['sourceN'] = st.source.map(st.source.value_counts())
    f['sourceSize'] = st.enrollment.groupby(st.source).transform('median')
    f['sourceRel'] = st.enrollment / (f['sourceSize'] + 1)
    docs = {}
    for k in ['conditions', 'interventions', 'sponsors']:
        fk = k[:-1] + '_id'
        val = 'name' if k == 'sponsors' else 'mesh_term'
        e = B.read(k + '_studies', timecol='date')
        j = B.read(k).set_index(fk)
        e['word'] = e[fk].map(j[val]).fillna('')
        if k == 'sponsors':
            e['agency'] = e[fk].map(j.agency_class)
            e['ind'] = e.agency == 'INDUSTRY'
            e['nih'] = e.agency == 'NIH'
            f['indSponsor'] = e.groupby(ID).ind.sum()
            f['nihSponsor'] = e.groupby(ID).nih.sum()
            f['agencies'] = e.groupby(ID).agency.nunique()
        e['freq'] = e[fk].map(e[fk].value_counts())
        e['enr'] = e[ID].map(st.enrollment)
        e['groupSize'] = e.groupby(fk).enr.transform('median')
        g = e.groupby(ID)
        f[k + 'N'] = g.size()
        f[k + 'Freq'] = g.freq.max()
        f[k + 'MinFreq'] = g.freq.min()
        f[k + 'Size'] = g.groupSize.mean()
        f[k + 'Rel'] = st.enrollment / (1 + f[k + 'Size'])
        docs[k] = g.word.agg(' ; '.join).reindex(st.index).fillna('')
    log('trial relationships')
    sites = B.read('facilities_studies', timecol='date').dropna(subset='facility_id')
    fac = B.read('facilities').set_index('facility_id')
    deg = sites.facility_id.value_counts()
    sites['deg'] = sites.facility_id.map(deg)
    sites['new'] = (sites.deg == 1)
    sites['country'] = sites.facility_id.map(fac.country)
    sites['usa'] = (sites.country == 'United States')
    sites['us_uk'] = sites.country.isin(['United States', 'United Kingdom', 'Canada', 'Australia'])
    sites['asia'] = sites.country.isin(['China', 'Korea, Republic of', 'Japan', 'India', 'Taiwan'])
    sites['ctsize'] = sites.groupby([ID, 'country']).facility_id.transform('size')
    sites['common'] = sites.facility_id.map(fac.name.str.lower().str.contains('research site|investigational site|study site|investigational center|investigative site|^site |investigator site|pharma|investigator location|clinical trial site', na=False))
    g = sites.groupby(ID)
    f['nsites'] = g.size()
    f['nloc'] = g.facility_id.nunique()
    f['ncountry'] = g.country.nunique()
    for k in ['deg', 'new', 'usa', 'asia', 'common', 'us_uk']:
        f[k] = g[k].mean()
    f['maxdeg'] = g.deg.max()
    f['mindeg'] = g.deg.min()
    f['nUS'] = g.usa.sum()
    f['maxCountry'] = g.ctsize.max()
    f['nUSsite'] = g.usa.sum() / f['nloc']
    f['persite'] = st.enrollment / f['nsites']
    f['per_country'] = st.enrollment / f['ncountry'].replace(0, np.nan)
    f['persitearm'] = f['persite'] / st.number_of_arms.replace(0, np.nan)
    f['site_conc'] = f['nloc'] / f['nsites']
    f['sitecountry'] = f['nsites'] / f['ncountry'].replace(0, np.nan)
    f['maxcountryshare'] = f['maxCountry'] / f['nsites']
    ti = st.brief_title.fillna('') + ' ' + st.official_title.fillna('')
    txt = ti + ' ' + docs['conditions'] + ' ' + docs['interventions']
    text = pa.array(txt.str.lower())
    # Some coarse clinical indications; support pooling across rare strings.
    flags = {
    'cancer': 'cancer|oncol|carcin|neoplas|blastoma|oma\\b|tumor|tumour|sarcoma|leukemia|myelo|lymphom|melanoma|malignan|gliom|ha?ematolog|chemotherap|radiotherap',
    'highrisk': 'metasta|advanced|recurrent|progressi|relaps|refractory|unresectable|salvage|resistant|stage i?i?i?v|palliative|stage [34]',
    'early': 'early stage|stage i\\b|first.line|adjuvant|localized|resected|remission',
    'blood': 'myelom|myeloid|leuka?emia|lymphoma|lymphocyte|bone marrow|stem.cell|ha?ematopoiet|myelodysplas',
    'lungca': 'lung cancer|lung neoplasm|mesothelioma|nsclc|small.cell lung',
    'prostate': 'prostat', 'brainca': 'glioblastoma|brain (neoplasm|tumor)|glioma', 'breast': 'breast',
    'immuno': 'umab|imab|checkpoint|immunotherap|immunoglob',
    'chemo': 'chemotherap|platin|taxel|radiation|radiotherap|rubicin|prednisone|gemcitabine|irinotecan|oxaliplatin|cyclophosphamide',
    'combo': 'combination|combined|plus |with or without|\\+',
    'surg': 'surgery|surgical|operative|resect|replacement|bypass|operation|implant|fracture|trauma|orthop|arthroplasty|anesth|repair',
    'device': 'device|implant|stent|system for|replacement|prosthe|stimulator|endoscop',
    'eye': 'ophthalm|ocular|eye |cataract|glaucoma|macular|retina|vision|cornea',
    'prevention': 'prevent|pre-exposure|prophyl|education|screening',
    'resp': 'pulmo|bronchi|copd|asthma|respiratory|airway|lung |pneumon|fibrosis',
    'heart': 'ischa?emi|coronary|cardia|cardio|myocardi|vascular|artery|arterial|heart|valve|aort|atrial|ventricular|infarct|angina|fibrillation|infarction|thrombo|stroke|embolism|cholesterol|atheroscler',
    'heartfail': 'heart failure|cardiac arrest|ventricular dysfunction|resuscita|cardiomyopathy|defibrillat|heart valve|out.of.hospital|cardiogenic shock',
    'renal': 'renal|kidney|dialys|nephro|liver|cirrho|hepatic|hepatocellular|transplant',
    'icu': 'critical|acute|hospitali|sepsis|septic|intensive care|injury|emergency|ventilation|hospitalized|acute respiratory|mortality|life support|trauma|severe|failure|hospitalised|exacerbation|hospital admission',
    'death': 'death|mortality|end.stage|resuscitation|hospitali[sz]ation|survival|palliative|hospice|nursing home|decompensat',
    'transplant': 'transplant|graft|donor|hemodialysis',
    'endo': 'metabolic|diabet|glucose|glucagon|insulin|hypertens|obes|weight|glycemi|lipid|cholesterol',
    'immune': 'arthritis|lupus|autoimmune|crohn|colitis|multiple sclerosis|inflammat|spondyli|psoriasis|rheumat',
    'allergy': 'allerg|atopic|dermat|acne|rhinitis|psoria|eczema|skin|urticaria|hair|pruritus',
    'heavy': 'hiv|hepatitis|infection|infected|immunodeficiency|tuberculosis|antiviral|influenza|viral|syndrome|pneumonia',
    'vacc': 'vaccin|immunization|immunogenicity|immunisation|antibod|booster',
    'healthy': 'healthy|normal subjects|normal volunteers|bioavailability|bioequivalence|pharmacokinet|healthy volunteers|exercise|athlete|cosmetic|dental|tooth|nutrition|nicotine',
    'virus': 'sars|covid|coronavirus',
    'psych': 'behavio|therapy for|social|cognitive|education|depress|anxiety|mental|psych|schizoph|opioid|alcohol|abuse|disorder|tobacco|smoking|substance|stress',
    'neuro': 'neuro|brain|epilep|seizure|alzheimer|parkinson|dementia|sclerosis',
    'pain': 'pain|migraine|sleep|headache|insomnia|analges|nausea',
    'kid': 'child|pa?ediatric|adolescent|infant|neonat|newborn|birth|preterm|maternal|pregnan|prematur|obstetric',
    'old': 'elderly|older|frail|aged|geriatric|aging|dementia|nursing|medicare',
    'lt': 'long.term|extension|open.label phase|registry|continued access|follow.up|observational|maintenance|year|chronic|longitudinal|outcome|natural history|morbidity',
    'study': 'comparison|versus|compare|\\bvs\\b', 'placebo': 'placebo|sham', 'efficacy': 'efficacy|effectiveness',
    'safety': 'safety|tolerability', 'multi': 'multi.?cent|multi.?nation', 'double': 'double.blind|double.masked',
    'open': 'open.label',
        'pilot': 'pilot|feasibility|exploratory|proof.of.concept|escalation|single.arm|dose.finding',
    'treat': 'treat|therapy', 'noninf': 'non.inferior|noninferior|equivalence',
        'single': 'single dose|single.dose|crossover|cross.over|\\bhour',
    'mab': '[a-z]mab\\b|[a-z]nib\\b',
        'behavior': 'effect of|intervention|impact of|evaluate|education|implementation|training|video|exercise|activity|mobile|online|text messag|counseling'}
    for k, reg in flags.items():
        f['key_' + k] = pc.match_substring_regex(text, reg).to_numpy(zero_copy_only=False)
    summ = st.brief_summaries.fillna('')
    extra = pa.array(summ.str.slice(0, 1400).str.lower())
    for k in ['cancer', 'heart', 'death', 'icu', 'highrisk', 'healthy', 'lt', 'noninf', 'vacc', 'old', 'placebo']:
        f['sum_' + k] = pc.match_substring_regex(extra, flags[k]).to_numpy(zero_copy_only=False)
    # Features of baseline population and enrollment descriptions.
    bp = st.baseline_population.fillna('').str.lower()
    for k, reg in {'received': 'receiv|trea|dose|expos', 'itt': 'intent|itt|randomi',
        'excl': 'exclu|missing|drop|discont|not |without|withdraw|fail|remove',
        'evaluable': 'evaluable|analysis|analyzed|analysed|available|complete|included',
        'terminated': 'early|terminate|stop|futil|death|event|die', 'patient': 'patient', 'num': r'[0-9]',
        'full': '^all '}.items():
        f['bp_' + k] = bp.str.contains(reg)
    f['bpMax'] = pd.to_numeric(bp.str.extract(r'\b(\d{2,6})\b', expand=False))
    f['bpRel'] = f['bpMax'] / st.enrollment.clip(lower=1)
    f['numb_title'] = ti.str.count(r'\d')
    f['caps_title'] = ti.str.count(r'[A-Z]') / (ti.str.len() + 1)
    f['critnum'] = st.criteria.str.count(r'[0-9]+')
    f['critbullet'] = st.criteria.str.count('~')
    docs['short'] = ti
    docs['summary'] = summ.str.slice(0, 2100)
    docs['crit'] = st.criteria.fillna('').str.slice(0, 2300)
    docs['base'] = bp
    features = pd.DataFrame(f, index=st.index).astype('float32').replace([np.inf, -np.inf], np.nan)
    document = pd.DataFrame(docs, index=st.index)
    return features, document, st.start_date


def make_base():
    ft, doc, sd = studydata()
    return ft, doc, sd


def text_feats(ft, doc, oa, ae):
    """Supervised projections of free text and MeSH. Cross-fit all projections
    used as inputs to the downstream training algorithm (not for selection).
    Fit vocabularies on historical labeled studies, transform the study table.
    """
    enr = ft.enrollment.reindex(ae.index).clip(lower=1).fillna(100)
    # The registry changed the way it reports deaths; learn both pooled risk
    # and risk of serious adverse events excluding separately reported deaths.
    ae_y = pd.DataFrame(index=ae.index)
    ae_y['rate'] = np.log(((ae.affected + .6) / (enr + 2)).clip(1e-4, 2))
    ae_y['serious'] = np.sqrt(((ae.affected - ae.deaths) / (enr + 1)).clip(0, 1.3))
    ae_y['event'] = np.log1p(ae.affected.clip(0, 2 * enr))
    ao_y = oa[['any', 'all']].copy()
    ao_y['ntests'] = np.log(oa.tests.clip(1, 20))
    # Each target is summarized by penalized regression on TF-IDF and
    # outcomes of similar studies in the training data.
    o = {}
    labeled = ft.index.isin(oa.index.union(ae.index))

    def stack(name, text, targets, ng, al, low, high, max_feats, knn, **args):
        log('vectorize', name)
        vect = TfidfVectorizer(ngram_range=ng, sublinear_tf=True, min_df=low, max_df=high,
            max_features=max_feats, dtype=np.float32, **args)
        vect.fit(text[labeled])
        mat = vect.transform(text)
        del vect
        log('tfidf', name, mat.shape, mat.nnz)
        for tg in targets:
            y = tg.to_numpy(np.float32)
            ids = ft.index.get_indexer(tg.index)
            assert (ids >= 0).all()
            train = mat[ids]
            unseen = np.ones(len(ft), dtype=bool)
            unseen[ids] = False
            result = np.zeros((len(ft), y.shape[1]), np.float32)
            for i, j in KFold(n_splits=5, shuffle=True, random_state=42).split(y):
                model = Ridge(alpha=al, solver='lsqr', tol=.002, max_iter=40)
                model.fit(train[i], y[i])
                result[ids[j]] = model.predict(train[j])
            model = Ridge(alpha=al, solver='lsqr', tol=.002, max_iter=40)
            model.fit(train, y)
            result[unseen] = model.predict(mat[unseen])
            for i, c in enumerate(tg):
                o[name + '_' + c] = result[:, i]
            if knn:
                out = np.zeros((len(ft), y.shape[1] + 4), np.float32)
                # Exclude self for historical labeled nodes, for an ordinary
                # leave-one-out nearest-neighbor training feature.
                import torch
                yt = torch.tensor(y)
                m = train.T.tocsr()
                for st in range(0, len(ft), 768):
                    sim = (mat[st:st + 768] @ m).toarray()
                    s = torch.from_numpy(sim)
                    sel = (ids >= st) & (ids < st + len(s))
                    s[ids[sel] - st, np.flatnonzero(sel)] = -1
                    w, k = torch.topk(s, k=36)
                    ww = (w + .005)**3
                    targets_near = yt[k]
                    avg = (ww[:, :, None] * targets_near).sum(1) / ww.sum(1, keepdim=True)
                    vals = torch.cat([avg, w[:, 0:1], w[:, 4:5], w[:, -1:], targets_near[:, 0, 0:1]], dim=1)
                    out[st:st + len(s)] = vals.cpu().numpy()
                for i, c in enumerate(tg):
                    o[name + '_nn_' + c] = out[:, i]
                for i, c in enumerate(['top', 'fifth', 'kth', 'closest']):
                    o[name + '_' + tg.columns[0] + c] = out[:, i - 4]
            log('done', name, tg.columns[0])
    main = doc.short + ' ' + doc.conditions + ' ' + doc.interventions
    stack('desc', main + ' ' + doc.short + ' ' + doc.summary, [ae_y, ao_y], (1, 2), 1.3, 3, .16, 220000, False)
    stack('elig', doc.crit, [ae_y, ao_y], (1, 1), 2., 4, .25, 65000, False)
    stack('title', main, [ae_y, ao_y], (1, 2), 1.6, 2, .05, 110000, True)
    stack('mesh',
        doc.conditions + ' ' + doc.interventions + ' ' + doc.sponsors + ' ' + doc.base.str.slice(0, 400),
        [ae_y, ao_y], (1, 2), 2., 2, .22, 84000, False)
    res = pd.DataFrame(o, index=ft.index)
    return res
