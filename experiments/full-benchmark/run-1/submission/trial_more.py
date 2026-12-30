"""Additional evidence on drug classes and previous related studies."""
from trial_data import *


def graph_features(ft, doc, oa, ae):
    # Similar trials based on shared research centers or controlled vocabulary.
    # The kernel is computed against historical trials with known results only.
    # Exclusively out-of-sample, including when a training row is the target.
    f = {}
    for name in ['facilities', 'interventions', 'conditions', 'sponsors']:
        col = 'facility_id' if name == 'facilities' else name[:-1] + '_id'
        e = B.read(name + '_studies', [ID, col, 'date'], 'date').dropna().drop_duplicates([ID, col])
        x = sparse.csr_matrix((np.ones(len(e), np.float32),
            (ft.index.get_indexer(e[ID]), e[col].to_numpy(dtype=int))), shape=(len(ft), int(e[col].max()) + 1))
        # Suppress extremely high-degree hubs in the overlap kernel.
        freq = np.asarray(x.sum(0))[0]
        x.data *= 1 / np.maximum(1, freq[x.indices] / 100)**.32
        x = normalize(x, norm='l2')
        for tg in [oa, ae]:
            if tg is ae and name in ('facilities', 'sponsors'):
                continue
            p = name[:3] + ('_o' if tg is oa else '_e')
            ids = ft.index.get_indexer(tg.index)
            if tg is oa:
                target = {'any': oa['any'], 'all': oa['all'], 'tests': np.log1p(oa.tests), 'early': oa.date.dt.year}
            else:
                enr = ft.enrollment.reindex(ae.index).clip(lower=1).fillna(100.)
                target = {'rate': np.log(((ae.affected + .6) / (enr + 2)).clip(1e-4, 2)),
                    'risk': np.sqrt((ae.affected / (enr + 1)).clip(0, 2))}
            for k in ['max', 'sum', 'n', *list(target)]:
                f[p + k] = np.full(len(ft), np.nan, np.float32)
            ys = np.stack([v.values for v in target.values()], axis=-1).astype('float32')
            # Chunk both query-independent feature generation and average pooling
            # to avoid materializing a dense study graph.
            tx = x[ids].T.tocsr()
            for a in range(0, len(ft), 3000):
                sl = slice(a, a + 3000)
                sim = (x[sl] @ tx).tocsr()
                r = np.repeat(np.arange(sim.shape[0]), np.diff(sim.indptr))
                sim.data[ids[sim.indices] == r + a] = 0
                sim.eliminate_zeros()
                top = np.zeros(sim.shape[0], np.float32)
                np.maximum.at(top, np.repeat(np.arange(sim.shape[0]), np.diff(sim.indptr)), sim.data)
                f[p + 'max'][sl] = top
                f[p + 'n'][sl] = np.diff(sim.indptr)
                sim.data**=2
                w = np.asarray(sim.sum(axis=1)).ravel()
                f[p + 'sum'][sl] = w
                pred = sim @ ys
                pred[w == 0] = np.nan
                for i, k in enumerate(target):
                    f[p + k][sl] = pred[:, i] / w.clip(1e-8)
            log('graph', p)
    res = pd.DataFrame(f, index=ft.index)
    return res


def clinical(ft, doc):
    # Study planning, therapy class, design and analysis indicators.
    ts = doc.short + ' ' + doc.conditions + ' ' + doc.interventions
    text = pa.array(ts.str.lower())
    keywords = {
      'endpoint': 'progression.free|overall survival|survival|mortality|efficacy in preventing|invasive disease|time to |cardiovascular event|hospitali[sz]ation',
      'pivotal': 'phase (iii|3)|pivotal|registrational|confirmatory|superiority',
      'cmp': 'active.control|standard (therapy|of care|treatment)|usual care|head.to.head|conventional|controlled trial|comparator',
      'drug': 'capsule|tablets|infusion|fixed.dose|gel |mg |inject|intraven|subcutaneous|oral |solution|suspension|dose.rang|ointment',
      'lab': 'glycaemi|glycemi|a1c|hba|glucos|tension|hypertens|blood pressure|cholesterol|hyperlip|body weight|weight loss|lipid|ldl|filtration rate|urinary|triglyceride|intraocular pressure|forced expiratory',
      'skin': 'allerg|atopic|dermat|acne|rhinitis|psoria|eczema|skin|urticaria|hair|pruritus|keratosis|alopecia',
      'treatable': 'arthritis|spondyli|asthma|rhinitis|osteoporosis|constipation|insomnia|migraine|pain|overactive bladder|erectile|ulcerative colitis|menopaus|dry eye|glaucoma|incontinence|contracept',
      'msk': 'osteoarth|low back|rheumat|disease.modify|coagula|inflammat|crohn|interleukin|lupus|multiple sclerosis|anti.tnf',
      'immuno': 'umab|imab|izumab|cept |kinase|[a-z]nib\\b|interferon',
      'onco': 'checkpoint|nivolumab|pembrolizumab|bevacizumab|atezolizumab|ipilimumab|cetuximab|rituximab|trastuzumab|paclitaxel|erlotinib|irinotecan|oxaliplatin|cisplatin|radiation|docetaxel|gemcitabine|androgen|melanoma',
      'oncb': 'multiple myeloma|lymphoma|leukemia|chronic lymphocytic|car.t |stem cell|non.hodgkin|multiple sclerosis|prostate|breast cancer',
      'psych': 'major depress|schizoph|bipolar|anxiety|autism|psychiatric|post.traumatic|stress disorder|alzheimer|dementia|alcohol|addiction|substance|dependency|insomnia',
      'infect': 'hiv|viral load|influenza|hepatitis|infect|antibiotic|antiviral|virus|respiratory tract|pneumon|rhino|pneumo|covid|sars',
      'pd': 'pharmacodynami|pharmacokinet|healthy|volunteers|drug.drug|drug interaction|dose.response|food effect|dose.ranging|kinetic|single.dose',
      'wear': 'wear|orthodont|lens|device|contact lenses|vision|cataract|wound|dental|tooth',
      'imm': 'immuniz|immunis|vaccin|immunogen|antibody|antibodies|immunologic|sero|measles|booster',
      'support': 'rehabilitation|exercise|fitness|exercise|physical activity|educational|smok|training|weight management|intervention|lifestyle|behavior|outreach|smoking|diet|online|implementation|internet|mobile|community|caregiver|telehealth|management|program',
      'labtest': 'diagnos|screening|positron|scanning|imaging|levels|test of|sensitivity|magnetic resonance|assay|observational|ultrasound',
      'other': 'questionnaire|symptom|function|fatigue|quality of life|depression|adherence|stress|dysfunction|anxiety|pain|score',
      'prior': 'pre.treated|previously|prior therapy|relapse|despite|inadequate|insufficient|uncontrolled|poorly.controlled|failed|response to',
      'stage': 'advanced|metastatic|stage iv|first.line|second.line|refractory|combination therapy|adjuvant',
      'pre': 'randomized|randomised|controlled|placebo|masked|parallel',
      'eu': 'china|chinese|japan|asian|korea|indian|canada|british|latin|brazil|mexic|european|usa|united states',
      'care': 'population.based|insurance|cohort|medical record|real.world|surveillance|longitudinal|registry|retrospective|post.market',
      'preg': 'pregnan|prematur|infant|neonat|newborn|birth|pa?ediatric|maternal|gestation',
      'chronic': 'chronic|vascular|coronary|ischemic|pulmonary|renal|obstructive|severe|heart |atrial|artery|diabetes mellitus|transplant|stent|defibrillator|implantation',
      'mort': 'decompensat|heart failure|resuscita|cardiac arrest|critical|septic|intensive care|sepsis|acute kidney|ventilat|shock|end.stage|cirrho|stroke|mortality|hospitali[sz]ation'}
    f = {}
    for k, v in keywords.items():
        f['term_' + k] = pc.match_substring_regex(text, v).to_numpy(zero_copy_only=False)
    brief = B.read('studies', ['start_date', ID, 'detailed_descriptions'],
        'start_date').set_index(ID).detailed_descriptions.fillna('').str.slice(0, 4500)
    summ = (doc.summary + ' ' + doc.base + ' ' + brief.reindex(doc.index).fillna('')).str.lower()
    extended = pa.array(summ)
    for k, v in {
      'stopped': 'terminat|discontinu|prematur|suspend|withdraw|halted|stopped|futil|ended early|stopping|slow recruit|slow accrual|lack of efficacy|failure to enroll',
      'power': 'power(ed)? to|power of|sample size|calculate|randomi[sz]ation ratio|anticipated|plan(ned)? to enroll|statistical power|type i error|significance level',
      'aim': 'primary endpoint|primary objective|primary outcome|efficacy|superior|primary end point|primary measure',
      'result': 'statistically significant|significant improvement|statistical significance|results (of|show|were)|effective in|demonstrated|shown to|superiority',
      'prior': 'placebo group|previous studies|previous trials|prior studies|phase 2|preliminary|phase ii|promising',
      'neg': 'not meet|no difference|no significant|inferior|unsuccess|no effect|did not|failed to|inadequate|ineffective|negative',
      'hyp': 'hypothesi|assume|pilot|post.hoc|post hoc|subgroup|exploratory',
      'primary': 'coprimary|co.primary|primary (endpoints|outcomes|end points)|primary efficacy variables|several|multiple comparison|multiplicity',
      'long': 'year|long.term|maintenanc|extension|to (death|progression)|survival|open.label|month|progress|worsening',
      'noninf': 'equivalent|non.inferior|noninferior|non inferiority|equivalence',
      'secondary': 'secondary (objective|outcome|endpoint)|confidence interval|cohort|clinical benefit|analysis set|analy[sz]ed',
      'highrisk': 'death|hospitaliz|hospitalis|intensive care|mortality|life.threatening|serious adverse|survival|transplant|cardiovascular event|severe|failure|frail|elderly'}.items():
        f['extra_' + k] = pc.match_substring_regex(extended, v).to_numpy(zero_copy_only=False)
    # Number of subjects proposed in study planning text relative to enrollment.
    planned = summ.str.extract(r'(?:enroll|recruit|sample size|target|randomi[sz]e|a total of|will include|includ(?:es|ing))[^0-9]{0,20}(\d[\d,]{1,6})', expand=False).str.replace(',', '', regex=False)
    planned = pd.to_numeric(planned, errors='coerce')
    f['planned'] = planned
    f['achieved'] = ft.enrollment / planned.clip(1)
    f['onPlan'] = abs(ft.enrollment - planned) < 1
    f['reduction'] = planned - ft.enrollment
    # Approximate stated follow-up in months
    for k, scale in [('month', 1.), ('week', .23), ('year', 12.), ('day', .033)]:
        ss = summ.str.extract(r'\b(\d{1,3})[ -]?' + k + 's?\\b', expand=False)
        f['FU_' + k] = pd.to_numeric(ss, errors='coerce') * scale
    f['armSize'] = ft.perarm.clip(lower=1)**.5
    f['perLoc'] = ft.enrollment / ft.nloc.clip(lower=1)
    f['trialScale'] = ft.enrollment.clip(lower=1) / ft.nsites.clip(lower=1)**.5
    frames = pd.DataFrame(f, index=ft.index).astype('float32')
    return frames
