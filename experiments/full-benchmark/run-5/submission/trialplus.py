"""Development of related indications and study design / severity signals."""
from common import *
C=pl.col
N='nct_id'

def program(path,studies,start,asof):
    n=len(start)
    results={}
    source=studies['source'].fill_null('').rank('dense').to_numpy().astype('int64')
    phase=studies['phase'].fill_null('').str.extract(r'(\d)$',1).fill_null('0').cast(pl.Int8).to_numpy()
    ind=studies['txtcondition'].fill_null('').rank('dense').to_numpy().astype('int64')
    for key in ['intervention','condition']:
        visits=pl.read_parquet(path/(key+'.parquet')).drop_nulls().unique().sort(N,key+'_id')
        ids,group=visits.to_numpy().T
        # Number of other protocols sharing a drug/indication during the
        # elapsed portion of this study. Compare against previous activity.
        for suffix,gid in [('any',group),('internal',source[ids]*10000+group),('indication',ind[ids]*10000+group)]:
            if key=='condition' and suffix=='indication':continue
            a=gid*100000+start[ids]
            b=gid*100000+asof[ids]
            def count(mask):
                values=np.sort(a[mask])
                pre=values.searchsorted(a)-values.searchsorted(gid*100000)
                later=values.searchsorted(b,side='right')-values.searchsorted(a,side='right')
                return pre,later.clip(0)
            before,after=count(np.ones_like(a,dtype=bool))
            _,advanced=count(phase[ids]>=3)
            _,ph4=count(phase[ids]>=4)
            def agg(col,values):
                val=np.full(n,-1,dtype='float32')
                np.maximum.at(val,ids,values)
                val[val<0]=np.nan
                results[key+'_'+suffix+'_'+col]=val
            agg('prior',before);agg('after',after);agg('advanced',advanced);agg('ph4',ph4)
            agg('grow',after/(before+1))
            agg('advancedrate',advanced/(after+1))
            if suffix=='any':
                agg('advancedprior',count(phase[ids]>=3)[0]);agg('peryear',after*365/(asof[ids]-start[ids]+180))
    return pd.DataFrame(results)

def extract(D,path,x,h):
    txt=pl.read_parquet(path/'texts.parquet').sort(N)
    start=15000-h['since'].to_numpy(); limit=np.maximum(start,15000-365*(1+h['ended'].to_numpy()//365))
    base=program(path,txt,start,limit)
    combo=lambda cols:pl.concat_str([C(c).fill_null('') for c in cols.split()],separator=' ').str.to_lowercase()
    p=combo('official_title brief_title txtcondition')
    a=combo('official_title brief_title txtcondition brief_summaries')
    anytext=combo('baseline_population brief_summaries criteria')
    topics={
      'reanimation':r'cardiac arrest|resuscitation|\bcpr\b|\bohca\b',
      'complex_intervention':'life support|emergenc|critically ill| intensive care|\bicu\b|sepsis|acute respiratory|hospitalized|ventilat',
      'respiratory':'breathing|pneumon|oxygen|hypoxi|lung|respiratory|bronch|pulmonary|copd',
      'hospital':'hospitalized|hospital admission|inpatient|hospitalisation|hospitalization|routine clinical care',
      'frail':'nursing home|geriatric|elderly|frailty|long.term care|older adults|older patients|older people|residents',
      'cardout':'cardiovascular|heart failure|cardiac|coronary|systolic|hypertension|heart attack|myocardial|ventricular',
      'cvtrial':'clinical outcomes|morbidity|mortality|major adverse|cardiovascular events|hospitalization|acute events',
      'maintenance':'chronic|long.term|advanced|decompensat|failure|hospitaliz|life.threatening|survival|end.stage|hemodialysis',
      'pandemic':'covid|sars-cov|coronavirus',
      'preventive':'prevention|preventive|prophylaxis|prophylactic',
      'development':'progression|refractory|unresectable|metastatic|stage (iii|iv)|relapsed|salvage|recurrent|progressive',
      'malignancy':'neoplasm|cancer|malignan|lymphoma|leukemia|tumor|carcinoma|sarcoma|oncolog|chemotherap|myeloma|solid tumors|glioma|melanoma',
      'symptoms':'symptom|relief|healing|severity|response|quality of life|score',
      'primary':'primary endpoint|primary outcome|primary objective|primary aim',
      'placebo_arm':'versus placebo|compared (with|to) placebo|matching placebo|placebo.controlled|placebo group|sham',
      'control_arm':'usual care|standard of care|standard treatment|standard therapy|active.control|positive.control|active comparator|comparative efficacy|head.to.head',
      'test_ni':'non.?inferior|bioequivalen|equivalence|similar efficacy|equivalent efficacy',
      'superior':'superior|superiority|better than|more effective|greater than|less than|larger than',
      'power':'power|statistical|significant|sample size|probability|hypothes|prove|demonstrate',
      'contrast':'versus|compare|comparison|compared|effect of|difference|efficacy of',
      'recruitment':'accrual|planned|recruit|eligible|enroll|volunteer|evaluable|sufficient',
      'primary_survival':'survival|event.free|progression.free|time.to|hazard|disease.free|response rate',
      'multiarm':'combination|alone|monotherapy|adjunct|added|plus|add.on|concomitant|with or without',
      'newdrug':'dose.ranging|ascending|pharmacokinetics|exploratory|phase (i|1)|single dose|first.in.human',
      'dose_comp':'dose.response|dosing|different doses|two doses|three doses|dose.range|two different',
      'pragmatic':'quality improvement|implementation|pragmatic|cluster|community|population.based|program',
      'measure':'measured|concentration|levels|biomarker|binding|metabol|pharmacodynamic|tit(er|re)|glycated|hba1c',
      'care':'therapeutic|treatment|standard|clinical outcomes|clinical response',
      'procedure':'device|technique|diagnostic|ablation|catheter|laser|surgical|catheter|procedure|prosthe',
      'reported':'demonstrated|reported|concluded|beneficial|shown|approved|licensed|effective|proven',
      'controlled':'random|blind|control|prospective',
      'exposures':'long.term|multiple dose|follow.up|years|prolonged|extended|chronic|continued|ongoing|maintenan',
      'acute':'single dose|single administration|hours|first day|immediate|acute effects',
      'funded':'international|multi.center|multicenter|multicentre|multi.site|multisite|double.blind',
    }
    feats=[]
    for k,words in topics.items():
        feats.extend([a.str.count_matches(words).alias('terms_'+k)])
        if k in ['reanimation','complex_intervention','frail','cardout','cvtrial','malignancy','pandemic','preventive','development','control_arm','multiarm','pragmatic']:
            feats.append(p.str.contains(words).alias('specific_'+k))
    for k,words in [('events','adverse event|hospitaliz|mortality|fatal|death|all.cause'),('pop','intention.to.treat|intent.to.treat|eligible|analysis population|analysis set|analyzed|randomized'),('performance','ecog|performance status|life expectancy|prognosis|karnofsky'),('prior','failed|failure|inadequate|prior|history|previous|contraindicated'),('diagnosis','diagnosed|diagnosis|confirmed|documented|recurrent|symptom')]:
        feats.append(anytext.str.count_matches(words).alias('txtflag_'+k))
    feats.append(C('baseline_population').fill_null('').str.count_matches(r'\d+').alias('base_numerals'))
    # power proxies from enrollment targets stated in the protocol
    ptn=r'\b(\d{2,6}) (?:[a-z]+ )?(?:patients|participants|subjects|people|adults)\b'
    en=pl.Series(x.enrollment.to_numpy())
    plan=C('brief_summaries').str.to_lowercase().str.replace_all(r'(\d),(\d{3})',r'${1}${2}').str.extract(ptn,1).cast(pl.Float32)
    feats.extend([plan.alias('splan'),(en/plan.clip(1,None)).alias('scompletion')])
    z=txt.select(feats).cast(pl.Float32).to_pandas()
    return pd.concat([base,z],axis=1).astype(np.float32)
