"""Study success and adverse burden, with a reporting-hazard model to forecast sites."""
from common import *
import gc
D=Data('trial'); C=pl.col
N='nct_id'; F='facility_id'; E='enrollment'; START='start_date'; DAY=pd.Timedelta('1d')
PATH=Path('/work/trial_val' if VAL else '/work/trial_fit'); PATH.mkdir(exist_ok=True)

def tab(t,date='date'):return D.scan(t,date).collect()

def endpoints():
    p=tab('outcome_analyses').filter(C('p_value_modifier').fill_null('')!='>').filter(C('p_value').is_between(0.,1.))
    end=tab('outcomes')
    y=p.join(end.filter(C('outcome_type')=='Primary').select('id'),left_on='outcome_id',right_on='id').group_by(N).agg(
              (C('p_value').min()<=.05).alias('outcome'),(C('p_value').max()<.05).alias('success'),pl.len().alias('tests'))
    adv=tab('reported_event_totals')
    event=adv.filter(C('event_type').is_in(['serious','deaths'])&C('subjects_affected').is_not_null()).group_by(N).agg(C('subjects_affected').sum().alias('adverse'))
    times=pl.concat([b.select(N,'date') for b in [end,adv,tab('drop_withdrawals'),p]]).group_by(N).agg(C('date').min().alias('stop'))
    return times.join(y,on=N,how='left').join(event,on=N,how='left')

def mesh(name):
    key=name+'_id'
    a=tab(name+'s_studies').join(tab(name+'s',None),on=key).sort(N,key)
    a.select(N,key).write_parquet(PATH/(name+'.parquet'))
    a=a.with_columns(pl.len().over(key).alias('freq'))
    return a.group_by(N).agg([pl.len().alias(name+'s'),C('mesh_term').str.join(' ; ').alias('txt'+name),
              C('freq').max().alias(name+'freq'),C('freq').min().alias(name+'rare'),C('freq').mean().alias(name+'avg')])

def sites():
    a=tab('facilities_studies').join(tab('facilities',None),on=F).sort(N,F)
    a.select(N,F).write_parquet(PATH/'sites.parquet')
    a=a.with_columns(pl.len().over(F).alias('freq'))
    return a.group_by(N).agg([pl.len().alias('nsites'),C(F).n_unique().alias('nfac'),C('country').n_unique().alias('countries'),
        C('city').n_unique().alias('cities'), C('state').n_unique().alias('states'),C('zip').n_unique().alias('zips'),
        C('freq').mean().alias('sitefreq'),C('freq').min().alias('siterare'),C('freq').max().alias('sitemax'),(C('freq')<3).mean().alias('rarefrac'),
        C('name').str.len_chars().mean().alias('namelen'),C('name').is_null().mean().alias('noname'),
        C('name').str.contains('(?i)univer|academic|school|college').mean().alias('univ_frac'),C('name').str.contains('(?i)cancer|oncolog').mean().alias('cancer_frac'),
        C('name').str.contains('(?i)research|investig|site|pharma').mean().alias('research_frac'),
        C('name').str.contains('(?i)hospital|medical center').mean().alias('hosp_frac'),
        (C('country')=='United States').sum().alias('n_US'),(C('country')=='United States').mean().alias('US_frac'),
        (C('country')=='Canada').sum().alias('n_canada'),C('country').is_in(['India','China','Japan','Korea, Republic of','Taiwan']).sum().alias('n_asia'),
        C('country').is_in(['Germany','France','Italy','Spain','United Kingdom','Belgium','Netherlands']).sum().alias('n_europe'),
        C('country').drop_nulls().mode().sort().first().alias('country')])

def sponsors():
    a=tab('sponsors_studies').join(tab('sponsors',None),on='sponsor_id').sort(N,'sponsor_id')
    a.select(N,'sponsor_id').write_parquet(PATH/'sponsor.parquet')
    a=a.with_columns(pl.len().over('sponsor_id').alias('freq'))
    return a.group_by(N).agg([pl.len().alias('sponsors'),(C('agency_class')=='INDUSTRY').sum().alias('ind'),(C('agency_class')=='NIH').sum().alias('nih'),
                   C('freq').max().alias('sponsorfreq'),C('freq').min().alias('sponsorrare'),C('freq').first().alias('sponsorfirst'),
                   C('name').str.join(' ; ').alias('txtsponsors')])

# Broad domains and design language. We distinguish terms in the title and
# disease headings from terms present only in exclusion criteria.
KEYWORDS={
 'cancer':'cancer|carcinoma|neoplasm|oncolog|tumou?r|malignan|lymphoma|leukemia|myeloma|sarcoma|glioma|melanoma|solid tumor|metastatic|chemotherap|radiotherapy',
 'advanced':'metastat|advanced|recurrent|relapsed|refractory|unresectable|stage (iv|iii)',
 'chemo':'chemotherap|radiation|radiotherap|cisplatin|paclitaxel|doxorubicin|carboplatin|temozolomide',
 'blood':'myelo|lympho|leukemia|ha?ematolog|stem cell|bone marrow',
 'kidney':'kidney|renal|dialysis|nephro','heart':'heart|coronary|cardi|ventricular|atrial|artery|aortic',
 'failure':'heart failure|cardiac failure|congestive|stroke|embolism|thrombo|myocardial|ischemic|infarct',
 'vasc':'vascular|percutaneous|stent|valve|revascular|bypass|angioplasty|infarct',
 'resp':'pulmonary|lung|copd|asthma|bronch|respiratory','liver':'liver|hepat|cirrhosis|biliary',
 'dm':'diabetes|diabetic|glucose|insulin|glycemic|glycaemic',
 'mortality':'survival|mortality|hospitali[sz]|death|fatal|prognosis|critical|intensive care|sepsis|acute respiratory|premature',
 'severe':'severe|acute|high.risk|progressive|symptomatic|in.patient|inpatient|hospitali|critical|complicated|serious',
 'chronic':'chronic|long.term|moderate|maintenance|extension|ongoing|prolonged|persistent',
 'trans':'transplant|graft|donor','aging':'older|aging|elderly|alzheimer|dementia|parkinson|frail','surgery':'surg|operati|repair|implant|anesth|anaesth',
 'birth':'birth|pregnan|maternal|neonat|newborn|infant|obstetric|caesarean|prematur|postpartum',
 'child':'pediatric|children|childhood|adolescen|infant|paediatric','vaccine':'vaccin|immuniz|immunis|immunogenicity|antibody response',
 'infect':'infection|infectious|viral|hiv|hepatitis|malaria|bacterial|tuberculosis|covid|sars-cov',
 'hiv':'hiv|immunodeficiency|antiretroviral','pain':'pain|migraine|headache|analgesi','brain':'epilep|multiple sclerosis|cerebr|seizure|neurolog|migraine',
 'psych':'depress|depressi|anxiety|disorder|schizoph|psychiatr|bipolar|post.traumatic|stress|mental',
 'behav':'cognitive|behavior|psychotherap|internet|counsel|training|education|exercise|physical activity|yoga|mindfulness|lifestyle|online|telephone',
 'skin':'dermat|skin|psoriasis|eczema|acne','eye':'retina|ocular|eye|ophthalm|glaucoma|macular|vision|cataract',
 'autoimmune':'arthritis|autoimmune|crohn|colitis|lupus|inflammat|fibrosis|sclerosis',
 'health':'healthy|normal volunteers|bioequivalence','obesity':'obes|weight loss|overweight|nutrition|diet|food|supplement',
 'smoke':'smok|tobacco|nicotine|drug abuse|alcohol|opioid|substance use','allergy':'allerg|rhinitis|dental|teeth|cosmetic|hair',
 'risk':'risk|complication|exacerbation|progression|event|mortality','monitor':'safety|tolerability|adverse',
 'placebo':'placebo|sham','efficacy':'effica|effectiveness|efficiency', 'compare':'vs\\.? |versus|compar|evaluat',
 'noninferior':'non.inferior|noninferior|equivalence|not inferior|equivalent','open':'open.label|single.arm|non.random|one.arm',
 'blind':'blind|masked','control':'controlled|control group|randomi[sz]','dose':'dose|dosing|ascending|escalation|pharmacokinetic',
 'pilot':'pilot|exploratory|proof.of.concept|feasibility','prevent':'prevent|prophyl|screening',
 'long':'long.term|extension|follow.up|registry|prospective','realworld':'registry|real.world|observation|retrospective|post.marketing|medical record|cohort',
 'response':'response|efficacy|change in|reduction|improv|benefit|superior','firstline':'first.line|newly diagnosed|naive|untreated',
 'injection':'inject|intraven|infusion|subcutaneous|intramuscular','antibody':'mab\\b|immunotherap|immuno.oncology|antibod|inhibitor','oral':'oral|tablet|capsule|daily',
}

def static():
    s=tab('studies',START)
    s=s.join(tab('designs').drop('date','id'),on=N,how='left').join(tab('eligibilities').drop('date','id'),on=N,how='left')
    s=s.join(mesh('condition'),on=N,how='left').join(mesh('intervention'),on=N,how='left').join(sponsors(),on=N,how='left').join(sites(),on=N,how='left').sort(N)
    log('relations',s.shape)
    txt=lambda name:C(name).fill_null('')
    cat=lambda cols:pl.concat_str([txt(c) for c in cols.split()],separator=' ')
    head=cat('brief_title official_title txtcondition').str.to_lowercase()
    dur=cat('brief_title official_title brief_summaries').str.to_lowercase()
    s=s.with_columns(head.alias('head'),dur.alias('summary'),cat('baseline_population brief_summaries detailed_descriptions').str.to_lowercase().alias('body'))
    xcols=[N,START,E,'number_of_groups','number_of_arms','conditions','conditionfreq','conditionrare','conditionavg','interventions','interventionfreq','interventionrare','interventionavg','sponsors','ind','nih','sponsorfreq','sponsorrare','sponsorfirst',
    'nsites','nfac','countries','cities','states','zips','sitefreq','siterare','sitemax','rarefrac','namelen','noname','univ_frac','cancer_frac','research_frac','hosp_frac','n_US','US_frac','n_canada','n_asia','n_europe']
    feats=[C(k) for k in xcols]
    for c in ['brief_title','official_title','brief_summaries','detailed_descriptions','acronym','source','criteria','baseline_population','masking_description','intervention_model_description','baseline_type_units_analyzed','biospec_description','population','txtcondition','txtintervention']:
        feats.append(txt(c).str.len_chars().alias(c+'Len'))
    for c in ['has_dmc','is_fda_regulated_drug','is_fda_regulated_device','is_unapproved_device','is_ppsd','is_us_export','fdaaa801_violation','subject_masked','investigator_masked','caregiver_masked','outcomes_assessor_masked','adult','child','older_adult','gender_based']:
        feats.append(C(c).replace_strict({'t':1,'f':0},default=None,return_dtype=pl.Int8).alias(c))
    catcols=['phase','study_type','enrollment_type','plan_to_share_ipd','source_class','gender','healthy_volunteers','allocation','intervention_model','primary_purpose','time_perspective','observational_model','masking','sampling_method']
    for c in catcols:
        for i,k in enumerate(sorted(s[c].drop_nulls().unique().to_list())):
            feats.append((C(c)==k).fill_null(False).cast(pl.Int8).alias(c+str(i)))
    for k in ['minimum_age','maximum_age']:
        feats.append((C(k).str.extract('(\\d+)',1).cast(pl.Float32)/pl.when(C(k).str.contains('Month')).then(12).when(C(k).str.contains('Year')).then(1).otherwise(365)).alias(k))
    n=C(E).fill_null(0); arms=C('number_of_arms').fill_null(1).clip(1,None)
    sites_n=C('nsites').fill_null(1).clip(1,None)
    feats+=[C(START).dt.year().alias('year'),C(START).dt.month().alias('month'),C(START).dt.day().alias('day'),
        (n/arms).alias('per_arm'),(n/sites_n).alias('per_site'),(n/(sites_n*arms)).alias('per_site_arm'),(n/C('nfac').clip(1,None)).alias('per_fac'),
        (n/C('countries').clip(1,None)).alias('per_country'),(n%10).alias('rounded'),(n%50==0).alias('round50'),(n%arms==0).alias('even_split'),
        (C('nfac')/sites_n).alias('unique_fac'),(C('cities')/sites_n).alias('unique_cities'),
        pl.len().over('source').alias('sourcefreq'),C(E).median().over('source').alias('source_enr'),C('nfac').mean().over('source').alias('source_nfac'),
        pl.len().over('country').alias('countryfreq'),pl.len().over('txtcondition').alias('condmatch'),pl.len().over('txtintervention').alias('intmatch'),
        pl.len().over('source','txtcondition').alias('source_cond'),pl.len().over('source','txtintervention').alias('source_int'),
        C('source').str.contains('(?i)univer|medical|hospital').alias('school'),C('source').str.contains('(?i)pharma|inc|ltd|corp').alias('company'),
        C('source').str.contains('(?i)national|institute|group').alias('network'),
        C('criteria').str.count_matches('~').alias('criteria_items'),C('criteria').str.count_matches(r'\d+').alias('criteria_nums'),
        C('criteria').str.count_matches('(?i)prior|history|previous').alias('criteria_prior'),
        C('criteria').str.count_matches('(?i)disease|severe|failure|clinical').alias('criteria_ill'),
        C('criteria').str.count_matches('(?i)normal|healthy|healthy volunteers').alias('criteria_health'),
        C('criteria').str.count_matches('(?i)stage|grade|score|performance status').alias('criteria_stage'),
        C('criteria').str.contains('(?i)ECOG|Karnofsky|life expectancy').alias('criteria_perf'),
        C('baseline_population').str.contains('(?i)dose|received|treated|safety').alias('base_treat'),
        C('baseline_population').str.contains('(?i)random|analysis set|intent.to.treat').alias('base_random'),
        C('baseline_population').str.contains('(?i)only|excluded|exclud|exception|completed').alias('base_select'),
        C('body').str.contains('terminated|stopped (early|the)|discontinued|closed early|prematurely|futility|halted').alias('stopped'),
        C('body').str.contains('insufficient|slow accrual|poor accrual|low accrual|low enroll|lack of efficacy|not met').alias('low'),
        C('summary').str.contains('non.inferior|noninferior|equivalence').alias('ni'),C('summary').str.contains('placebo|sham').alias('placebo2'),
        C('summary').str.count_matches('month|year|week|day').alias('durs'),C('summary').str.count_matches('random').alias('random'),
        C('summary').str.count_matches('safety|tolerab|adverse').alias('saetxt'),C('summary').str.count_matches('survival|progression|mortality').alias('deathstxt'),
        C('body').str.contains('statistically significant|significant improvement|met the primary').alias('sig'),
        C('body').str.contains('not (statistically )?significant|no significant|did not (achieve|meet)').alias('notsig')]
    for k,p in KEYWORDS.items():feats.append(C('head').str.contains(p).alias('kw_'+k))
    for unit in ['month','week','year','day']:
        feats.append(C('summary').str.extract(r'\b(\d{1,3})[ -]?'+unit,1).cast(pl.Float32).alias('dur'+unit))
    plan=C('body').str.replace_all(r'(\d),(\d{3})',r'${1}${2}').str.extract(r'\b(\d{2,6}) (?:[a-z]+ )?(?:patients|participants|subjects|people|adults)\b',1).cast(pl.Float32)
    feats.extend([plan.alias('planned'),(n/plan.clip(1,None)).alias('planfrac')])
    s.select([N,'source','txtcondition','txtintervention','txtsponsors','brief_title','official_title','brief_summaries','baseline_population','criteria','phase','masking','primary_purpose']).write_parquet(PATH/'texts.parquet')
    z=s.select(feats)
    z=z.cast({k:pl.Float32 for k in z.columns if k not in [N,START]})
    z=z.join(endpoints(),on=N,how='left').sort(N)
    z.write_parquet(PATH/'data.parquet')
    log('features',z.shape)

if __name__=='__main__':
    if '--cached' not in sys.argv:
        static()
        gc.collect()
    if '--features' not in sys.argv:
        from trialfit import train
        train(D,PATH)
