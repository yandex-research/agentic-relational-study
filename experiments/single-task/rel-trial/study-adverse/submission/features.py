"""Study metadata, trial design and text features (independent per study)."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import re


def age(series):
    n = pd.to_numeric(series.str.split().str[0],errors='coerce')
    unit = series.str.split().str[1].str.lower().str.rstrip('s')
    return n * unit.map({'year':1, 'month':1/12, 'week':1/52, 'day':1/365, 'hour':1/8760, 'minute':1/525600})


def tabular(x):
    f = {}
    f['enroll'] = e = x.enrollment
    f['start'] = x.start_date.dt.year + x.start_date.dt.dayofyear / 365
    f['study_age'] = a = (x.timestamp-x.start_date).dt.days / 365.25
    f['year'] = y = x.timestamp.dt.year
    f['modern'] = y>=2017
    f['regime'] = np.interp(y,[2013,2014,2015,2016,2017,2018,2020],[0.12,0.17,0.25,0.48,0.9,0.96,1])
    f['exact_start'] = ~x.start_date.dt.is_month_end
    f['interventional'] = x.study_type=='Interventional'
    f['drug'] = x.phase.fillna('').str.contains('Phase')
    f['phase'] = x.phase.map({'Not Applicable':0,'Early Phase 1':0.5,'Phase 1':1,'Phase 1/Phase 2':1.5,'Phase 2':2,'Phase 2/Phase 3':2.5,'Phase 3':3,'Phase 4':4}).fillna(-1)
    f['industry'] = x.source_class=='INDUSTRY'
    f['any_industry'] = x.agencies.str.contains('INDUSTRY')
    f['any_nih'] = x.agencies.str.contains('NIH')
    f['nci'] = x.sponsor.str.contains('National Cancer Institute',regex=False)
    f['arms'] = x.number_of_arms.fillna(0)
    f['groups'] = x.number_of_groups.fillna(0)
    f['per_arm'] = e/(x.number_of_arms.fillna(x.number_of_groups).fillna(1).clip(lower=1))
    f['per_year'] = e/(a+.5)
    for key in ['num_condition','num_intervention','num_sponsor','num_facility','unique_facilities','countries','cities','us_sites']:
        f[key]=x[key].astype(float)
    ns = x.num_facility
    f['per_site'] = e/ns.clip(lower=1)
    f['per_site_per_year'] = f['per_site']/(a+.5)
    f['sites_per_country'] = ns/x.countries.clip(lower=1)
    f['frac_us'] = x.us_sites/ns.clip(lower=1)
    f['frac_unique'] = x.unique_facilities/ns.clip(lower=1)
    f['has_us'] = x.us_sites>0
    for k in ['Japan','China','Korea','United Kingdom','France','Germany','India','Canada','Australia','Brazil','Russian Federation','Mexico','Taiwan']:
        f['in_'+k.split()[0]] = x.site_locations.str.contains(k,regex=False)
    f['round'] = np.select([e%100==0,e%50==0,e%10==0,e%5==0,e%2==0],[5,4,3,2,1],0)
    f['min_age'] = age(x.minimum_age).fillna(0)
    f['max_age'] = age(x.maximum_age).fillna(100).clip(upper=100)
    f['mid_age'] = .47 * f['max_age'] + .53 * f['min_age']
    f['age_range'] = f['max_age'] - f['min_age']
    f['mask'] = x.masking.map({'Single':1,'Double':2,'Triple':3,'Quadruple':4,'None (Open Label)':0}).fillna(-1)
    f['healthy_vol'] = x.healthy_volunteers=='Accepts Healthy Volunteers'
    f['random'] = x.allocation=='Randomized'
    for key in ['has_dmc','is_fda_regulated_drug','is_fda_regulated_device','is_us_export','is_unapproved_device','adult','child','older_adult','subject_masked','caregiver_masked','investigator_masked','outcomes_assessor_masked']:
        f[key] = x[key].map({'t':1,'f':0}).fillna(-1)
    for key, levels in {'gender':['Female','Male'], 'source_class':['NIH','NETWORK','FED','OTHER'], 'plan_to_share_ipd':['Yes','No','Undecided'], 'primary_purpose':['Treatment','Other','Basic Science','Prevention','Diagnostic','Screening','Supportive Care','Health Services Research','Device Feasibility'], 'intervention_model':['Single Group Assignment','Parallel Assignment','Sequential Assignment','Crossover Assignment','Factorial Assignment'], 'time_perspective':['Prospective','Retrospective','Cross-Sectional'], 'observational_model':['Cohort','Case-Only','Case-Control']}.items():
        for lev in levels:
            f[key+'_'+lev.split()[0]] = x[key]==lev
    for key in ['baseline_type_units_analyzed','biospec_retention','gender_based','target_duration']:
        f['has_'+key] = x[key].notna()
    for key in ['acronym','source','brief_title','official_title','brief_summaries','criteria','detailed_descriptions','population','baseline_population','masking_description','intervention_model_description','condition','intervention']:
        f['len_'+key]=x[key].str.len().fillna(0)
    for k in ['brief_summaries','criteria','baseline_population','detailed_descriptions']:
        s=x[k].fillna('')
        f['numlines_'+k] = s.str.count('~')
        f['numbers_'+k] = s.str.count('[0-9]+')
    for k in ['criteria','brief_title','brief_summaries','official_title']:
        s=x[k].fillna('')
        f['caps_'+k] = s.str.count('[A-Z]')/(1+f['len_'+k])
    f['len_total'] = sum(f['len_'+k] for k in ['brief_summaries','criteria','detailed_descriptions','official_title'])
    return pd.DataFrame(f,index=x.index,dtype=np.float32)


def clean(x):
    return x.fillna('').str.lower().str.replace(r'[-~_/–—]',' ',regex=True)


def match(arr, pat):
    return pc.match_substring_regex(arr,pat).to_numpy(zero_copy_only=False)


def flags(text, d, prefix=''):
    arr=pa.array(text, type=pa.large_string())
    return {prefix+k:match(arr,pat) for k,pat in d.items()}


# MeSH, titles and narrow indications. All patterns below apply to lowercase,
# de-hyphenated strings.
MED = {
    'cancer':r'cancer|carcin|malignan|lymphoma|leuk[ae]|leukaemia|myelo|neoplasm|sarcoma|tumou?r|oncolog|glioma|glioblast|melanoma|\bnsclc|\baml\b|\bcll\b|mesothelioma|blastoma|sclc\b',
    'advanced':r'metasta|advanced|refractory|relaps|unresect|recurren|inoperable|stage (?:iv|4)\b|treatment resistant|previously treated|pretreated|palliative|failed|progressed|salvage|resistant prostate|second line|third line|extensive stage',
    'metastatic':r'metasta|stage (?:iv|4)\b|unresect',
    'refractory':r'refractory|relaps|recurren|salvage|resistan',
    'early':r'adjuvant|(?:following|after) surgery|early stage|resected|localized|resectable|remission|newly diagnosed|disease free|surgical|non metastatic',
    'firstline':r'previously untreated|first line|untreated|initial treatment|treatment na.ve',
    'solid':r'solid tum|solid malignan',
    'heme':r'leuk[ae]|lymphom|myelom|myelodys|myelofib|hematolog|haematolog|\baml\b|\bcll\b|\bmds\b|mantle cell|hodgkin|leukaemi',
    'aml':r'acute (?:myelo|lymph|leu)|\baml\b|myelodyspla|myeloid leukemia, acute',
    'chronic_leuk':r'chronic (?:myelo|lymph)|\bc[ml]l\b|follicular lymphoma',
    'myeloma':r'multiple myeloma|plasma cell myeloma',
    'lymphoma':r'lymphoma|hodgkin|\bdlbcl\b',
    'lung':r'lung|sclc\b|thoracic|mesothelioma',
    'pancreas':r'pancrea|biliary|cholangio|hepatocellular|\bhcc\b|stomach|gastric|gastroesophag|esophag|oesophag|glioma|glioblast|brain tum|brain neopl|liver (?:cancer|neopl)',
    'colon':r'colorectal|colon (?:cancer|neopl)|rectal cancer',
    'breast':r'breast|her ?2', 'prostate':r'prostat', 'melanoma':r'melanoma',
    'checkpoint':r'pd ?1\b|pd l1|pembrolizumab|nivolumab|ipilimumab|atezolizumab|durvalumab|avelumab|immunotherap',
    'chemo':r'chemother|radiother|chemorad|platin|paclitaxel|docetaxel|cyclophosphamide|doxorubicin|fludarabine|cytarabine|irinotecan|bortezomib|lenalidomide|gemcitabine|fluorouracil|folfox|radiation',
    'transplant':r'transplant|graft versus host|\bgvhd|stem cell|\bhsct|allograft',
    'kidney':r'dialysis|renal|kidney|\bckd\b|\besrd\b|nephro|glomerul',
    'dialysis':r'dialysis|end stage (?:kidney|renal)|\besrd\b', 'anemia':r'ana?emia|erythropoie|epoetin',
    'cvd':r'\bcv\b|cardi|ventric|thrombo|myocardial|vascular|coronary|arterial|artery|atrial|heart|arrhythmi|aort|ischemi|stroke|embolism|atherosclero|defibrill|angiogra|\bpad\b|pacemaker|stent\b',
    'cv':r'cardiovascular|major (?:adverse )?cardiac|\bcv\b|\bmace\b|atherosclero|vascular event|vascular outcome',
    'hf':r'heart failure|cardiac failure|ejection fraction|\bhf(?:p|r)?(?:ef)?\b|\bchf\b|cardiomyopathy|cardiac resynchroni|ventricular assist|decompensated heart',
    'arrest':r'cardiac arrest|heart arrest|cardiopulmonary resuscitation|\bcpr\b|\bohca\b',
    'mi':r'myocardial infarct|acute coronary|stemi|coronary (?:heart|artery|disease)|\bpci\b|peripheral (?:arter|vascular)|carotid|angina',
    'device':r'pacemaker|defibrillator|stent\b|balloon|revasculari|heart valve|aort|mitral|tricuspid|cardiac resynchroni|\bcrt\b|\bicd\b|ventricular assist|coronary intervention|bypass|endovascular|angioplasty|\btav[ri]\b|transcatheter',
    'valve':r'aortic|mitral|heart valve|tricuspid|ventricular assist|aneurysm|\btav[ri]\b',
    'arrhythmia':r'atrial|arrhyth|tachycardia|ablation|\baf\b',
    'stroke':r'stroke|cerebrovascular|intracranial|subarachnoid',
    'thrombotic':r'embolism|thrombo|anticoag|clopidogrel|apixaban|ticagrelor|rivaroxaban|edoxaban|dabigatran|aspirin|warfarin|antiplatelet',
    'metabolic':r'cholesterol|hyperlip|hypertension|triglycerid|dyslipid|blood pressure|statin|lipid|weight loss|obesity',
    'diabetes':r'diabet|\bt2d|glucose|glipti|insulin|gliflozin|glycemi|glycaemi',
    'acute':r'acute|hospitali[sz]|\binpatients?\b|emergency|decompensat|trauma|critically ill',
    'sepsis':r'\bicu\b|intensive care|critical(?:ly ill| care)|sepsis|septic|shock\b|mechanical(?:ly)? ventilat|respiratory (?:distress|failure)|\bards\b|multiple organ failure',
    'infection':r'\binfection|infected|bacteremia|bacterial|antibiotic|antifungal|pneumonia|malaria|tuberculosis|\btb\b',
    'copd':r'\bcopd|chronic obstructive|emphysema',
    'fibrosis':r'interstitial lung|pulmonary (?:fibrosis|arterial|hypertension)|\bipf\b|cystic fibrosis|bronchiectas|\bpah\b',
    'liver':r'cirrhosis|liver failure|liver disease|hepatic encephalopathy|varices',
    'hiv':r'\bhiv|immunodeficiency virus|\baids\b', 'hepatitis':r'hepatitis|\bhcv\b|\bhbv\b',
    'asthma':r'asthma|rhinitis|allerg', 'mood':r'depressi|schizophren|psychosis|bipolar|psychiatric|suicide|anxiety|ptsd',
    'arthritis':r'arthriti|rheumato|ankylosing|lupus|vasculitis|spondyli',
    'psoriasis':r'psoria|dermatitis|eczema|acne|cutaneous|skin (?:dis|condit)',
    'bowel':r'colitis|crohn|inflammatory bowel',
    'neuro':r'parkinson|alzheimer|dementia|sclerosis|huntington|neuromuscular|muscular dystrophy|epilep|seizure',
    'frail':r'nursing home|frail|dementia|long term care|hospice|advanced illness|alzheimer|elderly|older adults|older people|the aged|geriatric|seniors|elder care|osteoporosis|hip fracture',
    'eye':r'eye\b|ophthalm|retina|vision|cataract|\bamd\b|glaucoma|macular|ocular',
    'pain':r'\bpain|opioid|analges|nausea|migraine|headache|anesthe|anaesthe|postoperativ|dental',
    'surgery':r'surgical|surgery|operative|operation|implant|fracture|arthroplas|replacement|prosthe',
    'behavior':r'exercise|cognitiv|counsel|physical activity|digital|mobile|telephone|telehealth|electronic|training|health system|lifestyle|behavior|behaviour|psychosocial|therapy for insomnia|psychotherapy|education|messages?|mindfulness|meditation|self management|yoga|cessation|smoking|tobacco|engagement|adherence|school|internet|reminder|screening|communication|awareness|qualitative|social support|survey|web based|smartphone|coaching|online|caregiver',
    'service':r'health services|education|messag|health system|clinical decision support|testing uptake|health record|promot|outreach|electronic|portal|cessation|screening|program|adherence|\bsms\b|smartphone|reminder|internet|health care use|population based|survey|web based',
    'diagnostic':r'accuracy|diagnosi|diagnostic|detection|sensitivity|imaging|magnetic resonance|validation|blood sample|predictor|assessment|measur|\bassay|biomarker|\bpet\b|\bct\b|\bmri\b|screening',
    'pregnancy':r'pregnan|gestati|birth|partum|maternal|\bmothers?\b|perinatal|childbirth|preterm|neonat|newborn|pre eclampsia|preeclampsia',
    'peds':r'children|infants?|pediatric|paediatric|adolescent|toddler|newborn|neonat',
    'vaccine':r'vaccin|immuni[zs]ation|immunogenicity|immuni[sz]e|booster dose',
    'healthy':r'healthy|normal (?:subjects|volunteers|adults)',
    'pk':r'pharmacokinet|pharmacodynam|bioequiv|absorption|bioavailabil|single dose|food effect|\bpk\b',
    'covid':r'covid|sars cov|coronavirus|2019 ncov|cov 2\b',
    'severe':r'severe|critical|serious|high(?:er)? risk|uncontrolled|poorly controlled|high grade|moderate to|at risk|end stage|high cardiovascular risk',
    'mild':r'mild|stable |low risk|uncomplicated|asymptomatic|outpatient|mild to moderate',
    'death':r'death|mortality|survival|morbidity|fatal',
    'events':r'events?|outcomes?|progression|complication|exacerbation|hospitali[sz]ation|morbidity|mortality|death|survival|endpoint|end point|sudden|worsening',
    'follow':r'follow ?up|long(?:er)? term|extension|extended |rollover|continued |continuation|maintenance',
    'extension':r'long term|extended |extension|rollover',
    'registry':r'registr[yie]|surveillance|post ?market|post approval|real world|routine (?:clinical|practice|use)|drug use|long term daily|observational',
    'data':r'retrospect|data ?base|electronic|claims|insurance|health (?:record|data)|medical records?|secondary data|utilization|treatment pattern',
    'pilot':r'pilot|exploratory|preliminary|feasibility|proof of concept',
    'safety':r'safety|tolerability|adverse|toxicity', 'efficacy':r'efficacy|effectiveness',
    'rct':r'randomi[sz]|double blind|controlled trial|placebo', 'blind':r'blind|placebo|masked',
    'multicenter':r'multi ?cent|multi ?site|international|multi ?nation|global|worldwide',
    'combo':r'combination|\bplus\b|combined|added to|concomitant|with or without',
    'treatment':r'treatment|therapy|treating| to treat|therapeutic',
    'prevention':r'prevent|prophyl|reduc(?:tion|ing)|avoid|protection',
}

EXT = {
    'ecog':r'\becog|performance status|karnofsky|eastern cooperative',
    'hosp':r'hospitali[sz]|hospital admission|admitted|inpatient|emergency (?:room|department)|in hospital|discharge',
    'life':r'life expectancy|expected survival|life span|prognosis',
    'metastatic':MED['metastatic'], 'advanced':MED['advanced'], 'early':MED['early'],
    'chemo':MED['chemo'], 'death':MED['death'],'severe':MED['severe'], 'sepsis':MED['sepsis'],
    'mortality':r'\bdeath|mortality|fatal|\bdied\b|all cause',
    'os':r'overall survival|survival rate|median survival|progression free',
    'drug':r'mg\b|dose|dosing|cycles|drug|infusion|injection',
    'endpoint':r'end ?point|event driven|outcome measure', 'risk':r'high(?:er)? risk|at risk|cardiovascular risk|high cv risk',
    'cv':r'cardiovascular|stroke|cardiac|infarct|atrial|\bmace\b|\bcv\b',
    'vascular':MED['mi'], 'hf':MED['hf'], 'esrd':MED['dialysis'], 'diabetes':MED['diabetes'],
    'renal':r'\bgfr|\begfr|renal|kidney', 'follow':r'follow ?up|long(?:er)? term|maintenance|extended|extension|followed',
    'sae':r'serious adverse|\bsaes?\b|adverse events|adverse reaction|toxicity|side effects',
    'acute':r'acute|shock|urgenc|emergenc|emergent|respiratory failure',
    'oxygen':r'oxygen|ventilation|spo2|saturation',
    'cluster':r'cluster|communities|group randomized', 'data':MED['data'], 'behav':MED['behavior'],
    'well':r'healthy|normal volunteer|no history', 'frail':MED['frail'],
    'diagnostic':MED['diagnostic'], 'surgery':MED['surgery'],
}


def get_times(txt):
    # Extract the largest stated time horizon. Study length and the length
    # of observation for any one subject can be quite different.
    pattern=re.compile(r'\b(\d{1,3}(?:\.\d)?|one|two|three|four|five|six|eight|ten|twelve) *(years?|months?|weeks?|days?|hours?|yrs?|wks?|mos?)\b')
    number={'one':1,'two':2,'three':3,'four':4,'five':5,'six':6,'eight':8,'ten':10,'twelve':12}
    div={'y':1,'m':12,'w':52,'d':365,'h':8760}
    def extract(t):
        out = 0.
        for n,u in pattern.findall(t):
            v = (number[n] if n in number else float(n)) / div[u[0]]
            if v<=15: out=max(out,v)
        return out
    return txt.map(extract)


def medical(x):
    c=clean(x.condition); bt=clean(x.brief_title); ot=clean(x.official_title)
    title=bt+' | '+ot
    core=title+' | '+c
    crit=clean(x.criteria)
    inclusion=crit.str.split(r'exclusion|exclude[ds] |not eligible',n=1,regex=True).str[0].str[:2300]
    summ=clean(x.brief_summaries)
    extra=summ.str[:2500]+' | '+inclusion+' | '+clean(x.population).str[:1000]
    base=clean(x.baseline_population)
    longtext=clean(x.detailed_descriptions).str[:4500]
    f=flags(core,MED)
    f.update(flags(extra,EXT,'inc_'))
    f.update(flags(base,{
        'safety':r'safety|received|dose|treated', 'all':r'all |enrolled|all participants', 'random':r'random|intent|itt\b',
        'excluded':r'not |exclude|exclud|unable|miss|withdrew|withdraw|fail|prior|lost|drop',
        'change':r'discontinu|terminat|premature|stopped|closed|too few|no data|never',
        'people':r'patients?|subjects?', 'several':r'phase|period|group|extension|part |cohort|arm |stage',
        'analysis':r'analys|analyz|population', 'medical':r'event|death|\bdied\b|decease|mortality|surviv|adverse|hospital',
    },'base_'))
    f.update(flags(crit,{'ecog':EXT['ecog'], 'life':EXT['life'], 'consent':r'consent', 'organ':r'creatinine|bilirubin|hemoglobin|bone marrow|laboratory|hepatic|\balt\b|\bast\b', 'preg':r'pregnan|contracept|birth control', 'cancer':MED['cancer'], 'drugs':r'dose| mg\b|medication|drugs?', 'cardio':EXT['cv'], 'strict':r'exclusion criteria|exclusion:'},'crit_'))
    f.update(flags(longtext,{'os':EXT['os'],'mortality':EXT['mortality'],'cv':EXT['cv'],'hosp':EXT['hosp'],'sae':EXT['sae'],'endpoint':EXT['endpoint'],'pk':MED['pk'],'cluster':EXT['cluster']},'desc_'))
    f.update(flags(clean(x.intervention)+' | '+title,{'mab':r'\w+mab\b','nib':r'\w+nib\b','steroid':r'steroid|prednisone|dexamethasone|prednisolone', 'chemo':MED['chemo'], 'checkpoint':MED['checkpoint'], 'cvdrug':MED['thrombotic'], 'dm':MED['diabetes']},'int_'))
    f['inc_len']=inclusion.str.len()
    f['follow_title'] = get_times(title)
    f['follow_summ'] = get_times(summ.str[:3000])
    f['follow_desc'] = get_times(longtext)
    f['follow_text'] = f['follow_title'].where(f['follow_title']>0, f['follow_summ'].where(f['follow_summ']>0,f['follow_desc']))
    return pd.DataFrame(f,index=x.index,dtype=np.float32)


def basic_features(x):
    return pd.concat([tabular(x),medical(x)],axis=1)
