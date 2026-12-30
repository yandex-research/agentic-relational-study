"""Study features derived from study-start records. No outcome data used here."""
import re
import pandas as pd
import numpy as np

# Patterns for trial design and therapeutic area. Use shorter titles, rather than
# the criteria -- many comorbidities are listed as reasons for exclusion.
DISEASE = {
    'cancer':r'cancer|neoplasm|tumou?r|\w+oma\b|oncolo|chemotherapy|leuk[ae]e?mia|metasta|malignan|\bnsclc|\bcll\b|\baml\b|\bmcrpc|\bher2|\bmds\b|solid tum',
    'solid':r'breast|lung cancer|colorectal|prostat|melanoma|gastric|ovarian|pancrea|carcinoma|nsclc',
    'blood':r'leuk[ae]e?mia|lymphoma|myelom|\bcll\b|\baml\b|myelodysplas|hematologic',
    'marker':r'positiv|\bbraf|\begfr|\bher2|mutation|mutant|receptor|\balk\b|expressing|\bpd[- ]?l',
    'line':r'metasta|advanced|recurrent|unresectable|refractory|relapsed|progressed',
    'oncfirst':r'adjuvant|first[- ]line|previously untreated|newly diagnosed',
    'chemo':r'chemother|radiother|radiation|platin|taxel|doxorubicin|fluorouracil|gemcitabine|pemetrexed',
    'immune':r'rheumat|psoria|arthritis|spondyli|lupus|colitis|crohn|atopic|eczema|spondylo|dermatitis|urticaria|ankylosing|autoimmune',
    'skin':r'psoria|acne|atopic|dermat|alopecia|eczema|urticaria|hidradenitis|pruritus|rosacea',
    'arthritis':r'rheumatoid|psoriatic arthritis|spondyl|rheumatica',
    'gi':r'crohn|colitis|inflammatory bowel|irritable bowel|constipation|gastroeso',
    'pulm':r'asthma|copd|pulmonary|bronchi|airway|respiratory|cystic fibrosis',
    'lung':r'asthma|copd|obstructive pulmonary',
    'cardio':r'cardiac|myocardial|artery|atrial|cardiovascular|heart|thrombo|stroke|embolism|coronary|vascular disease|peripheral arter|acute coronary',
    'diabetes':r'diabet|glyc[ea]|insulin|glucose|hba1c',
    'type2':r'type (?:2|ii) diab|diabetes mellitus, type 2|\bt2dm',
    'metabolic':r'hypertension|cholesterol|hyperlip|dyslip|lipid|obes|weight|high blood pressure|hyperchol|ldl',
    'renal':r'renal|kidney|dialysis|nephro',
    'liver':r'cirrhosis|hepatic|hepatitis|steatohepatitis|liver',
    'psych':r'depressi|schizoph|bipolar|psychosis|psychotic|anxiety|attention deficit|suicid|psychiatr|alcohol|autism|behavio',
    'neuro':r'alzheimer|parkinson|dementia|cognitive|amyotrophic|huntington|neuropath|traumatic brain',
    'ms':r'multiple sclerosis|epilep|migraine|seizure',
    'pain':r'pain|osteoarthr|analgesi|fibromyalgia|opioid|neuropath',
    'infectious':r'infection|infected|vaccine|influenza|hepatitis|immunodeficiency|\bhiv|\bhcv|viral|virus|bacter|pneumoni|covid|immuni[sz]ation',
    'vacc':r'vaccine|vaccination|immunogenicity|immuni[sz]ation',
    'viral':r'hepatitis c|\bhcv|\bhiv|human immunodeficiency|antiretroviral',
    'eye':r'glaucoma|macular|retina|ocular|ophthal|eye|vision',
    'children':r'pediatric|paediatric|adolescent|children|infant|newborn',
    'women':r'women|menopaus|uterine|endometri|pregnan|contracept',
    'cvd':r'cardiovascular (?:outcome|event|risk|disease|death|safety)|heart failure|myocardial infarction|acute coronary|stroke|death|mortality',
    'hard':r'survival|death|mortality|hospitali[sz]|progression[- ]free|exacerbation|relapse prevention|preventi\w* (?:of )?(?:stroke|major|cardio)|cardiovascular (?:outcome|event|safety)|morbidity',
    'surrogate':r'ldl|cholesterol|weight loss|body weight|glucose|glyc[ea]|blood pressure|hemoglobin|hba1c|triglyceride|fev1|lung function|viral load|insulin|bone mineral density|lipid[- ]lowering',
}
DESIGN = {
    'efficacy':r'efficacy|effective|effectiveness', 'safety':r'safety', 'safetyeff':r'safety (?:and|&) (?:the )?efficacy',
    'tolerability':r'tolerabil', 'pk':r'pharmacokin|pharmacodyn|bioequiv|bioavail|\bpk\b',
    'dose':r'dose[- ]?(?:finding|ranging|response|escalation|range|escalating|titration)|(?:different|multiple|two|three|four|various|several) doses',
    'dosing':r'\b(?:mg|ug|mcg|µg|milligram|tablet|dose|dosage|once[- ]daily)\b',
    'placebo':r'placebo', 'blind':r'(?:double|triple)[- ]?(?:blind|mask)', 'open':r'open[- ]label',
    'versus':r'\b(?:vs|versus|compared? (?:with|to)|comparison of|comparing)\b',
    'active':r'active[- ](?:control|compar)|head[- ]to[- ]head|standard (?:treatment|care)|standard of care|investigator.?s choice|physician.?s choice',
    'noninf':r'non[- ]?inferior|equivalence', 'superior':r'superior',
    'combo':r'combination|combin(?:ed|ing) with|plus|\+|add[- ]on|adjunct|added to|concomitan|with or without',
    'add':r'add[- ]on|added to|adjunct|inadequate|insufficient|uncontrolled|not (?:well |adequately )?controlled|despite|inadequately controlled',
    'maint':r'maintenance|induction|switch', 'extension':r'extension|long[- ]term|follow[- ]?up|roll[- ]?over|continuation',
    'poc':r'pilot|proof[- ]of[- ]concept|feasibility|exploratory', 'multic':r'multi[- ]?(?:cent|national|country)|international|global',
    'severe':r'moderate[- ]|severe|chronic|persistent', 'healthy':r'healthy (?:volunt|subject|adult|partici)',
    'control':r'control(?:led)?', 'random':r'randomi[sz]', 'title_parallel':r'parallel',
    'code':r'\b[a-z]{1,6}[- ]?\d{3,}\w*\b', 'name':r'\b\w{3,}(?:mab|nib|cept|tide|gliflozin|gliptin|statin|vir|previr|cyclin|azole|navir|parin|afil|pril|sartan|terol|sonide|glutide|caine|ximab|lukast|oxetine|floxacin|olol|tinib|ibant|limus|platin|taxel)\b',
    'mab':r'\w{3,}(?:mab|cept)\b|monoclonal|antibod', 'nib':r'\w{3,}nib\b|kinase inhibitor',
    'diamed':r'\w+(?:gliflozin|gliptin|glutide|statin)\b|insulin|metformin|sglt|glp[- ]?1',
    'biologic':r'\w{3,}(?:zumab|umab|ximab|cept|tinib)\b|interleukin|anti[- ]?tnf|jak inhibitor',
    'brand':r'®|™', 'duration':r'\b\d+[- ]?(?:weeks?|months?|years?|days?)\b',
}
STOP = r'\b(?:futil\w*|discontinued (?:early|due to)|terminat(?:ed|ion) (?:early|due|because|of the study)|(?:early|premature) (?:discontinuation|closure|terminat\w*|stopp\w*)|prematurely (?:stopped|closed|terminated)|halted|stopped (?:prematurely|early|due)|lack of efficacy|sponsor decision|sponsor decided|slow (?:accrual|enrollment|recruitment)|insufficient enrollment|low accrual)\b'


def pattern(series, regex):
    return series.str.contains(regex, regex=True, na=False)


def text_features(s):
    title = (s.brief_title.fillna('')+' ; '+s.official_title.fillna('')).str.lower()
    topic = (title + ' ; ' + s.condition.str.lower())
    base = s.baseline_population.fillna('').str.lower()
    abstract = s.brief_summaries.fillna('').str.lower()
    f = {}
    for k,pat in DISEASE.items():
        f[k] = pattern(topic,pat)
    for k,pat in DESIGN.items():
        f[k] = pattern(title,pat)
    for k in ['hard','placebo','noninf','superior','active','surrogate','versus','combo','efficacy','maint','name','code','dose']:
        f['abs_'+k] = pattern(abstract,(DISEASE|DESIGN)[k])
    for k,pat in {'rand':'random', 'full':'full analysis|intent|itt', 'treated':'treat|one dose|1 dose',
                  'eligible':'eligible|exclu|evaluable', 'safe':'safety', 'num':r'\d{2,}', 'result':'result|significan|analys',
                  'perprot':'per[- ]protocol|completed', 'all':'all ', 'end':'stop|terminat|discontinu|withdraw|died|no data'}.items():
        f['base_'+k] = pattern(base, pat)
    f['early'] = pattern(abstract+' '+base+' '+s.detailed_descriptions.fillna('').str.lower().str[-3000:],STOP)
    f['covid'] = pattern(title,'covid|sars-cov|coronavirus')
    f['independent'] = pattern(abstract, 'interim analys|independent data|monitoring committee|dsmb')
    f['cancer'] &= ~pattern(topic, r'glaucoma') | pattern(topic,'cancer')
    f['ab_past'] = pattern(abstract, r'\b(?:was|were|had|has been|have been)\b')
    f['ab_future'] = pattern(abstract, r'\b(?:will|shall|plan to)\b')
    f['pbo_only'] = (f['placebo']|f['abs_placebo']) & ~(f['active']|f['abs_active'])
    f['head'] = (f['versus']|f['abs_versus']) & ~(f['placebo']|f['abs_placebo'])
    f['addplacebo'] = (f['add']|f['combo']) & f['pbo_only']
    f['ab_neg'] = pattern(abstract, r'not (?:demonstrated|shown|effective|meet)|no (?:benefit|significant|difference)|unsuccessful')
    for name in ['baseline_population','brief_summaries','brief_title','official_title','detailed_descriptions',
                 'criteria','acronym','source','masking_description','intervention_model_description','condition','intervention']:
        f['len_'+name] = s[name].str.len().fillna(0)
    for name in ['condition','intervention']:
        f['num_'+name] = s[name].str.count(';')+s[name].ne('')
    f['base'] = s.baseline_population.notna()
    f['enroll_mentioned'] = pd.Series([str(int(n)) in text for n,text in zip(s.enrollment.fillna(0),base)], index=s.index)
    for key,text in [('title',title),('abstract',abstract)]:
        # Longest prospective treatment/follow-up duration mentioned.
        dur = re.compile(r'\b(\d{1,3})[ -]?(day|week|month|year)s?\b|\b(day|week|month|year) (\d{1,3})\b')
        mul = dict(day=1,week=7,month=30,year=365)
        f[key+'_days'] = text.map(lambda x:max([0]+[int(a or d)*mul[b or c] for a,b,c,d in dur.findall(x)]))
    return pd.DataFrame(f,index=s.index).astype('float32')


def study_features(s):
    f = {}
    for name in ['enrollment','number_of_arms','number_of_groups','nfac','nu','max_rep','ncountries','nstates','pctUS','anyUS',
                 'pctJapan','pctAsia','pctEur','avnamelen','genericfac','nsponsor','nindustry','nnih']:
        f[name] = s[name]
    arms = s.number_of_arms.fillna(s.number_of_groups).fillna(1).clip(lower=1)
    f['per_arm'] = s.enrollment/arms
    f['per_site'] = s.enrollment/s.nfac.clip(lower=1)
    f['per_site_arm'] = f['per_site']/arms
    f['sites_arm'] = s.nfac/arms
    f['per_country'] = s.enrollment/s.ncountries.clip(lower=1)
    f['repeat'] = s.nu/s.nfac.clip(lower=1)
    f['maxw'] = s.max_rep/s.nfac.clip(lower=1)
    f['round'] = s.enrollment.mod(10)==0
    f['divarm'] = s.enrollment.mod(arms)==0
    f['start_year'] = s.start_date.dt.year
    f['start_day'] = ~s.start_date.dt.is_month_end & ~s.start_date.dt.is_month_start
    f['phase'] = s.phase.map({'Phase 1':1,'Early Phase 1':.5,'Phase 1/Phase 2':1.5,'Phase 2':2,
                              'Phase 2/Phase 3':2.5,'Phase 3':3,'Phase 4':4,'Not Applicable':0}).fillna(-1)
    f['mask'] = s.masking.map({'None (Open Label)':0,'Single':1,'Double':2,'Triple':3,'Quadruple':4}).fillna(-1)
    f['p3'] = f['phase']==3
    f['p2'] = f['phase'].between(1.5,2)
    f['ind'] = s.source_class=='INDUSTRY'
    f['p3ind'] = f['p3'] & f['ind']
    f['p4ind'] = (f['phase']==4)&f['ind']
    f['many_arms'] = arms>3
    f['two_arms'] = arms==2
    f['actual'] = s.enrollment_type=='Actual'
    f['primary'] = s.primary_purpose.map({'Treatment':1,'Prevention':2,'Supportive Care':3,'Diagnostic':4,'Basic Science':5}).fillna(0)
    f['randomized'] = s.allocation=='Randomized'
    f['parallel'] = s.intervention_model=='Parallel Assignment'
    f['crossover'] = s.intervention_model=='Crossover Assignment'
    f['single'] = s.intervention_model=='Single Group Assignment'
    f['interventional'] = s.study_type=='Interventional'
    f['healthy_v'] = s.healthy_volunteers=='Accepts Healthy Volunteers'
    f['gender'] = s.gender.map({'All':0,'Female':1,'Male':2})
    f['ipd'] = s.plan_to_share_ipd.map({'Yes':1,'No':-1,'Undecided':-2}).fillna(0)
    f['baseline_unit'] = s.baseline_type_units_analyzed.notna()
    for name in ['adult','child','older_adult','has_dmc','is_fda_regulated_drug','is_fda_regulated_device',
                 'is_unapproved_device','is_us_export','subject_masked','investigator_masked','outcomes_assessor_masked']:
        f[name] = s[name].map({'t':1,'f':-1}).fillna(0)
    for name in ['minimum_age','maximum_age']:
        f[name] = s[name].str.extract(r'(\d+)',expand=False).astype('float32')
    return pd.DataFrame(f,index=s.index).astype('float32')


def static_features(s, jobs=8):
    import multiprocessing as mp
    a = study_features(s)
    if jobs > 1:
        fields = ['brief_title','official_title','condition','intervention','baseline_population','brief_summaries',
                  'detailed_descriptions','criteria','acronym','source','masking_description','intervention_model_description','enrollment']
        with mp.get_context('fork').Pool(jobs) as pool:
            parts = [s.loc[i,fields] for i in np.array_split(s.index.to_numpy(),jobs*4)]
            b = pd.concat(pool.map(text_features,parts))
    else:
        b = text_features(s)
    return pd.concat([a,b],axis=1)
