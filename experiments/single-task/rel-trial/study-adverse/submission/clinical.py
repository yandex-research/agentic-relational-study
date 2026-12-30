"""Clinical priors. These are scores/features, not estimates of clinical effects.

The main ingredients are how sick the study population is, whether an event may
occur immediately (e.g. critical care), length of subject follow-up, and how
much of that follow-up is likely to involve active safety monitoring.
"""
import numpy as np
import pandas as pd
from features import clean, flags


def priors(x, f):
    core = clean(x.brief_title)+' | '+clean(x.official_title)+' | '+clean(x.condition)
    t = clean(x.brief_title)+' | '+clean(x.official_title)
    extra = clean(x.brief_summaries).str[:2000]+' | '+clean(x.criteria).str.split(r'exclusion|exclude[ds] |not eligible',n=1,regex=True).str[0].str[:1800]
    h=flags(core,{
        'nursing':r'nursing home|residential care|long term care facilit|end of life|hospice|skilled nursing',
        'hosp':r'\bhospitali[sz]|\binpatients?\b|\bin patients admitted|admission|acute care|discharge|intensive care|hospital acquired|hospital stay|hospital mortality|critically ill|in hospital|in patient care',
        'resp':r'severe (?:acute respiratory|pneumonia)|pneumonia|respiratory failure|acute lung injury|critically ill|\bards\b|invasive ventilation|hypox',
        'outpt':r'\bout ?patient|non ?hospital|ambulatory|not hospital|mild to moderate|mild cases|mild disease|mild covid|mild symptoms|asymptomatic|community dwelling|at home|early covid|mild or moderate',
        'preexposure':r'contacts?\b|exposure|prophyl|healthcare workers|health care workers|postexposure|preexposure',
        'severe_cv':r'cardiac resynchroni|ventricular assist|defibrill|aortic valve|aortic stenosis|mitral|tricuspid|ventricular tachycardia|sudden cardiac|\bicd\b|\bcrt\b|ejection fraction|aortic aneurysm|decompensat|acute heart failure|\btav[ri]\b',
        'acute_cv':r'acute (?:heart|myocardial|coronary|stroke|ischemic|ischaemic)|decompensat|unstable angina|post myocardial|\bstemi\b|hospitali[sz]ed|intracerebral|acute infarct',
        'infancy':r'neonat|neonate|newborn|preterm|prematur|infants|babies',
        'elder':r'elderly|elders\b|older (?:adult|people|patient|men|women)|geriatric|the aged|frail|senior|nursing home|advanced age|osteoporos|dementia',
        'maternal':r'pregnan|materna|postpartum|birth|\bmother|preterm|gestation|obstetric|perinatal|\blabor\b',
        'eye_ret':r'macular|diabetic retin|retinal vein|\bamd\b',
        'lowrisk':r'dental|tooth|oral health|acne|myopia|wound heal|discomfort|dermatitis|dry eye|contact lens|constipat|wrinkle|rhinitis|\bhair|migraine|allergic|refractive|ocular surface|acupuncture|adhd|attention deficit|insomnia|birth control|erectile|colonoscop|healthy|contracept|smok|vaping|analgesi|an[ae]esthe|cataract|\byoga|weight loss',
        'imaging':r'\bpet\b|\bmri\b|imaging|tracer|tomograph|assay|radiolabel|biomarker|\bct scan|magnetic resonance|diagnos(?:tic|is)|detection|screening|biopsy|mammogr',
        'terminal':r'malignant glioma|pancreatic (?:adenocarcinoma|cancer|neoplasm)|hepatocellular|\bhcc\b|\bgbm\b|glioblast|mesothelioma|small cell lung|gastric (?:cancer|adenocarcinoma)|stomach neoplasm|esophageal (?:cancer|carcinoma)|extensive stage',
        'lower_onc':r'adjuvant|(?:following|after) surgery|early stage|resected|localized|resectable|remission|disease free|non ?metasta|early breast|prevention|ductal carcinoma|carcinoma in situ|prostate specific|low risk|non muscle invasive|locally confined|skin neoplasm|basal cell|thyroid',
        'stage4':r'metasta|advanced|refractory|unresect|recurren|inoperable|stage (?:iv|4)\b|treatment resistant|previously treated|pretreated|palliative|failed|progressed|salvage|resistant prostate|second line|third line|extensive stage|castration|late stage|progressive',
        'liver_sev':r'cirrhosis|liver failure|hepatic encephalopathy|varices|hepatorenal',
        'als':r'amyotrophic|motor neurone?|\bals\b|muscular atrophy',
        'health_data':r'medical (?:records?|claims)|claims|database|data base|based on (?:health|administrative)|data analysis|health insurance|administrative data|retrospective|treatment pattern|utilization|health record|questionnaire',
        'postmarketing':r'drug use|drug use result|use results|usage|surveillance|post ?market|special (?:drug|survey)|\bpms\b|routine practice|routine clinical|routine medical|daily practice',
        'technology':r'digital|online|social media|\bapp\b|mobile|phone|telehealth|portal|e mail|mailing|letters|reminder|text messag|messaging|internet|tobacco|vaping|smoking|wearable|web based|smartwatch|watch based|nudg|attendance|uptake|communicat|survey|health information|vaccination rate',
    })
    h.update(flags(extra,{
        'hosp_pop':r'critically ill|admitted|acute care|hospitali[sz]ed|inpatient|after discharge|in hospital|mechanical ventilation|hospital admission|intensive care unit',
        'composite':r'all cause|major adverse|cardiovascular event|cardiovascular outcome|heart failure hospitalization|cardiovascular death|time to (?:first|death)|\bmace\b|major vascular|cardiovascular mortality|composite (?:of|end)',
        'mort_ep':r'all cause mortality|mortality rate|death rate|risk of death|reduce mortality|survival rate|overall survival|in hospital mortality|day mortality|end of life',
        'cvhigh':r'ejection fraction|\blvef|\bnyha\b|functional class|hemodialysis|haemodialysis|on dialysis',
        'terminal_pop':r'terminal|hospice|end of life|advanced illness|nursing home|palliative care',
        'active_safety':r'safety (?:and|of|profile)|safety (?:study|evaluation)|adverse event|safety data|tolerability',
        'resp_pop':r'supplemental oxygen|requiring oxygen|requiring hospital|respiratory (?:distress|failure)|severe pneumonia|severe covid|covid 19 pneumonia|oxygen therapy',
    }))
    h.update(flags(t,{
        'cpr':r'cardiac arrest|heart arrest|cardiopulmonary resuscitation|\bcpr\b|\bohca\b',
        'covid_title':r'covid|sars cov|coronavirus|2019 ncov|cov 2\b',
        'onc_title':r'cancer|carcin|malignan|lymphoma|leuk[ae]|leukaemia|myelo|neoplasm|sarcoma|tumou?r|oncolog|glioma|glioblast|melanoma|\bnsclc|\baml\b|\bcll\b|mesothelioma|blastoma|sclc\b',
        'vacc_title':r'vaccin|immuni[zs]ation|immunogenicity|immuni[sz]e|booster dose',
        'mort_title':r'\bdeath|mortality|survival|morbidity|fatal',
        'hf_title':r'heart failure|cardiac failure|\bhf(?:p|r)?(?:ef)?\b|\bchf\b|cardiomyopathy|ejection fraction',
    }))
    h=pd.DataFrame(h,index=x.index)
    b=f>0
    age=f.study_age+.45
    ind=b.industry; drug=b.drug
    act=b.interventional
    well=h.lowrisk|b.healthy|b.pain|b.behavior|b.psoriasis|b.asthma
    outcome=b.cv|h.composite|b.death|b.inc_mortality|b.events
    cvd=b.cvd | h.composite | ((b.inc_cv|b.desc_cv)&(b.diabetes|b.kidney|b.metabolic|b.thrombotic))
    frail=h.elder | (f.min_age>=60) | b.frail
    onc=b.cancer | h.onc_title | (b.crit_ecog&(b.inc_chemo|b.int_chemo|b.inc_metastatic|b.crit_cancer))
    treated=drug|b.int_checkpoint|b.int_chemo|b.inc_chemo|b.int_nib|b.int_mab|b.crit_ecog|b.primary_purpose_Treatment
    onc_rx=onc & treated & ~(b.behavior&~drug) & ~(h.imaging&~(b.crit_ecog|b.inc_chemo|b.int_chemo))
    late=(h.stage4|b.inc_metastatic|b.solid|b.int_checkpoint)&~h.lower_onc
    poor=(b.lung|h.terminal|b.pancreas|b.solid)&~h.lower_onc
    esrd=b.dialysis|(b.anemia&b.kidney)|(b.inc_esrd&b.kidney&h.cvhigh)
    sick_cv=b.hf|h.severe_cv|b.valve|(b.inc_hf & h.cvhigh)
    vaccine=h.vacc_title & ~onc_rx
    cov=h.covid_title|b.covid
    arrest=h.cpr | (b.arrest & ~h.severe_cv)
    intensive=b.sepsis | (h.resp & b.inc_sepsis)
    monitor=(ind|b.any_industry|b.any_nih|(f.num_facility>=5)|b.has_dmc)
    trial=(drug|b.is_fda_regulated_device|b.is_fda_regulated_drug|(ind & ~h.technology)|((f.num_facility>=8)&~b.behavior))
    # Approximate individual time at risk from trial age, study type and
    # any explicit subject time frames. A multi-year study can be a series
    # of very brief observations.
    extent=np.select([b.extension, (ind&outcome)|(f.num_facility>=150),ind,drug],[.67,.57,.45,.34],.24)
    horizon=age*extent
    follow=f.follow_text
    mix=np.select([(f.follow_title>0),(f.follow_summ>0),(f.follow_desc>0)],[.8,.53,.27],0.)
    subject_time=((1-mix)*horizon+mix*follow.clip(upper=age)).clip(.02,9)
    follow_long=horizon.clip(.1,7)
    # Rough annual hazards (with a separate contribution for studies of
    # acute conditions); these will be used only as features / priors.
    hz=pd.Series(.064,index=x.index); dz=pd.Series(.003,index=x.index)
    initial=pd.Series(0.,index=x.index); fatal=initial.copy()
    def risk(mask, s, d, a=0, m=0):
        hz[mask]=s; dz[mask]=d; initial[mask]=a; fatal[mask]=m
    risk(well,.035,.0008)
    risk((f.max_age<=55)|h.lowrisk|b.pk,.022,.0004)
    risk(b.hiv|b.hepatitis|b.mood|b.metabolic,.058,.003)
    risk(b.neuro|b.arthritis|b.diabetes,.09,.006)
    risk(b.bowel|b.copd|h.eye_ret,.145,.012)
    risk(frail|h.eye_ret,.135,.024)
    risk(b.kidney|cvd,.148,.025)
    risk(b.arrhythmia|b.mi|b.stroke|b.thrombotic,.167,.032)
    risk((b.cv|h.composite)&~(b.arrhythmia|b.stroke|b.hf),.116,.019)
    risk(b.device|h.acute_cv,.19,.038,.06,.008)
    risk(b.fibrosis|h.liver_sev|h.als,.25,.074,.05,.01)
    risk(sick_cv,.34,.094,.045,.02)
    risk(h.severe_cv|esrd,.40,.122,.075,.016)
    risk(b.valve,.31,.095,.24,.05)
    risk(h.nursing,.24,.19,.06,.05)
    risk(vaccine,.026,.0008)
    risk(vaccine&(frail|(f.min_age>=50)),.074,.009)
    risk(vaccine&(f.min_age<1)&b.peds,.052,.002,.023)
    risk(h.maternal&~b.peds,.06,.001,.04)
    risk(h.infancy&~vaccine,.10,.01,.07,.009)
    risk((h.hosp|h.hosp_pop)&~(sick_cv|esrd|b.valve|onc_rx|h.outpt|vaccine),.085,.025,.085,.043)
    risk((h.resp&~vaccine)|intensive,.10,.025,.155,.14)
    risk(b.transplant,.18,.042,.28,.025)
    risk(onc_rx,.105,.042,.13,.02)
    risk(onc_rx & (late|poor|b.heme|b.int_chemo),.145,.136,.235,.055)
    risk(onc_rx & late & ~b.heme,.138,.255,.255,.095)
    risk(onc_rx & (poor|(b.solid & late)),.168,.41,.275,.14)
    risk(onc_rx & h.terminal & late,.16,.51,.28,.21)
    risk(onc_rx & (b.transplant|b.aml),.215,.24,.415,.12)
    risk(arrest,.05,.02,.28,.76)
    # Fast acute trials need not be low risk. Distinguish the very different
    # COVID populations (prevention vs ambulatory vs hospital vs ICU).
    cov_rx=cov & ~vaccine & (drug|b.is_fda_regulated_drug|b.primary_purpose_Treatment|b.treatment) & ~h.technology
    cov_pre=cov & (vaccine|h.preexposure|b.primary_purpose_Prevention) & ~h.hosp & ~h.resp
    cov_in=cov_rx & (h.hosp|h.hosp_pop|h.resp_pop|h.resp|b.severe) & ~h.outpt & ~cov_pre
    risk(cov_rx,.02,.001,.065,.016)
    risk(cov_in,.02,.001,.188,.104)
    risk(cov_in & (h.resp|h.resp_pop),.02,.001,.23,.145)
    risk(cov_in & intensive,.02,.001,.31,.26)
    risk(cov_pre,.019,.0006)
    risk(cov_rx & h.outpt,.015,.001,.027,.003)
    horizon2=subject_time.where(~(onc_rx|sick_cv|esrd|b.transplant|((cvd|b.kidney)&outcome)),.35*subject_time+.65*follow_long)
    horizon2=horizon2.where(~(intensive|cov_in|arrest),.09)
    sr=1-(1-initial)*np.exp(-hz*horizon2)
    dr=1-(1-fatal)*np.exp(-dz*horizon2)
    # Noninterventional records, behavioral and pragmatic trials often do
    # not report SAEs. Even these can have mortality endpoints.
    smon=np.select([act&ind&trial,act&ind,act&drug&monitor,act&drug,act&trial,act&monitor,act,ind&(f.num_facility>=10),ind],
                   [1,.75,.70,.46,.58,.22,.07,.41,.146],.06)
    dmon=np.select([act&trial,act&monitor,act,ind&(f.num_facility>=10),ind],[.94,.72,.47,.70,.37],.25)
    suppress=(h.technology|h.health_data|b.service|b.behavior|h.imaging)&~(drug|b.is_fda_regulated_device|onc_rx|intensive|arrest)
    smon*=np.where(suppress,.13,1.)
    dmon*=np.where(suppress,.28,1.)
    dmon=np.where((h.mort_title|intensive|arrest|h.mort_ep)&~vaccine,1.,dmon)
    smon=np.where(arrest,.9,smon)
    mon=sr*smon+dr*dmon
    out={'onc':onc,'onc_rx':onc_rx,'advanced_onc':late&onc,'poor_onc':poor&onc,'kidney_fail':esrd,'sick_cv':sick_cv,
         'cvd_score':cvd,'cv_outcomes':cvd&outcome,'arrest_pop':arrest,'vaccine_pop':vaccine,'frail_pop':frail,
         'cov_rx':cov_rx,'cov_pre':cov_pre,'cov_in':cov_in,'icu':intensive,'monitor':monitor,'trial':trial,'suppress':suppress,
         'followup':subject_time,'subject_time':horizon2,'s_hazard':hz,'d_hazard':dz,'initial':initial,'fatal':fatal,
         's_prior':sr,'d_prior':dr,'total_prior':sr+dr,'smon':smon,'dmon':dmon,'expected_rate':mon,
         'reg_prior':sr*smon+dr*dmon*f.regime}
    return pd.concat([h,pd.DataFrame(out,index=x.index)],axis=1).astype('float32')
