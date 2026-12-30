"""Conservative, study-local calibration in a few sparse clinical settings."""
import numpy as np
import pandas as pd
from features import clean, flags


def signals(x):
    title=clean(x.brief_title)+' | '+clean(x.official_title)
    core=title+' | '+clean(x.condition)
    inc=clean(x.criteria).str.split(r'exclusion|exclude[ds] |not eligible',n=1,regex=True).str[0].str[:1800]
    pop=inc+' | '+clean(x.population).str[:1000]+' | '+clean(x.baseline_population)
    summary=clean(x.brief_summaries)
    extra=pop+' | '+summary
    s=flags(extra,{
        'acute_arrest':r'\bohca\b|(?:out of hospital|prehospital|in hospital|post) (?:cardiac )?arrest|cardiopulmonary resuscitation|\bcpr\b|emergency medical services|resuscitated from|return of spontaneous circulation|\brosc\b',
        'deaths':r'\bdeaths?\b|\bdied\b|mortality|deceased|vital status|survival status|survival rate|\bfatal\b|fatality|decedent|stillbirth',
        'allcause':r'all cause (?:mortality|death)|overall mortality|survival status|vital status|(?:day|hospital|total|month|year) mortality|censor.{0,90}\b(?:die[ds]?|death)|\bdied .{0,30}(?:follow|period)',
        'intensive':r'mechanical(?:ly)? ventilat|icu patients|patients admitted to (?:the )?icu|critically ill|intubated|septic shock',
        'oxygen':r'supplemental oxygen|requiring oxygen|requiring hospital|respiratory (?:distress|failure)|severe pneumonia|severe covid|covid 19 pneumonia|oxygen therapy',
        'resident_pop':r'nursing home residents?|care home residents?|skilled nursing|long stay residents?|nursing facilities',
        'cv_med':r'cardiovascular (?:mortality|events?|outcomes?|disease)|coronary heart disease|coronary artery disease|major cardiac events?|atherosclero|myocardial infarction|history of stroke|heart failure',
        'severe_inpt':r'invasive (?:mechanical )?ventilation|mechanically ventilated|severe acute respiratory distress|intubated|vasopressor support',
        'outpatients':r'out ?patients?|non ?hospitali[sz]ed|not hospitali[sz]ed|mild to moderate|ambulatory|not requiring (?:hospital|oxygen)|not currently hospitali[sz]ed',
    })
    s.update(flags(core,{
        'residential':r'nursing home|residential care|long term care facilit|end of life|hospice|skilled nursing|care home',
        'acute_care':r'emergency (?:care|room|department)|hospitali[sz]ed|acute care|hospital admission|intubation|perioperative|intraoperative|acute kidney injur',
        'older':r'frail|elders\b|geriatric|older (?:adult|people)|elderly|seniors',
        'cardio_device':r'cardiac rhythm|cardiac resynchroni|endovascular|pacing lead|ventricular assist|defibrillat|coronary stent|transcatheter|heart valve|aortic|mitral|eluting stent|peripheral arter|ventricular lead',
        'thrombotic':r'thrombo|anticoag|clopidogrel|apixaban|ticagrelor|rivaroxaban|edoxaban|dabigatran|aspirin|warfarin|antiplatelet|platelet inhib|transient ischemic|\btia\b|dapt',
        'specific_prevention':r'(?:post|pre) ?exposure|prevent(?:ing|ion of) (?:infection|covid|sars cov|coronavirus)|uninfected|health ?care (?:workers?|personnel)|healthy',
        'prevents':r'screening|health promotion|health insurance|smoking|tobacco|vaccination rate|survey|healthy|staff|employees?|workers?|providers?',
        'ohca':r'out of hospital cardiac arrest|out hospital cardiac arrest|\bohca\b|cardiopulmonary resuscitation|dispatcher|\bcpr\b',
        'cardiac_device':r'implant|pacemaker|defibrillator|resynchroni|cardiac leads?|ventricular assist|\bicd\b|crt d',
        'cv_short':r'acute heart failure|\bahf\b|thromboembol|post ?discharge|post hospital|hospitali[sz]ed|acute ischemic stroke|anticoagulant|cardioversion',
        'cv_chron':r'major (?:adverse )?(?:cardio)?vascular|major cardiovascular|cardiovascular (?:events?|outcomes?|risk|effects)|coronary events|major adverse cardiac|\bcv (?:risk|outcomes?|events?)|renal outcomes|cardiovascular safety|macrovascular',
        'lipids':r'pcsk|hypercholesterol|lipid lowering|ldl |cholesterol',
        'preg':r'pregnan|materna|birth|baby|babies|newborn|\binfants?\b|perinatal|\bmother|neonat|stillbirth|fetal|children|childhood',
        'pedsdeath':r'\bdeath|mortality|stillbirth|survival',
        'critical':r'intensive care|critical care|critically ill|\bicu\b|septic shock|sepsis|acute respiratory distress|respiratory failure|mechanical(?:ly)? ventilat|severe trauma|emergency intubation',
        'immunocomp':r'cancer|leukem|malignan|immunocomprom|transplant|myelom|carcinoma|lymphoma|\bhiv\b|immunosuppress|neoplasm',
        'admin':r'education|internet|mobile|\bapp\b|counsel|telehealth|portal|digital|survey|reminder|messag|communicat|uptake|social media|vaccine hesitancy|health records|screening|predictor|knowledge|attitudes|questionnaire',
        'severe_covid':r'(?:severe|critical) (?:covid|coronavirus|pneumonia)|acute respiratory distress|hypox|severe (?:acute respiratory )?(?:sars cov|disease)',
        'covid_mixed':r'mild (?:to|and|or) moderate|non ?hospital|mild (?:covid|sars|coronavirus)|out ?patients?',
        'health_message':r'text messag|reminders?|messaging|nudg(?:e|ing)|communication campaign|patient portal|email|vaccine (?:confidence|hesitancy|uptake)|increase vaccination|vaccination rate',
    }))
    return pd.DataFrame(s,index=x.index)


def adjusted(x,z,p,s=None, trace=False):
    """All blending here is on *rates*. No normalization across studies."""
    if s is None:s=signals(x)
    e=z.enroll.astype(float);r=pd.Series(p,index=x.index)/e
    b=z>0
    act=b.interventional; ind=b.industry; drug=b.drug
    age=z.study_age+.45
    masks={}
    def blend(label,mask,target,weight=1.):
        masks[label]=mask
        r.loc[mask]=(r+weight*(target-r)).loc[mask]
    def floor(label,mask,target,weight=1.):
        blend(label,mask,np.maximum(target,r),weight)
    # Very large data sets, often a database / claims analysis or a
    # cluster trial with little individual safety monitoring. Even a small
    # spurious predicted rate can get magnified unreasonably.
    sparse=(~act | (~drug & ~b.is_fda_regulated_device)) & (z.num_facility<25)
    lowmon=~(b.mort_title|b.mort_ep|s.allcause|b.arrest_pop|b.nursing|s.critical)
    blend('limit',sparse&lowmon&(e>11000),r*(11000/e).clip(upper=1))
    blend('scale',sparse&lowmon&(e>50000)&(~act|s.admin),0.)
    blend('health_message',s.health_message & lowmon & (e>8000) & ~s.deaths,0.)
    # Long multicentre cardiovascular outcome trials. The observed cohort
    # typically has a high baseline hazard of hospitalization. Use the
    # elapsed trial time as a proxy for exposure, not trial size alone.
    large_drug=ind&drug&(e>=1800)&(z.phase>=2)&~(b.vaccine_pop|b.onc_rx|b.covid|s.admin)
    cardio=(b.cv_outcomes|s.cv_chron|b.cv|(b.cvd&b.thrombotic))
    short=(s.cv_short | ((z.follow_text>0)&(z.follow_text<=.57)&b.thrombotic)) & ~s.cv_chron
    chronic=large_drug & (cardio | (b.diabetes&b.kidney)) & ~short
    exposure=(.67*age-.22).clip(.4,6)
    hz=np.select([b.kidney,b.diabetes,s.lipids],[.19,.135,.09],.107)
    ref=1-np.exp(-hz*exposure)+.018*exposure
    blend('vascular',chronic & ~b.sick_cv,ref,.58)
    hf=large_drug & (b.hf_title | (b.hf & b.cvhigh)) & ~(s.cv_short|b.thrombotic)
    ref=1-np.exp(-.37*exposure) + 1-np.exp(-.115*exposure)
    blend('hf',hf,ref,.54)
    blend('renal',large_drug&b.kidney_fail&~s.cv_short,1-np.exp(-.43*exposure)+1-np.exp(-.12*exposure),.52)
    blend('acute',large_drug&short&cardio,np.where(b.hf_title,.29,.12),.55)
    # Academic antithrombotic endpoint trials often have short individual
    # exposure or selective event ascertainment despite long recruitment.
    bleed=act&~ind&s.thrombotic&(b.cvd|s.cv_med)&~(b.onc_rx|b.icu|b.hf)&(e>1400)
    blend('clot',bleed,np.minimum(.128,r),.60)
    # Active cardiac implant follow-up and high-risk renal populations.
    devices=ind & s.cardio_device & ~drug & (z.num_facility>=20)&(age>2)&(e>=400)
    floor('implants',devices,(.096*(age-1.)).clip(.16,.56),.52)
    # Long cardiovascular outcome/prevention studies in older adults.
    elder=act & (e>=1200)&(e<=50000)&(age>2)&(z.min_age>=50)&~(b.vaccine_pop|b.onc_rx|s.admin|b.pk|s.prevents)
    floor('elder',elder&((s.older&drug)|(b.cvd_score&(drug|b.has_dmc))), (.058*age).clip(.1,.34),.75)
    # An immunization trial in healthy volunteers is quite distinct from
    # the treatment of the disease whose name appears in its MeSH tags.
    vacc=b.vaccine_pop&act&drug&~s.immunocomp&~s.admin
    vtime=(.58*age).clip(.45,4.5)
    vhz=np.select([z.min_age>=60,z.min_age>=50,(z.max_age<4)&(z.min_age<1)],[.077,.052,.054],.023)
    blend('vaccine',vacc&(e>2000)&~(b.sick_cv|b.frail_pop|b.maternal)&(age<3),vhz*vtime,.40)
    # Very different background event surveillance when an *existing*
    # vaccine is compared in an investigator-led trial.
    blend('vac_acad',vacc&~ind&(z.phase>=4)&(e>1000)&(age>1),np.minimum(r,.125),.6)
    # Critical care, and cardiac arrest in particular. A trial enrolling
    # people at resuscitation can record a very high rate irrespective of
    # drug, sponsor, enrolment setting and short duration.
    high=b.arrest_pop & (s.ohca|s.acute_arrest) & ~s.cardiac_device & ~(b.healthy_vol&s.prevents)
    floor('arrest',high,np.where(s.ohca,.96,.78))
    critical=s.critical & (s.intensive|s.deaths)& ~b.covid & ~s.admin
    floor('icu',critical & (drug|s.severe_inpt), np.where(ind&drug,.39,.17),.6)
    clinical=act&(e>=1000)&~(s.admin|b.vaccine_pop|b.covid|b.healthy_vol|b.technology|s.prevents)
    floor('acute_care',clinical & s.acute_care & (s.deaths|s.intensive|b.hosp_pop),.065,.8)
    # If deaths are an explicit endpoint this is different from the many
    # routine health-services / observational studies with all-zero reporting.
    childmort=act&(s.preg|(z.max_age<=15))&s.pedsdeath&(e>3000)&~s.immunocomp
    floor('childmort',childmort,.042)
    floor('aged',act & (s.residential|s.resident_pop) & ~s.prevents & (e>500) & (age>1),.115)
    mort=~act & (s.allcause|b.mort_title) & (e>800)&~s.admin
    floor('mort',mort,np.where(b.copd|b.kidney|b.cvd|b.hosp|b.frail_pop,.043,.018)*(40000/e).clip(upper=1))
    # Large registries with serious chronic illness. Give some weight to
    # a background death rate where the text actually mentions deaths.
    registry=ind&~act&(e>=900)&(z.num_facility>=15)&~(b.technology|s.prevents)
    floor('registry',registry & s.deaths & (b.frail_pop|b.onc_rx|b.sick_cv|b.fibrosis),np.where(b.onc_rx,.26,.092),.7)
    # New indication: COVID. Little training coverage of longer trials.
    # Separate hospitalized, critically ill, community cases, vaccines,
    # prophylaxis and non-medical studies of the pandemic.
    cov=b.covid & act & ~s.admin & ~b.onc_rx
    rx=cov & (drug|b.is_fda_regulated_drug|b.cov_rx)
    preventive=s.specific_prevention|(b.cov_pre&~b.hosp&~s.oxygen)
    # 'Severe acute respiratory syndrome coronavirus' can be a pathogen
    # name, not a severity assessment. Prefer explicit admission evidence.
    hospital=(b.hosp|b.hosp_pop|s.oxygen|s.severe_covid|b.icu) & ~b.outpt
    comm=s.covid_mixed|b.outpt|(s.outpatients&~hospital)
    inpt=rx & ~comm & hospital & ~b.vaccine_pop & ~preventive
    severity=np.select([s.critical|b.icu, s.severe_covid|b.resp_pop|s.oxygen,ind],[.55,.335,.28],.22)
    blend('inpt',inpt,severity,.60)
    blend('community',rx & comm & ~preventive & ~b.vaccine_pop,np.where(b.severe|b.inc_risk,.047,.024),.6)
    blend('prevent',rx & preventive & ~b.vaccine_pop & ~b.hosp & ~b.icu,np.where(ind,.013,.008),.6)
    blend('unknown',rx&~(inpt|comm|preventive|b.vaccine_pop)&~b.icu,np.where(ind,.08,.04),.35)
    blend('covvac',cov & vacc, (.014*age.clip(.65,1.35))*np.where(z.min_age>=55,2.,1.),.78)
    # Limit only extrapolations far outside the scale of a prospective
    # interventional trial. Round to the count grid.
    out=(e*r.clip(lower=0)).clip(upper=30000).round()
    if trace:return out,pd.DataFrame(masks,index=x.index)
    return out
