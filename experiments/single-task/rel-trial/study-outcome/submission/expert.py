"""Domain priors: the likelihood of observing a small p-value is not the
same as the probability of clinical benefit. Distinguish mutable surrogate
endpoints, tests of within-person change, multiple testing, comparator,
publication bias, feasibility, and mature vs experimental mechanisms.

The numeric scores are heuristic covariates, not fitted clinical estimates.
"""
import re
import numpy as np
import pandas as pd
from clinical import clean

# look for proposed enrollment (as opposed to actual enrollment in studies)
NOUN=r'(?:male |female |eligible |healthy |adult |pediatric |additional |study |evaluable |consenting |total |consecutive |randomized |young |older |obese |[a-z]+ with )?(?:patients?|subjects?|participants?|adult[s]?|individuals?|volunteers?|veterans?|families|couples|people|adolescents?|children|women|infants?|men|students?|clients?)\b'
TARGET=re.compile(r'(?<![\d.])(\d{2,6})\s+'+NOUN)
PLAN=re.compile(r'(?:sample size|plan to (?:include|recruit|enroll|randomize)|recruitment goal|target accrual|target (?:sample|enrollment)|a total of|will (?:include|recruit|enrol|randomize)|aim to (?:include|recruit|enroll)|expected enrollment|up to|planned enrollment|approximately|n\s*=)\D{0,14}(\d{2,6})(?![\d.])')
PER=re.compile(r'(\d{2,5})\s*(?:'+NOUN+r'\s+)?(?:each|(?:in |for )?each (?:group|arm)|per (?:treatment |study )?(?:arm|group))\b')
DUR=re.compile(r'(?<![.\d])(\d{1,3})[ -]*(day|wk|week|month|year)s?\b')

def numbers(d):
    z=[]
    for r in d.fillna({'enrollment':0,'intervention_model_description':'','brief_title':'','official_title':'','detailed_descriptions':'','brief_summaries':''}).itertuples():
        n=max(r.enrollment,1)
        narm=max(int(r.number_of_arms) if pd.notna(r.number_of_arms) else 2,1)
        title=(r.brief_title+' '+(r.official_title or '')).lower()
        desc=((r.brief_summaries or '')+' '+(r.detailed_descriptions or '')+' '+(r.intervention_model_description or '')).lower()
        desc=re.sub(r'(?<=\d),(?=\d\d\d\b)','',desc)
        poss=set([int(v) for v in TARGET.findall(desc)]+[int(v) for v in PLAN.findall(desc)]+[int(v)*narm for v in PER.findall(desc)])
        poss=sorted(v for v in poss if .25*n<=v<=6*n and (not (1970<=v<=2030) or v==2000))
        total=min(poss,key=lambda v:abs(np.log(v/n))) if poss else 0
        dur=[float(v)*dict(day=1,wk=7,week=7,month=30,year=365)[u] for v,u in DUR.findall(title)]
        durd=[float(v)*dict(day=1,wk=7,week=7,month=30,year=365)[u] for v,u in DUR.findall(desc)]
        gap=(r.age+.5)*365-max(dur or [0])
        known=total>0
        z.append(dict(proposed=known,ntarget=total,actual_fraction=n/total if known else 1,meet_target=(known and n>=total*.95),
              under_target=(known and n<total*.8),exact_n=(total==n),ratio_max=n/max(poss) if known else 1,
              max_duration=max(dur or [0]),desc_duration=max(durd or [0]),nduration=len(dur)+len(durd),dur_margin=gap,
              enroll_month=n*30/max(gap,60),weekly=bool(re.search(r'once (?:a )?week|weekly|every \d+ weeks',title+' '+desc[:600])),
              within=bool(re.search(r'\bwithin (?:group|subject|patient)|pre post|at (?:the )?baseline.{0,30}and|paired|before and after|vs\.? baseline|from baseline|change (?:in|of)',desc))))
    return pd.DataFrame(z,index=d.index).astype('float32')


def priors(d,st,cl,src):
    # Profiles from the title are more specific than the long narrative,
    # which often contains background, negative examples and comparators.
    a=clean(d.brief_title)+' '+clean(d.official_title)
    t=a+' '+clean(d.brief_summaries)
    v={}
    def contains(s,pat):return s.str.contains(pat).values
    # Focus on objective endpoints as well as approved drug-class matches.
    more={
       'lipidlab': r'hypercholester|hyperlip|\bldl\b|\bhdl\b|cholesterol|lipoprotein|triglycer|dyslipid',
       'hormone': r'h[ae]+moglobin|\bhematocrit|hyperkal|hyperparathyr|hypogonad|testosterone|contracept|an[ae]+mia|iron deficien|uric acid|hyperuric|platelet count|hyponatremia|hyperphosph|ovulation|endocrine|growth hormone|thrombocytopeni|erythropoi',
       'sugar': r'hba1c|\ba1c\b|t2dm|type (?:2|ii) diab|glyc[ea]|blood glucose|glucose control|plasma glucose|insulin sensitivity',
       'weightloss':r'weight (?:loss|reduc|management)|body weight|\bobes|overweight',
       'bpcontrol':r'essential hypertension|systolic (?:blood|bp)|hypertensive subjects|blood pressure (?:reduc|lower|control)|lowering blood pressure',
       'surrogate':r'bone mineral|body composition|endocrine|intraocular pressure|bronchodila|\bfev|lung function|viral load|viral response|flow rate|seroconversion|neutralizing|antibody (?:tit|level|response)|\bsputum|nasal (?:air|patency)|diuresis|excretion|inhibition|titers?|plasma (?:concentration|level)|nutrient|absorption|\bmarker|\bbiomarker|\bmetabol|pharmacodynam|vascular function|exercise capacity|lesion count|visual acuity|\bthickness|vaccine response',
       'medtest':r'photo|imaging|magnetic resonance|detection|diagnos|in vitro|ex vivo|quantification|ultrasound|compute[d]? tomography|contrast (?:agent|enhanced)|electroencephalograph|vivo measure|scintigraphy|sensor|\bpet\b|tracer|laboratory|functional (?:mri|magnetic)|sensitivity and specificity|assess the ability',
       'risk_event':r'deaths?|disease progression|prevent(?:ion|ing)? (?:of )?(?:\w+ ){0,2}(?:events?|failure|complications?|stroke|onset|infection|relapse|exacerbation|disease|recurrence|cancer|injury|mortality)|survival|mortality|time to (?:onset|progression|first|recurrence|hospital)|hospitali[sz]ation|cardiovascular event|admission|\brisk of (?:disease|stroke|infection|death|heart)|\bevent (?:rate|free)|preventing (?:illness|complications|relapse)|hard endpoint',
       'rare':r'rare disease|congenital|inherited|hereditary|mutation|genetic|recombinant human|enzyme replacement|deficiency|\btype [iv]{1,4}\b|sickle cell|haemophilia|hemophilia|transfusion dependent|thalassemi|cystic fibrosis',
       'hard_symptoms':r'anhedonia|\bmdd\b|psychotic|major depress|schizophren|psychosis|anxiety|neuropathic pain|osteoarthritis|low back pain|fibromyalgia|addiction|substance use|autism|agitation|depressive|irritable bowel|abdominal pain|chronic pain|fatigue|attention|painful|itching|sexual function|sleep disturbance',
       'cnsdecline':r'alzheimer|dementia|cognitive decline|cognitive impairment|cognition in|multiple system atrophy|amyotrophic lateral|\bals\b|parkinson|huntington|cognitive function in',
       'deficit':r'poor(?:ly)?|inadequate|insufficient|uncontrolled|moderate to severe|failure to|elevated|suboptim|high (?:blood|level)|exacerbat|symptomatic|poor control|despite|refractory to|not controlled|resistant to|unresponsive',
       'onc_refrac':r'advanced|recurrent|progressi|refractory|unresectable|metastatic|stage iv|second line|third line|salvage|treatment failure|previously treated|platinum resistant|not responded|inoperable',
       'repurpose':r'repurpos|\bpilot|feasibility|supplement|tea extract|\bherb|fish oil|\bvitamin|omega 3|probiotic|melatonin|adjunct|synerg|\badd on|\boff label|anti inflammatory|intensive care',
       'surgy':r'operative|surg(?!ical intervention)|procedure|\blabor\b|obstetric|ca?esarean|gestation|\bhospital|\bicu\b|ventil|anesth|anaesth|intubation|laparoscop|postop|post op|cardiac arrest|critically ill|intensive care',
       'withdraw':r'randomi[sz]ed withdrawal|placebo (?:controlled )?withdrawal|withdrawing|discontinuing|withdrawal (?:period|study|phase|design)|open label lead in|responders to|who responded',
       'locally':r'topical|gel\b|cream|foam|ointment|lotion|spray|drops|cutaneous|intranasal|inhalation|dental|dermal|toothpaste|gingiv|teeth|cosmetic|contact lens|device|dermatolog|aesthetic',
       'eff_placebo':r'(?:compared|versus|vs|against|than|over|or|relative to) (?:a |matching |the )?placebo|superior to|superiority of|placebo (?:arm|group)|placebo controlled',
       'diff':r'\bcompare\b|difference|\bvs\b|comparison|comparative|\bversus\b|different (?:doses|treatments|regimens)|\bcompared\b',
       'sympt':r'\bsymptoms?\b|self report|pain control|pain relief|quality of life|sexual function|questionnaire|symptomatic|worsening|alleviat|symptom severity|self management|patient reported|reduce symptoms',
       'pharmaco':r'proof of concept|proof of principle|hypothesis|efficacy signal|exploratory|\bnovel|tolerability and efficacy|efficacy and tolerability|safety tolerability|first in|phase (?:ii|2) a|\bphase (?:2|ii)a\b|new treatment|experimental|investigational|first study',
       'activity':r'kinase|mutation|immune checkpoint|mutated|mutant|fusion positive|positive advanced|\bher ?2|hormone receptor|\bbrca|targeted|expressing|\bpd 1|\bbraf|\begfr|\balk|receptor positive|\bflt|\bbcl 2|\bparp|positive metastatic|\bcar t|\bcd\d',
       'trialdrug':r'\b(?:study drug|investigational (?:product|drug)|drug being tested|experimental drug|efficacy|safety of|efficacy of|effectiveness of|doses of|dose of|tolerability of|activity of|effects? of) (?:the |oral )?[a-z]{2,6} ?\d{3,}',
       'cov':r'coronavirus|covid|sars cov',
       'respv':r'antibody|anti viral|antiviral|non hospitalized|outpatient|passive immun|immunized|prevention|preventing|post exposure|prophylaxis|exposed|vaccine',
       'invest':r'onsite|physician|\bwe |\bour |will try|we hypothesize|principal investigator|we propose|we aim|investigators hypothesize|\bpilot|enter the study',
    }
    for k,r in more.items():
        v[k]=contains(t if k in ['surrogate','risk_event','withdraw','eff_placebo','pharmaco','trialdrug','respv','invest'] else a,r)
    c={k:cl[k].values>0 for k in cl};s={k:st[k].values for k in st};g={k:src[k].values for k in src}
    f={};ind=s['industry']>0; n=s['enrollment'];rnd=s['randomized']>0;phase=s['phase'];parallel=s['parallel']>0;two=s['arms']==2
    trial=ind & (phase>=1.5)
    placebo=c['t_placebo']|c['t_sham']
    lab=v['lipidlab'] | v['hormone'] | v['bpcontrol'] | v['sugar'] | c['i_bone']
    objective=lab | v['surrogate'] | c['i_objective'] | c['i_image'] | c['i_pk']
    skin=c['i_skin']|c['i_aesthetic']|c['i_oral']
    psych=(c['i_mental'] | c['i_addict'] | v['hard_symptoms']) & ~c['i_adhd']
    hard=v['cnsdecline'] | c['i_heart'] | c['i_organ'] | c['i_acute'] | c['i_mort'] | v['risk_event']
    covid=v['cov'] & ~c['i_vaccine']
    acutecovid=covid & ~v['respv']
    cancer=c['cancer']|c['i_ca']
    ca_targeted=cancer & (v['activity']|c['ph_marker']|c['ph_checkpoint'])
    act=(v['diff']|c['t_compare']|c['t_active']) & ~placebo
    response=(v['deficit']|c['t_severe']|v['withdraw']) & ~v['onc_refrac']
    # Known mechanism and on-target short-term endpoint. Include drugs with
    # established efficacy in the indication even if the molecule is novel.
    endocrine=(c['ph_met'] & (v['sugar']|v['weightloss']|c['i_diabetes'])) | (c['ph_lip'] & v['lipidlab']) | (c['ph_pressure'] & (v['bpcontrol']|c['i_eye']))
    antiinfl=(c['ph_cytok'] & (c['i_rh']|c['i_psor']|c['i_allergy']|c['i_skin']|c['i_ibd'])) | (c['ph_airways'] & (c['i_resp']|c['i_allergy']))
    antiviral=c['i_hep'] & c['ph_hcv']
    potent=endocrine | antiinfl | antiviral | (c['ph_botox'] & c['i_aesthetic']) | (c['ph_cgrps'] & c['i_headache'])
    target=potent & ~v['risk_event'] & ~c['i_mort'] & ~c['i_heart'] & ~cancer
    solid=c['i_ca'] & ~c['i_bloodca']
    effective=target | lab | skin | c['i_eye'] | c['i_allergy'] | c['i_rh'] | c['i_resp']
    testable=objective | v['medtest'] | c['i_mech'] | c['i_exercise'] | c['i_nutrition'] | c['i_device']
    medical_event=c['i_obg']|c['i_surg']|c['i_acute']|v['surgy']|acutecovid
    f['biolab']=lab;f['on_target']=target;f['validated']=effective
    f['mech_match']=potent
    f['mech_marker']=target & (response|placebo|lab)
    f['marker_placebo']=effective & placebo
    f['targeted_ca']=ca_targeted
    f['ca_empiric']=solid & ~ca_targeted
    f['ca_frail']=solid & v['onc_refrac']
    f['adjunctive']=c['t_addin'] & ~target
    f['complex_acute']=medical_event & ~v['medtest']
    f['symp_no_mech']=(psych|c['i_pain']|v['sympt']) & ~target & ~testable
    f['unproven']=v['pharmaco'] & ~potent & ~lab
    f['innovative']=(c['t_pilot']|c['t_innovative']|v['trialdrug'])&~effective
    f['clinical_risk']=(v['risk_event']|hard|v['cnsdecline']|acutecovid) & ~lab
    f['treat_nonstudy']=~ind & ~testable & (c['t_prevent']|c['t_treat']|c['t_efficacy'])
    f['repurpose']=v['repurpose'] & ~target & ~v['medtest']
    f['testable']=testable
    f['ambitious']=~testable & (medical_event | c['i_service'] | c['i_behave'] | v['sympt'] | v['risk_event'])
    f['ease']=(~cancer & effective & ~hard) | (testable & ~hard & ~medical_event)
    f['novelty']=np.maximum.reduce([.45*f['adjunctive'],.28*f['repurpose'],.37*f['innovative'],.45*f['unproven'],.35*v['onc_refrac']])
    # Approximate indication and efficacy evidence in log-odds-like units.
    good=np.maximum.reduce([1.25*target,.88*lab,.65*skin,.60*c['i_rh'],.44*c['i_eye'],.42*c['i_hep'],.45*c['i_allergy'],
              .55*v['medtest'],.45*c['i_pk'],.40*v['surrogate'],.36*c['i_resp'],.56*c['i_adhd'],.38*c['i_headache'],.33*c['i_seizure'],.24*v['rare'],.45*v['withdraw']])
    tough=np.maximum.reduce([1.0*v['cnsdecline'],.7*c['i_heart'],.53*c['i_organ'],.6*solid,.75*c['i_solid'],.65*v['risk_event'],
              .51*c['i_mort'],.44*c['i_acute'],.65*psych,.46*c['i_pain'],.68*c['surg_pain'],.61*c['i_obg'],.28*c['i_surg'],
              .42*c['i_hiv'],.43*c['i_addict'],.48*v['hard_symptoms'],.50*c['i_dryeye'],.36*v['sympt'],.85*acutecovid,.27*covid])
    high=good*(.65+.35*ind) + .25*(response&placebo)+.25*ca_targeted+.25*(placebo&effective)
    low=tough*(.85+.15*ind)+.63*f['novelty']+.21*(v['deficit']&solid)+.29*(v['risk_event']&ind)+.18*(v['sympt']&~testable)
    f['pharm_good']=high; f['pharm_hard']=low
    f['pharm_prior']=high-low
    f['mechanistic_prior']=np.maximum.reduce([.68*v['medtest'],.54*c['i_pk'],.45*objective,.35*c['i_mech'],.22*c['i_device'],.2*c['i_nutrition']])-.38*medical_event-.32*(v['risk_event']|c['i_mort'])-.24*f['ambitious']
    f['indication_prior']=np.where(ind,high-low,.5*(high-low)+f['mechanistic_prior']*.6)
    f['indication_int']=f['pharm_prior']*ind
    f['quality_prior']=.46*(target & placebo)-.36*(act & two)-.28*(v['diff'] & two & ~target)-.26*(v['pharmaco'] & ~potent)+.14*c['t_multic']+.21*v['withdraw']+.26*c['i_vaccine']
    # Recruitment intensity and multiplicity. For crossed and single-group
    # designs the effective sample per comparison is closer to the total N.
    arms=s['arms']; sites=s['sites'];age=s['age']; perarm=n/np.where(parallel,np.maximum(arms,1),1)
    f['power_proxy']=np.log(perarm.clip(1))+.4*(s['cross'])-.28*(s['n_country']>1)-.13*np.log1p(sites)
    f['multiplicity']=np.log(np.maximum(1,arms-1))+.85*(arms<2)+.32*(~rnd)+.28*c['t_single']+.24*c['r_multip']
    f['few_patients']=np.log(1+s['en_site_age']).clip(max=2.1)+.4*np.log(1+s['en_site']).clip(max=3.0)
    f['fast_enroll']=np.log1p(n/(age+.58)/np.maximum(1,sites)**.45)
    f['commercial_signal']=np.where(ind,.3*(phase==3)-.45*(phase==2)+.16*c['title_biol']+.16*c['t_mab']+.18*c['brand']-.22*act,.0)
    f['trial_prior']=f['indication_prior']+.55*f['quality_prior']+.45*f['multiplicity']+.08*f['power_proxy']+f['commercial_signal']
    # Literal early stopping and interim signs in writeup, if present.
    z=clean(d.brief_summaries)+' '+clean(d.detailed_descriptions)+' '+clean(d.baseline_population)
    f['shortfall']=contains(z,r'\bfutil|lack of efficacy|terminated (?:early|prematurely)|was terminated|terminated (?:by|due)|early termination|was (?:stopped|closed)|premature termination|terminated this study|stopped (?:prematurely|early|due)|insufficient (?:accrual|enrollment)|(?:slow|poor|low) (?:recruitment|enroll?ment|accrual)|not meet the primary|negative (?:trial|study|result)|(?:sponsor )?decision to (?:terminate|discontinue|stop)|discontinued (?:early|due)|unable to (?:enroll|recruit)|did not (?:achieve|demonstrate|show)|no (?:statistically )?significant (?:difference|effect)')
    f['disruption']=contains(z,r'suspend|terminat|stopped (?:the|for|by|after|when)|\binterim|discontinued (?:the|by|for|after)|\bhalted|was closed|amendment|deviation|could not|lower than|fewer than|not enough')
    f['terminated']=1.5*f['shortfall']+.55*f['disruption']+.2*c['r_stop']
    # Sponsorship, reporting pressure and estimated scope
    us=(s['us']>0)|(g['src_prop_us']>.5)|(s['federal']>0)
    f['us_source']=us
    f['any_public']=public=(s['anyNIH']>0)|(s['federal']>0)|(s['collab_FED']>0)
    f['us_public']=us&public
    f['academic']=~ind & us
    f['restricted']=(s['maxage']<85)&((s['agerange']<60)|(s['maxage']<=65))
    f['allages']=(s['maxage']>90)&(s['minage']<=21)
    f['large_us']=(g['src_nall']>=100)&us
    f['mandatory']=us & ((s['is_fda_regulated_drug']>0)|(s['is_fda_regulated_device']>0)|public)
    f['after_final_rule']=us & ((d.start_date>=pd.Timestamp('2017-01-18')).values)
    f['usa_size']=np.log(1+g['src_nbefore'])*us
    f['acad_size']=f['usa_size']*(1-s['industry'])
    f['reporting_bias']=~ind*(.48*(~us)+.25*f['restricted']-.18*f['allages']-.07*np.log1p(g['src_nbefore'])-.12*f['large_us']-.15*f['mandatory']-.1*public+.22*(s['pr_eastasia']>0)+.16*(s['pr_se']>0))
    f['eligible_range']=s['agerange']*(1-s['industry'])
    f['design_prior']=.85*(~rnd)+.3*(s['mask']<=0)+.46*(~parallel)+.2*(s['mask']==1)+.25*(~two)-.26*(two & parallel)-.25*(c['t_placebo']&~ind)
    f['study_prior']=f['trial_prior']+.44*f['design_prior']+f['reporting_bias']-.64*f['terminated']+.13*f['fast_enroll']
    for k in ['risk_event','withdraw','hard_symptoms','medtest','hormone','surrogate','cnsdecline','locally','pharmaco','deficit','trialdrug','invest','rare','respv']:
        f['d_'+k]=v[k]
    return pd.DataFrame(f,index=d.index).astype('float32')
