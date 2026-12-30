"""Protocol cues, with a special focus on non-commercial trials. Quantify
how likely the study is to be an experiment measuring a proximal effect (in
contrast to testing a change in real clinical outcomes). Also distinguish
active comparator trials, studies testing for within-subject differences,
and studies in which enrollment may be short of plan."""
import numpy as np
import pandas as pd
from clinical import clean


def make(d,st,cl,e,ph):
    z={}
    title=clean(d.brief_title)+' '+clean(d.official_title)
    summ=clean(d.brief_summaries)
    long=clean(d.detailed_descriptions)
    text=title+' '+summ
    criteria=clean(d.criteria)
    alltxt=text+' '+long
    def flag(name,r,loc=text):
        z[name]=loc.str.contains(r).values
        return z[name]
    # Distinguish purpose of comparison and distinguish specific endpoint
    # families that are especially hard or easy to test.
    labtech=flag('labtech',r'magnetic resonance|\bfmri\b|\bmri\b|\bpet\b|positron emission|tomography|\bscan\b|tomographic|imaging|tracer|electrode|electroencephal|\beeg\b|stimulation|electrical activity|activation|\bbold\b|resting state|functional connectivity|transcranial|spectroscop|microbiom|genotyp|assay|laboratory study|in vitro|ex vivo|\bbrain activity|\bdex[a]?\b|acceleromet|electromyo|\bemg\b|biofeedback')
    workup=flag('workup',r'magnetic resonance|electronic implant|\bmri\b|pacemaker|claustrophob|metal (?:object|implant|in)|scanning|\bfmri|allergy to contrast|radiation exposure|contraindications? to (?:magnetic|mri)|\bpet\b|blood donation|blood draw|\bfasting|urine drug screen|caffeine|perform (?:the )?exercise|\blaboratory visit|overnight stay',criteria)
    mech=flag('mech',r'\bmechanis|\bphysiolog|\bmodulat|\binduce|\bresponses? to|\binfluence|impact (?:on|of)|\bmetaboli|sensory|acute effect|role of|\bregulati|interactions? (?:of|between)|\bfunction of|\bpathophysiolog|\bpathway|activation|\bcontribution|effects? of acute|\bmediated|underlying|\bcharacterize|\bstimulat|\bsensitivi|\baction of')
    lab=flag('protocol_lab',r'\blaboratory\b|\blab\b|experimental (?:session|protocol|model|paradigm|condition)|\btest (?:session|day)|measured (?:before|at|using)|blood (?:samples?|draw)|\bmuscle|\bclamp|\bpupil|changes? in (?:blood|plasma)|\bfasted\b|\bactivity of|\btask\b|reactivity|stimulation|neural|biological response|\bmeasured during|\bsensory\b|\bimaging\b',text)
    specific=flag('proximal',r'blood pressure|blood (?:sugar|glucose|flow|level)|\blevels? of|biomarker|\bplasma\b|\bmetabolic|inflammation|inflammatory markers|flow mediated|glucose|insulin|pressure (?:response|measure)|body composition|vasodilat|oxidative|\bmetabolism|expenditure|\bconcentration|endothelial|mitochondri|\bheart rate|neurophys|\bexpression|\bserum|\bhormone|oxygen consumption|endurance|strength|microcirculation|hemodynamic|vascular function|\bresistance training|performance|\bflow\b',title)
    mental=flag('mental_health',r'psychiatr|psychosis|anxi|substance|depress|psychological|psychosocial|mental health|stressor|schizophren|cocaine|alcohol|abuse|opioid use|smoking|nicotine|drug use|bipolar|autism|post ?traumatic stress|\bptsd\b|abstinence|addict|\badhd\b')
    mental_screen=flag('psychscreen',r'psychiatric|dsm|suicid|antipsychotic|schizophren|psychosis|substance abuse|urine drug|cocaine|hallucin|depressive|stimulant',criteria)
    stress=flag('hospital',r'\bhospitali|inpatient|\boperative|post ?op|operation|surger|\btrauma\b|analgesi|\bpain (?:control|manage|relief|score)|\bnicu|\bicu\b|critical care|\bintensive care|post surgical|\bsurgical|operating room|ventilat|cesarean|\bcaesarean|during (?:pregnancy|labor)|preterm|neonat|\bjoint replacement|arthro|laparoscop|general anesth')
    postop=flag('postoperative',r'post ?op|peri ?op|after (?:a |the )?(?:procedure|operation|surgery)|after\b.{0,30}ectomy\b|nerve block|incision|surgical site|an[ae]+sthe|\bepidural|\bsedation|morphine|opioid (?:use|consumption|requirement|sparing)|labor pain|analgesia|analgesics?',text)
    direct=flag('direct',r'\bassessment of|\bcompare|\bverif|\bvalidation|\bcorrelat|\bimpacts? of|\bmeasurement|\brelation|\bacute effects?|\bimage|\bflow|\blevels?|\bamplitude|\breliability|\bsensory|\bdifferences? in|\bquantification|\bperformance|\baccuracy|\bsensitivity|\bability to|\bdetect|\bdiagnos|\bresponse to|\bformation|\bprevalence|\breactivity|\bassessment and|\bsignal|\bstrength|\bmotor|\bbalance|\bspeed|\bphysiolog',title)
    systemic=flag('diseasegoal',r'morbidity|mortality|survival|rates? of |\brisk of|\bincidence|relapse|exacerbation|disease (?:course|progression)|\bpfs\b|\bremission|\boccurrence|recurrence|recurr(?!ent)|\bclinical (?:response|benefit|outcome)|quality of life|\bevent (?:rate|free)|preventing|prevention (?:of|for)|complication|treatment failure|patient reported|reduce (?:the )?(?:need|risk|number|incidence|duration|occurrence)|time to (?:first|death|onset|relapse|recovery|progression)')
    preventive=flag('lasting',r'long term|extended (?:use|treatment)|hospital stay|months? after|primary care|chronic disease|\bfollow up|complications?|\bfollowing discharge|recovery|recurrence|admission|readmission|prevent|\bdelay|\bimprov.{0,25}outcomes|\bsymptoms? (?:relief|of)',text)
    behavior=flag('behavioral',r'care|motivational|psychotherap|self management|lifestyle|behavio|\bprogram|counsel|\bquality of life|\bintervention (?:that|to|for)|adherence|cessation|medication use|community|coaching|quit|\bsupport|promote|encourage|communication|psychosocial|delivery of|patient education|\bhealth service|\bknowledge|\bfeedback|outreach|physical activity|\bscreening|raising awareness|\bphone|mobile|\binternet|\bapp\b|text messag|website|reminder')
    passive=flag('inactive',r'placebo|sham|control group|wait ?list|no intervention|no treatment|delayed treatment|no (?:exercise|therapy)|waiting list|untreated|control condition|care as usual|usual (?:care|practice)|no change|treatment as usual|compared to baseline|no contact|\bsaline|vehicle controlled')
    control=flag('active_alt',r'\bversus\b|\bvs\b|comparative|compare|comparison|difference|\bhead to head|randomized between|different (?:treatment|approach|methods|strategies)|active (?:drug|treatment|therapy|comparator|control)|\bstandard (?:treatment|therapy|care|of care)|with or without|two (?:types|different|forms|methods|treatments|regimens|strategies)')
    two_active=flag('twoactive',r'\bstandard (?:treatment|therapy|care|of care)|\bboth (?:groups|treatments|arms)|different (?:treatment|approach|methods|strategies)|two (?:types|different|forms|methods|treatments|regimens|strategies|commonly)|active (?:treatment|therapy|comparator|control)|routine (?:treatment|care)|either (?:one|of)|conventional (?:care|therapy|treatment|approach)|comparative effect')
    uncertain=flag('uncertain',r'unknown|unclear|inconclusive|conflicting|hypothesis|\bwhether|\bif\b|treatment resistant|adjunct|additional (?:effect|benefit)|preliminary data|is not known|\bhypothes|\blimited data|little is known|controvers|controversial|\bdespite|\binsufficient|refractory to|did not respond|treatments? (?:fail|resistant)|\bproof of concept|exploratory|\bmay (?:have|be|improve|help)')
    future=flag('proposal',r'\bwill (?:receive|be|undergo|investigate|explore|examine|test|participate|have|determine|assess|improve|provide|cause|reduce|result|lead|allow|decrease|increase|attend)|\bwe (?:aim|propose|plan|will|intend)|\binvestigators? will|\bobje[c]?tive of this proposal|\bspecific aim')
    past=flag('completed',r'\b(?:participants|subjects|patients|women|individuals|patients with [a-z]+|they) were (?:random|assigned|enrolled|examined|divided|included|allocated|selected|recruited|given|grouped|administered)|\bwe (?:included|compared|studied|analy[sz]ed|conducted|enrolled|recruited|evaluated|observed|found|tested)|was (?:undertaken|conducted|designed to compare)|\bthe results (?:of this study |of this trial )?(?:showed|indicated)|\bretrospective|\bwere (?:evaluated|enrolled|studied|recruited|randomly assigned|included in this study|randomi[sz]ed)')
    reported=flag('claims',r'\bwe (?:found|observed|demonstrated|showed)|\bconclusions?\b|\bthere (?:was|were) (?:no|a significant)|\bresults\b.{0,20}(?:were|show|indicat)|significantly (?:different|better|greater|higher|lower|improved|reduced)|significant (?:differences?|improvement|increase|reduction) (?:was|were)|\bp 0 0\d|were significant',alltxt)
    within=flag('repeated',r'(?:compared|relative|comparison) (?:with|to|from) (?:baseline|before)|pre and post|before and after|\bchange from baseline|\bchange (?:in|of)|\bwithin (?:subjects?|patients?|individual|participants?|groups?)|\bpre post|pretest|repeated measure|\bpaired|(?:at |to )?baseline and (?:at |after |follow)|compared to (?:their|his|her) own|as (?:their|his|her) own control|each (?:subject|participant|patient) will receive (?:both|all)|self control',alltxt)
    attach=flag('multi',r'\bprimary (?:endpoints|outcomes|goals|objectives|efficacy measures)|co primary|primary outcome measures|multiple (?:comparisons|outcomes|endpoints)|primary (?:objective|aim)s|both (?:primary|efficacy)|\btime points|\btwo primary|\bthree primary|\bmeasures of|\bseveral (?:measures|outcomes)|\bmulti ?dimensional',alltxt)
    z['reach']=e.meet_target.to_numpy()+.4*e.exact_n.to_numpy()-e.under_target.to_numpy()
    ind=st.industry.values>0; academic=~ind;two=st.arm2.values>0;para=st.parallel.values>0;rnd=st.randomized.values>0
    mri=labtech|workup|(cl.i_image.values>0)
    proxy=mech|direct|lab|specific|(cl.i_mech.values>0)
    z['lab_screen']=mri & proxy
    z['mental_basic']=mental_screen & (mri|lab|specific)
    z['unblinded']=((st['mask'].values==0)|~rnd)&(st.investigator_masked.values==0)
    z['masked_comparison']=((st.investigator_masked.values>0)|(st.caregiver_masked.values>0)|(st.outcomes_assessor_masked.values>0)) & rnd
    z['within_evidence']=within&~(control&two_active)
    z['multi_evidence']=attach | (within&~para) | ((st.arms.values>2)&para)
    z['active_evidence']=active=(control|two_active)&~passive&two&para
    z['comparison']=.52*active+.25*(two_active&two)+.12*control+.24*uncertain+.31*(two&para)+.18*(rnd&~within)-.28*within-.19*attach-.24*past
    z['off_target']=((cl.t_addin.values>0)|preventive|stress|behavior)&(ph.matched.values==0)
    z['clinical_practice']=clinical=systemic|preventive|behavior|stress|postop
    z['biol_effect']=biol=(mri|mech|lab|specific)&~(systemic|postop)
    z['physiology']=.35*mech+.53*labtech+.24*workup+.24*direct+.31*lab+.30*specific+.17*(mental&mental_screen)+.24*within
    z['outcomes_risk']=.39*stress+.45*postop+.45*systemic+.31*preventive+.25*behavior+.16*future
    z['distance_to_goal']=dist=np.minimum(z['physiology'],1.32)-np.minimum(z['outcomes_risk'],1.12)
    z['introductory']=uncertain&future&~past
    z['promotional']=(past|reported)&~future
    z['prospective']=(~past)&future
    z['lab_masked']=mri&z['masked_comparison']
    z['study_difficulty']=np.where(academic,-.62*dist,.34*systemic-.29*labtech)+.65*z['comparison']
    z['narrow_cohort']=narrow=(st.maxage.values<85)&((st.agerange.values<50)|(st.maxage.values<=60))
    z['narrow_academic']=narrow&academic
    z['us_drug']=academic&(e.us_source.values>0)&(st.phase.values>0)&(st.is_fda_regulated_device.values!=1)
    z['unselected']=(~narrow)&(st.maxage.values>90)&~biol
    z['hospital_acute']=postop|stress
    z['pragmatic']=systemic | ((behavior|preventive|postop)&~biol)
    z['protocol_prior']=.54*dist-.30*z['comparison']+.29*narrow-.12*z['masked_comparison']+.19*past+.13*z['reach']
    z['academic_prior']=academic*(z['protocol_prior']-.31*z['us_drug']+.26*ph.placebo_valid.values-.2*z['unselected'])
    z['composite']=e.study_prior.values+.58*ph.ph_prior.values+.66*z['academic_prior']-.28*z['comparison']+.10*z['reach']
    return pd.DataFrame(z,index=d.index).astype('float32')

def pathogen_prior(d):
    """Small mechanism-based adjustment for acute viral respiratory disease.
    Distinguish testing a targeted countermeasure, often on a proximal
    immunologic endpoint, from nonspecific or late rescue therapy. The
    latter can be especially difficult in a new indication where trials
    may proceed to large cohorts without the usual development pipeline.
    """
    title = clean(d.brief_title) + ' ' + clean(d.official_title)
    acute = title.str.contains(r'coronavirus|covid|sars cov|influenza|respiratory syncytial|\brsv\b|viral pneumonia|viral respiratory')
    drug = d.phase.fillna('').str.contains('Phase')
    vaccine = title.str.contains(r'vaccin|immuni[zs]ation|\bvax|immunogenicity')
    target = title.str.contains(r'neutrali[sz]ing|\bspike\b|\brbd\b|receptor binding domain|anti sars|anti rsv|vimab|virumab|antiviral|polymerase inhibitor|protease inhibitor|neuraminidase|viral load|viral shedding')
    severe = title.str.contains(r'(?<!non )hospitali[sz]ed|pneumonia|respiratory failure|critical|inpatient|hypox|severe (?:disease|covid|illness|influenza)|respiratory distress|ventilat|cytokine storm')
    empirical = title.str.contains(r'plasma|immunomodulat|cytokine|anti inflammat|\bil [16]|interleukin|chloroquine|azithromycin|interferon|ivermectin|\bsteroid|vitamin|colchicine|metformin|anticoagul|\btocilizumab')
    direct = target & ~empirical
    shift = np.where(vaccine, .34,
                     np.where(direct & ~severe, .25,
                              -.12-.13*severe-.10*empirical))
    return pd.Series(shift*(acute & drug), index=d.index, dtype='float32')
