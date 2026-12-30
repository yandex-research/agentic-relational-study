"""Clinical priors. These are features, not trial lookups.

Examples: an oncology trial in a biologically selected population is
quite different from one of cytotoxic intensification, and a diabetes
drug's effect on glycaemia does not guarantee a benefit on mortality.
"""
import numpy as np
import re
import pandas as pd
from pharma import INFO, CODE, MED


# Broad clinical uses, to distinguish a study in the usual disease area
# of an established drug from an exploratory use. These are approximate,
# not meant to be exact regulatory labels.
ONC = {
    'mel':r'melanoma', 'lung':r'lung|nsclc|sclc|bronchogenic|mesothelioma',
    'head':r'head and neck|head/neck|hnscc|scchn|head or neck|nasopharyn|orophary|laryn',
    'skin':r'cutaneous|skin|merkel', 'renal':r'renal cell|kidney|\brcc\b|\bmrcc\b',
    'liver':r'hepatocellular|\bhcc\b|liver', 'prostate':r'prostat|crpc',
    'crc':r'colon|colorectal|rectum|rectal|mcrc', 'esoph':r'esophag|gastric|gastro-?esophag|stomach',
    'breast':r'breast|\btnbc\b', 'ovary':r'ovarian|ovary|fallopian|primary peritoneal',
    'cervix':r'cervi(?:x|cal)|endometri', 'pancreas':r'pancrea', 'uro':r'bladder|urothelial|urinary tract',
    'gist':r'\bgist\b|gastrointestinal stromal', 'thyroid':'thyroid', 'glioma':'glioma|glioblastoma|brain tum|\bgbm\b',
    'lymph':r'lymphoma|hodgkin|\bdlbcl\b|mantle cell|follicular', 'cll':r'\bcll\b|chronic lympho|small lymphocytic',
    'cml':r'chronic myelog|chronic myeloid|\bcml\b|philadelphia',
    'all':r'acute lympho|\ball leukemia|\bb-all\b', 'aml':r'acute myel|\baml\b|myelodyspla|myelofibrosis|\bmds\b',
    'myel':r'myeloma|\bmm patients|plasma cell', 'st':r'sarcoma',
}
ONC = {k:re.compile(v) for k,v in ONC.items()}
USES = {
    'ipilimumab':'mel renal:18 crc:18 lung:20',
    'nivolumab':'mel lung:15 renal:15 lymph:16 head:16 uro:17 crc:17 liver:17 esoph:20',
    'pembrolizumab':'mel lung:15 head:16 lymph:17 uro:17 esoph:17 crc:17 cervix:18 liver:18 skin:18 renal:19 breast:20',
    'atezolizumab':'uro lung breast:19 liver:20 mel:20', 'durvalumab':'uro lung:18', 'avelumab':'skin uro renal:19',
    'cemiplimab':'skin','bevacizumab':'crc lung:06 breast:08 glioma:09 renal:09 cervix:14 ovary:14 liver:20',
    'sorafenib':'renal liver:07 thyroid:13','sunitinib':'renal gist pancreas:11','pazopanib':'renal st:12',
    'cabozantinib':'thyroid renal:16 liver:19', 'lenvatinib':'thyroid renal:16 liver:18 cervix:19',
    'axitinib':'renal', 'regorafenib':'crc gist:13 liver:17', 'everolimus':'renal pancreas:11 breast:12',
    'ramucirumab':'esoph lung crc:15 liver:19','aflibercept':'crc', 'temsirolimus':'renal',
    'trastuzumab':'breast esoph:10', 'pertuzumab':'breast','lapatinib':'breast','neratinib':'breast','emtansine':'breast',
    'deruxtecan':'breast','tucatinib':'breast','margetuximab':'breast','sacituzumab':'breast',
    'erlotinib':'lung pancreas:05','gefitinib':'lung','osimertinib':'lung','dacomitinib':'lung', 'afatinib':'lung',
    'cetuximab':'crc head:06', 'panitumumab':'crc', 'vandetanib':'thyroid',
    'olaparib':'ovary breast:18 pancreas:19 prostate:20','niraparib':'ovary','talazoparib':'breast','rucaparib':'ovary prostate:20',
    'palbociclib':'breast','ribociclib':'breast','abemaciclib':'breast','alpelisib':'breast',
    'venetoclax':'cll aml:18', 'ibrutinib':'cll lymph', 'idelalisib':'cll lymph','acalabrutinib':'cll:19 lymph',
    'obinutuzumab':'cll lymph:16','rituximab':'cll:10 lymph','ofatumumab':'cll','brentuximab':'lymph',
    'polatuzumab':'lymph','blinatumomab':'all','inotuzumab':'all', 'ruxolitinib':'aml','midostaurin':'aml',
    'bosutinib':'cml','nilotinib':'cml','dasatinib':'cml all','ponatinib':'cml all','imatinib':'cml gist all',
    'vemurafenib':'mel', 'dabrafenib':'mel lung:17 thyroid:18','trametinib':'mel lung:17 thyroid:18',
    'cobimetinib':'mel','binimetinib':'mel','encorafenib':'mel crc:20',
    'alectinib':'lung','crizotinib':'lung','ceritinib':'lung','brigatinib':'lung','lorlatinib':'lung','nintedanib':'lung',
    'eribulin':'breast st:16','trifluridine':'crc esoph:19','cabazitaxel':'prostate', 'fulvestrant':'breast',
    'abiraterone':'prostate','enzalutamide':'prostate','darolutamide':'prostate','apalutamide':'prostate',
    'lenalidomide':'myel aml lymph:13','bortezomib':'myel lymph:06','daratumumab':'myel','pomalidomide':'myel',
    'carfilzomib':'myel','ixazomib':'myel','isatuximab':'myel', 'elotuzumab':'myel','selinexor':'myel lymph:20',
}


def to_year(token):
    key,_,yr = token.partition(':')
    return key, (2000+int(yr)) if yr else 0

USES = {k:dict(to_year(x) for x in v.split()) for k,v in USES.items()}


def onc_features(area, drugs, groups, title, first, unknown, yr, started, arms, enroll, ind):
    match = {k for k,p in ONC.items() if p.search(area)}
    use = 0
    off = 0
    approved = 0
    for i,x in enumerate(drugs):
        if x not in USES or INFO[x][0] >= yr: continue
        dates = [max(y, INFO[x][0]) for k,y in USES[x].items() if k in match and y < yr]
        if dates:
            # Later use within the disease area is suggestive -- this might be
            # a pivotal trial. Downweight potential comparator drugs.
            days = max(dates)-started
            rate = 3 if days>=1 else 2 if days>=-1 else 1
            if x!=first and (unknown or len(drugs)>1): rate -= 1
            use = max(rate,use)
            if days>=1:approved = 1
        elif match and x==first:
            off = 1
    pdl = bool(groups & {'checkpoint'}) or re.search(r'pd[- ]?l?1\b|checkpoint inhibitor|anti-pd',title) is not None
    targeted = bool(groups & {'her','kinase','parp','myeloma','egfr','lymph','checkpoint','hormone'})
    selected = bool(re.search(r'mutation|positive|\+|\balk\b|receptor|\berg|mutant|braf|her-?2|amplifi|\bbrca|deficien|biomarker|\bvegf|\begfr|express|pd-?l?1|rearrange|philadelphia|cd[1-9]|fusion',title))
    adjuvant = bool(re.search(r'adjuvant|completely resected|following surgery|after resection',title))
    resistant = bool(re.search(r'metasta|progress|refractory|resistan|advanced|recurrent|relapsed|after fail|unresectable',title))
    if adjuvant and not resistant:adjuvant = True
    else:adjuvant = False
    heme = bool(match & {'cml','cll','aml','all','lymph','myel'})
    high = bool(match & {'myel','cml','cll','mel','renal','prostate'})
    low = bool(match & {'glioma','st','pancreas','head','crc','esoph','ovary'})
    if re.search('small[- ]cell',title) and not re.search('non[- ]?small',title):low=True
    if match & {'lung'} and not selected and not pdl:low=True
    if groups & {'angio'} and not match & {'renal','liver','crc','thyroid'}:low=True
    specific = bool(selected and (targeted or re.search(r'mab\b|nib\b|\w+parib|kinase inhibitor|\w+ciclib', title)))
    if pdl and match & {'lung','mel','renal'}: specific=True
    if match & {'myel','cll','cml','prostate'} and targeted:specific=True
    if groups & {'parp'} and match & {'ovary','breast'}:specific=True
    if re.search(r'brca|egfr[- ]mut|alk[- ]pos|braf|her2[- ]positive|\+/?her2',title):specific=True
    second = bool(re.search(r'placebo|investigator.?s choice|standard (?:treatment|care)|best supportive|versus (?:chemotherapy|docetaxel|etoposide|sunitinib|everolimus)',title))
    benefit = -.30 + .35*high - .52*low + .36*specific + .14*selected + .15*targeted
    benefit += .32*second - .09*adjuvant - .27*(arms>=3)
    benefit += -.55*off - .32*(len(unknown)>0 and not use)
    if use==3:benefit += 1.55
    elif use==2:benefit += .52
    elif use==1:benefit += .05
    if not use and not specific and not pdl and not high:benefit -= .36
    if use<2 and adjuvant:benefit -= .45
    if use<=1 and groups & {'angio'} and not high:benefit-=.4
    if pdl and not use and low:benefit-=.3
    if heme and specific:benefit+=.3
    if not ind and not specific and not use:benefit-=.45
    return np.array([use,off,approved,pdl,targeted,selected,adjuvant,heme,high,low,specific,second,benefit],dtype=float)


# Mechanism and broad indication flags for non-oncology trials.
AREAS = {
 'dementia':'cogniti|dement|alzheimer|amyotrophic lateral|huntington|traumatic brain|parkinson.*progression',
 'mental':r'depressi|schizoph|psycho|anxiety|autis|addiction|bipolar|behavioral|behavioural|alcohol|substance use|suicid',
 'inflammatory':r'rheumatoi|\bpsori|ankylosing|spondylo|hidradenitis|atopic|eczema|alopecia|dermatitis|urticaria',
 'bowel':r'ulcerative colitis|crohn|inflammatory bowel',
 'pain':r'back pain|osteoarthr|fibromyal|neuropathic pain|chronic pain|neuralgia',
 'reproduction':r'endometriosis|uterine fibroid|bleeding|menorrhagia|leiomyoma|hot fl[au]sh|vulvo|dyspareunia|menopaus',
 'difficult':r'\blupus|systemic sclerosis|scleroderma|sj.gren|osteoa|heart failure|sepsis|acute respiratory|pneumoni|liver fibrosis|steatohepatitis|\bnash\b|crohn|nephropathy|ischemi|dialysis|\bards\b|progressive multiple sclerosis',
 'lung':r'asthma|copd|cystic fibrosis|chronic obstructive|pulmonary arter|pulmonary fibrosis',
 'lungfn':r'fev1|pulmonary function|lung function|bronchodilator|forced expiratory|inhalation|inhaler',
 'bp':r'blood pressure|essential hypertension|primary hypertension|hypertensive',
 'lipid':r'ldl|cholesterol|hyperlip|triglyceride|dyslipid',
 'cvd':r'cardiovascular (?:outcome|event|risk|disease|death|safety|and renal)|cardiac events|atherosclero|heart failure|myocardial|acute coronary|stroke|mortality|arterial disease',
 'diab':r'glucose|diabet|glycemi|glycaemi|hemoglobin a|insulin|hba1c',
 'ckd':r'kidney|\bckd|renal|nephropath',
 'throm':r'atrial fibrill|embolism|thrombo|anticoagul|platelet|acute coronary',
 'metab':r'body weight|weight loss|obes',
 'virus':r'hep[a ]?titis c|hepatitis b|\bhiv|immunodeficiency|\bhcv\b',
 'infection':r'bacterial|urinary tract|skin infection|antibiotic|pneumonia|influenza|viral|sepsis|covid|sars-cov|coronavirus',
 'vaccine':r'vaccin|immunogenicity|immuni[sz]ation',
 'device':r'implant|stent|surgery|surgical|catheter|pacemaker|ablati|device|prosthe|defibrill|angioplasty|intraocular lens',
 'high':r'epilep|seizure|migraine|acne|rosacea|psoriasi|erythema|attention deficit|adhd|angioedema|allerg|rhinitis|glaucoma|dry eye|macular|macula|gout|constipation|anemia|anaemia|hypogo|neuromuscular|osteoporosis|nocturia|enuresis|insomnia|narcolepsy|pulmonary arterial hypertension|hemophilia|haemophilia|pruritus|cystic fibrosis',
 'ms':r'multiple sclerosis|demyelination',
 'compare':r'versus|\bvs\b|head[- ]to[- ]head|active[- ]control|compar(?:e|ison)|switch|dosing regimens',
 'twoactive':r'active[- ]control|head[- ]to[- ]head|active[- ]compar|two (?:doses|regimens|dosage)|different (?:regimens|doses|dosages)|dosing regimens',
 'biologic':r'\w{3,}(?:mab|nib|cept)\b|monoclonal|\bjak|\bil[- ]?\d|interleukin|anti[- ]?tnf|kinase|biologic|anti[- ]?cd',
 'approvedclass':r'\w{2,}(?:gliptin|gliflozin|glutide|vastatin|flozin|sartan|terol|sonide|caftor|gepant|citinib|kinumab|kizumab|lizumab|triptan|tropin|fovir|buvir|golix|setron|fenac)\b|glp[- ]?1|sglt|pcsk9|insulin|cgrp|gnrh|cftr|dpp[- ]?4|factor (?:viii|ix)\b',
 'sglt':r'\w+flozin|sglt[- ]?2|\bsglt|bi 10773|\bsodium.glucose|bms-?512148',
 'glp':r'\w+(?:glutide|enatide|zepatide)\b|glp[- ]?1|incretin|ly3298176',
 'jack':r'\w+(?:citinib|gotinib|cravacitinib)\b|\bjak|abt-?494|pf[- ]?04965842|bms-?986165|\btyk2',
 'il':r'\w+(?:kinumab|kizumab|lizumab|kumab)\b|anti[- ]?il|interleukin|\bil[- ]?(?:17|23|13|4|5)\b',
 'strongmech':r'\w+(?:caftor|gepant|golix|triptan|grastim|tropin|mab|cept|citinib|kinumab|zumab|siran)\b|\bgnrh|\bcgrp|pcsk9|\bcftr|\bv[xX][- ]?(?:445|770|661)|pf[- ]?04965842',
 'dose':r'dose[- ]?(?:response|ranging|finding|escalation)|various doses|different doses|multiple doses|two doses|three doses',
 'pbo':r'placebo|sham', 'noninferior':r'non.?(?:inferiority|inferior)|equivalence|biosimilar',
 'extension':r'extension|long[- ]term safety|follow[- ]?up',
 'hard':r'cardiovascular (?:outcome|event|safety)|all[- ]cause|survival|death|mortality|hospitali[sz]|progression[- ]free|exacerbation|relapse prevention|preventi\w* (?:of )?(?:stroke|major|cardio)|morbidity',
 'heart':r'heart failure|ejection fraction|\bhfref|\bhfpef|\bchf',
 'infectioncovid':r'coronavirus|covid|sars-cov',
 'transplant':r'transplant|graft',
 'single_blind':r'double[- ]?(?:blind|mask)',
}
AREAS = {k:re.compile(v) for k,v in AREAS.items()}
CANCER = re.compile(r'cancer|neoplasm|tumou?r|\w+(?:carcinoma|blastoma|sarcoma|lymphoma|glioma|melanoma)|\b(?:lymphoma|sarcoma|carcinoma|glioma|melanoma|myeloma|mesothelioma|leukemia|metastatic|metastases|neuroblastoma|glioblastoma|hodgkin|lymphocytic|lymphoblastic|myelodysplastic|oncology|nsclc|sclc|cll|aml|cml|mcrpc|mds|gbm|leukaemia|myeloid)\b|solid tum')


def clinical_features(s, meds, years):
    features = []
    for brief,official,cond,summary,enroll,narms,source,phase,start,(a,b),t in zip(
        s.brief_title, s.official_title.fillna(''),s.condition,s.brief_summaries.fillna(''),s.enrollment,s.number_of_arms.fillna(2),s.source_class,s.phase,
        s.start_date.dt.year,meds,years):
        yr=int(t); ind=source=='INDUSTRY'
        def known(x):return x in INFO and INFO[x][0]<yr
        def norm(xs):return list(dict.fromkeys(INFO[x][2] if known(x) else x for x in xs if known(x) or CODE.match(x) or MED.match(x)))
        drugs = norm(a) or norm(b)
        first = drugs[0] if drugs else ''
        known_drugs = [x for x in drugs if known(x)]
        groups = {INFO[x][1] for x in known_drugs}
        unknown = set(drugs)-set(known_drugs)
        recent = max([0]+[INFO[x][0] for x in known_drugs]) >= start-1
        title=(brief+'; '+official).lower()
        area=title+'; '+cond.lower()
        cancer=bool(CANCER.search(area.replace("tumor necrosis", "tnf").replace("tumour necrosis", "tnf")))
        onc = onc_features(area,drugs,groups,title,first,unknown,yr,start,narms,enroll,ind) if cancer else np.zeros(13)
        f = {k:bool(p.search(area)) for k,p in AREAS.items()}
        abstract=summary[:800].lower()
        for k in ('pbo','noninferior','twoactive','sglt','glp','strongmech','jack','il','biologic'):
            if not f[k]: f[k]=bool(AREAS[k].search(abstract))
        # Distinguish low-risk metabolic surrogate from outcomes trials.
        hard = f['hard'] or (f['cvd'] and (enroll>=1800 or f['heart']))
        metab = f['diab'] or f['lipid'] or f['metab'] or f['bp']
        surrogate = metab and not (hard or f['throm'] or f['cvd'] or f['ckd'])
        cv = hard or f['cvd'] or f['ckd'] or f['throm']
        established = bool(groups & {'tnf','il','jak','autoimmune'})
        strong = f['strongmech'] or f['approvedclass'] or f['biologic']
        sglt, glp = f['sglt'] or 'sglt' in groups, f['glp'] or 'glp' in groups
        imid, ibd = f['inflammatory'], f['bowel']
        mech = 0.
        if cancer:
            mech = onc[-1]
        elif f['dementia']:
            mech=-1.85
        elif f['mental']:
            mech=-.78 if not (known_drugs and len(unknown)==0) else -.22
        elif f['pain']:
            mech=-.9 if unknown or not f['pbo'] else -.38
        elif f['infectioncovid']:
            mech=1.0 if f['vaccine'] else -.65
        elif f['vaccine']:
            mech=.18 if f['noninferior'] else -.27
        elif imid:
            mech=.16 + .50*f['biologic'] + .60*established + .65*(f['jack'] or f['il']) + .23*f['pbo']
            if 'psoria' in area or 'atopic' in area:mech+=.25
        elif ibd:
            mech=-.58 + .36*strong + .33*(f['jack'] or f['il']) + .68*established
        elif f['virus']:
            mech=.70 + .55*bool(groups & {'hcv','hiv'})
        elif f['infection']:
            mech=-.5 if not f['noninferior'] else .1
        elif f['ms']:
            mech=-.18 + .6*(strong or bool(groups & {'ms'})) + .48*('relaps' in area) - .8*('progressive' in area)
        elif surrogate:
            mech=.57 + .52*(strong or bool(groups & {'glycemic','pressure','lipid','sglt','glp'})) + .42*(glp or sglt)
        elif cv:
            mech= -.78 if hard else -.42
            if f['throm']:mech-=.22
            # In contrast to older glucose lowering therapies, SGLT2 inhibitors
            # have demonstrated cardiorenal benefit. Likewise PCSK9 inhibitors
            # lower LDL and long-run risk.
            if sglt and yr>=2016:mech+=1.75 if yr>=2020 and (f['heart'] or f['ckd']) else 1.26
            if glp and yr>=2017:mech+=.96
            if groups & {'lipid'} or 'pcsk9' in area:mech+=.85
            if 'clot' in groups and (f['noninferior'] or f['pbo']):mech+=.48
            if f['heart'] and 'sacubitril' in known_drugs:mech+=.48
            if f['lung']:mech+=.23
        elif f['reproduction']:
            mech=.2+1.12*strong
        elif f['lung']:
            mech= .14+.47*(f['lungfn'] or bool(groups & {'lung'}))+.42*f['il']+.15*strong-.32*f['difficult']
            if 'cystic fibrosis' in area and strong:mech+=.70
        elif f['difficult'] or f['transplant']:
            mech=-.84
        elif f['high']:
            mech=.2+.8*strong+.26*(f['pbo'] or bool(known_drugs))
            if 'migraine' in area and (strong or 'cgrp' in groups):mech+=.6
        elif f['device']:
            mech=.34
        else:
            mech=0.
        head = not f['pbo'] and f['compare']
        mature = bool(known_drugs) and not unknown
        risk = mech
        if not cancer:
            risk += .3*(mature and recent)+.12*mature-.12*bool(unknown)
            risk -= .18*head+.36*f['twoactive']+.31*f['dose']+.22*f['extension']
            risk += .13*f['pbo']
        if narms>2:risk-=.18*(narms==3)+.58*(narms==4)+.94*(narms>4)
        if phase=='Phase 3' and ind:
            risk+=.1
        elif not ind:
            risk=risk*.65-1.10
        elif phase in ('Phase 2','Phase 1/Phase 2','Phase 1','Early Phase 1'):
            risk=.75*risk-1.04
        elif phase=='Phase 4':
            risk=.84*risk-.17
        else:
            risk=.78*risk+.15
        features.append([*onc,cancer,hard,surrogate,cv,sglt,glp,strong,established,mech,risk,*f.values()])
    names='use off approved pdl targeted selected adjuvant heme high_onc low_onc specific second onc cancer hard_t sur cv sglt_t glp_t strong established mech risk'.split()+list(AREAS)
    return pd.DataFrame(features,index=s.index,dtype='float32',columns=['e_'+k for k in names])
