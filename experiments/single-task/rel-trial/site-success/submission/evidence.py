"""More specific class by therapeutic area priors.

For example, efficacy of biologics in an inflammatory dermatosis and in
neurodegeneration are quite different, as are short- vs long-term outcomes
of a glucose lowering treatment. We use a coarse ordinal scale for expected
effect size / difficulty, not the direction of results of particular trials.
"""
import re
import numpy as np
import pandas as pd


# Use the title for identification of the disease and agent. Check the
# abstract too for mechanism and design terms, but not eligibility/exclusions.
AREA = {
 'stroke':r'stroke|cerebrovascular|transient ischemic|intracranial (?:bleed|hemorrhage)',
 'cardio_end':r'major adverse|cardiovascular (?:outcomes?|events?|morbidity|safety|and renal)|(?:mortality|morbidity) and (?:morbidity|mortality)|heart failure|acute coronary|myocardial|death|coronary artery disease|stroke|hospitali[sz]ation|cardiac events|atherosclero|atrial fibrill',
 'ckd':r'renal failure|chronic kidney|diabetic nephropath|end.stage (?:renal|kidney)|kidney disease|dialysis|\bckd\b',
 'hf':r'heart failure|ejection fraction|\bhfref|\bhfpef|\bchf',
 'esrd':r'end.stage (?:renal|kidney)|dialysis|esrd|severe renal',
 'throm':r'anticoagul|non.?valvular atrial|atrial fibrill|embolism|thrombo|antithrombo|bleeding risk|coronary intervention|percutaneous coronary|prevention of stroke',
 'cog':r'cogniti|dement|alzheimer|amyotrophic lateral|huntington|traumatic brain|amyloid|progression of parkinson',
 'psych':r'depressi|schizoph|psycho|anxiety|autis|addiction|bipolar|behavioral|behavioural|alcohol|substance use|suicid|agitation',
 'pain':r'back pain|osteoarthr|fibromyal|neuropathic pain|chronic pain|neuralgia|painful diabetic|chronic pelvic',
 'prog':r'progressive multiple sclerosis|progression of disability|amyotrophic|parkinson',
 'ra':r'rheumatoi|\bra\b|polyarticular|juvenile idiopathic',
 'derm':r'psoria|hidradenitis|atopic|eczema|alopecia|dermatitis|urticaria|vitiligo|prurigo',
 'spine':r'spondyli|spondylo|ankylosing|axial spondyl|psoriatic arthritis',
 'gi':r'ulcerative colitis|crohn|inflammatory bowel',
 'repro':r'endometriosis|uterine fibroid|leiomyoma|hot fl[au]sh|vulvo|dyspareunia|menopaus|heavy menstrual',
 'difficult':r'lupus|systemic sclerosis|scleroderma|sj.gren|sepsis|acute respiratory|pneumoni|liver fibrosis|steatohepatitis|\bnash\b|advanced fibrosis|cirrhosis|ischemi|\bards\b|geographic atrophy|dry age.related|dry (?:amd|macular)|amyotrophic|cluster headache|chronic cough|pulmonary fibrosis|pulmonary arterial hypertension|osteonecrosis|steatosis|acute kidney injury|transplant|graft.versus',
 'lung':r'asthma|copd|cystic fibrosis|chronic obstructive|emphysema|bronchiectasis',
 'asthma':r'asthma', 'copd':r'copd|chronic obstructive', 'cf':r'cystic fibrosis|f508del',
 'lungfn':r'fev1|pulmonary function|lung function|bronchodilator|forced expiratory|inhalation|inhaler',
 'bp':r'blood pressure|essential hypertension|primary hypertension|hypertensive',
 'lipid':r'ldl|cholesterol|hyperlip|triglyceride|dyslipid',
 'diab':r'glucose|diabet|glycemi|glycaemi|hemoglobin a|insulin|hba1c',
 'metab':r'body weight|weight loss|obes',
 'hiv':r'\bhiv|human immunodeficiency|antiretroviral', 'hcv':r'hepatitis c|\bhcv\b',
 'inf':r'bacterial|urinary tract infection|skin infection|antibiotic|pneumonia|influenza|viral|sepsis|covid|sars-cov|coronavirus|fungal infection',
 'vaccine':r'vaccin|immunogenicity|immuni[sz]ation',
 'device':r'implant|stent|surgery|surgical|catheter|pacemaker|ablati|device|prosthe|defibrill|angioplasty|intraocular lens|percutaneous',
 'better':r'epilep|seizure|migraine|acne|rosacea|attention deficit|\badhd|angioedema|allerg|rhinitis|glaucoma|macular edema|neovascular|gout|constipation|anemia|anaemia|hypogo|neuromuscular|osteoporosis|nocturia|enuresis|insomnia|narcolepsy|hemophilia|haemophilia|pruritus|nausea|postoperative pain|dyskinesia|dry eye|overactive bladder|dystonia|spasticity|smoking cessation|hyperkalemia|hyperphosphat|short stature|growth hormone deficiency',
 'migraine':'migraine','ms':r'multiple sclerosis|demyelination',
 'covid':r'coronavirus|covid|sars-cov', 'prophylaxis':r'prophylaxis|prevention|prevent ',
 'advanced':r'hospitali[sz]ed|inpatient|serious|severe (?:covid|disease|pneumonia)|critical(?:ly)?|mechanical ventilation|hypoxi|intensive care|acute respiratory distress|respiratory failure',
 'early':r'(?:non|not)[ -]?hospitali[sz]ed|outpatient|mild to moderate|ambulatory|asymptomatic|early (?:covid|treatment)',
 'survival':r'overall survival|\bos\b|mortality', 'pfs':r'progression.free survival|\bpfs\b|disease.free survival|event.free survival',
 'os2':r'overall survival.{0,100}progression.free|progression.free.{0,100}overall survival|co.primary|dual primary',
 'hemetarget':r'chronic lymphocytic|chronic myeloid|myeloma|chronic myelogenous|\bcll|\bcml\b|plasma cell',
 'precision':r'her-?2.?(?:positive|overexpress)|braf|\begfr(?:.{0,30}mutat)|\balk[- ]?(?:positive|rearrang)|philadelphia|cd(?:20|19)[- ]?pos|brca|\bflt3|fgfr|ntrk|\bros-?1\b|high.pd|microsatellite instability|mismatch repair|\bmsi.h|\bhrd|mutated|harboring|harbouring|genotyp|eosinophil',
 'selected':r'\bpd[- ]?l1|positive|\+|expressing|biomarker|mutation|mutant|rearrange|gene (?:alteration|fusion)',
 'support':r'neutropenia|mucositis|neutrophil|anemia|anaemia|chemotherapy.induced|neuropath|breakthrough pain|cachexia|nausea|vomiting|grastim|g.csf',
 'adjuvant':r'\badjuvant|completely resected|following surgery|after resection|high risk of recurrence',
 'salvage':r'placebo|investigator.?s choice|physician.?s choice|best supportive|versus (?:chemotherapy|docetaxel|etoposide|sunitinib|everolimus|salvage)|previously treated|relapsed|refractory',
 'io_area':r'non.small.cell lung|nsclc|melanoma|renal cell|kidney cancer|mesothelioma|merkel|urothelial|head and neck',
 'io_low':r'ovarian|microsatellite stable|colorectal|glioblastoma|pancrea|prostate|breast|glioma|gastric',
 'late':r'late.stage|end.stage|resistant|refractory|severe |insufficient|uncontrolled|inadequate (?:response|control)',
 'surrogate':r'blood pressure|ldl|hba1c|glycemi|glycaemi|blood glucose|fev1|viral load|hemoglobin|bone mineral|cholesterol|triglyceride|lung function|growth hormone|intraocular pressure|growth velocity|body weight',
 'hard':r'cardiovascular (?:outcome|event|safety)|all[- ]cause|survival|death|mortality|hospitali[sz]|progression[- ]free|exacerbation|relapse prevention|preventi\w* (?:of )?(?:stroke|major|cardio)|morbidity',
 'change':r'dose[- ]?(?:response|ranging|finding|escalation)|different doses|two doses|three doses|dosing regimens|dose titration|dose adjustment|dose reduction|different (?:treatment|dosing) regimens|switching',
}
AGENT = {
 'doac':r'\w+xaban|dabigatran|pradaxa|edoxaban|\bdu[- ]?176b|factor xa|eliquis|xarelto',
 'glp':r'\w+(?:glutide|enatide|zepatide)\b|glp[- ]?1|ly3298176|ly2189265|ave0010|liraglutide|incretin',
 'sglt':r'\w+flozin|sglt[- ]?2|\bsglt|bi 10773|\bsodium.glucose|bms-?512148',
 'lipid':r'pcsk9|alirocumab|evolocumab|bococizumab|inclisiran|\w+vastatin|regn727|sar236553|statin|ezetimibe|bempedoic',
 'oldgly':r'\w+gliptin|dpp[- ]?4|glimepiride|insulin|metformin|bi 1356|rosiglitazone|pioglitazone',
 'heart':r'sacubitril|lcz[- ]?696|finerenone|mineralocorticoid receptor antagonist|spironolactone|eplerenone|entresto',
 'hrt':r'erythropoietin|epoetin|darbepoetin|\w+dustat|hif[- ]?ph|hypoxia.inducible|\w+feric|carboxymaltose|intravenous iron|ferric ',
 'jack':r'\w+(?:citinib|gotinib|cravacitinib)\b|\bjak|janus kinase|abt-?494|pf[- ]?04965842|bms-?986165|\btyk2|cp[- ]?690|ly3009104|glpg0634',
 'il':r'\w+(?:kinumab|kizumab|kumab)\b|brodalumab|ixekizumab|ustekinumab|ly2439821|anti[- ]?il|interleukin|\bil[- ]?(?:17|23|13|4|5|12)\b|tildrakizumab|guselkumab|risankizumab|abbv[- ]?066',
 'tnf':r'tnf|tumou?r necrosis factor|adalimumab|infliximab|etanercept|certolizumab|golimumab|humira|remicade|\bcdp870',
 'il6':r'il[- ]?6\b|sarilumab|tocilizumab|olokizumab|sar153191|interleukin[- ]?6|sirukumab',
 'th2':r'lebrikizumab|tralokinumab|dupilumab|regn[- ]?668|dupixent|nemolizumab|il[- ]?13\b|il[- ]?4\b',
 's1p':r'ozanimod|ponesimod|etrasimod|fingolimod|\w+imod\b|rpc[- ]?1063|\bs1p|sphingosine[- ]?1|fty720|apd334',
 'cftr':r'\w+caftor|cftr|vx[- ]?(?:445|661|770|809|659)',
 'viral':r'\w+(?:vir|fovir|gravir|buvir)\b|ritonavir|tenofovir|taf\b|tdf\b|gilead|sofosbuvir',
 'rheum':r'abatacept|rituximab|apremilast|\bil[- ]?1\b',
 'gut':r'vedolizumab|integrin|ustekinumab|ent[y]?vio|mln[- ]?0002|etrolizumab|m[a]?dcam|shp[- ]?647|ontamalimab',
 'resp':r'\w+(?:terol|sonide|asone)\b|umeclidinium|tiotropium|ipratropium|glycopyrronium|aclidinium|albuterol|salbutamol|long.acting (?:muscarinic|beta)|\blama\b|\blaba\b|respimat|montelukast',
 'allergy':r'benralizumab|mepolizumab|omalizumab|reslizumab|tezepelumab|tslp|il[- ]?5|anti[- ]?ige|anti[- ]?il',
 'cgrp':r'\w+gepant|cgrp|calcitonin gene|\w+(?:nezumab|zumab)\b|erenumab|ly2951742|bhv[- ]?3000',
 'sex':r'\w+golix|\bgnrh|gonadotropin.releasing|tak[- ]?385|obe[- ]?2109|elagolix|estradiol',
 'complement':r'eculizumab|ravulizumab|sutimlimab|anti[- ]?c5|terminal complement',
 'eye':r'ranibizumab|aflibercept|bevacizumab|brolucizumab|faricimab|vegf|\w+prost|timolol',
 'ms':r'ofatumumab|ocrelizumab|alemtuzumab|natalizumab|cladribine|fumarate|teriflunomide|\bcd20',
 'advanced':r'\w+(?:mab|nib|cept|tide|siran|leucel)\b|monoclonal|\w+ kinase inhibitor|antibod|enzyme replacement|recombinant',
 'bio':r'biosimilar|equivalence|\bbioequiv|similarity|biologic reference',
 'anti_pd':r'pembrolizumab|nivolumab|avelumab|cemiplimab|atezolizumab|durvalumab|ipilimumab|tislelizumab|keytruda|opdivo|tecentriq|pd[- ]?l?-?1\b|checkpoint inhibitor|medi4736|mpdl3280a|msb0010718c|mk[- ]?3475|bms[- ]?936558|ctla[- ]?4',
 'hemat':r'\w+brutinib|\w+clax|venetoclax|bt[kK]|\w+zomib|daratumumab|isatuximab|elotuzumab|lenalidomide|pomalidomide|cd38|bt[kK] inhibitor|bcr.abl|imatinib|dasatinib|bosutinib|nilotinib|ponatinib|cd19|\w+leucel',
 'targeted':r'\w+ciclib|\w+parib|\w+tinib|\w+rafenib|\w+metinib|\w+lisib|her-?2|\w+zumab|\w+vedotin|\w+tansine|\w+tecan|\w+govitecan|\w+deruxtecan|\w+lutamide|abiraterone|antiandrogen|androgen receptor|hormone receptor|\bparp|kinase inhibitor|antibody.drug conjugate|\badc\b',
 'cyto':r'\w+platin|\w+taxel|gemcitabine|pemetrexed|temozolomide|fluorouracil|cyclophosphamide|doxorubicin|oxaliplatin|\bfolfox|\bfolfiri|chemotherapy|radiation|radiotherapy',
 'advanced_support':r'\w+grastim|neutrophil|g[- ]?csf|epoetin|darbepoetin|luspatercept|\w+pitant|\w+setron',
 'control':r'placebo|sham', 'noninf':r'non[- ]?inferior|equivalence', 'super':r'superior',
 'prevent':r'prophylaxis|prevention|prevent ',
 'antiviral':r'antiviral|\w+vir\b|protease inhibitor|polymerase inhibitor|remdesivir|favipiravir',
 'neutral':r'neutraliz|neutralis|monoclonal|antibod|anti[- ]?(?:spike|sars)|\w+mab\b|\bregn',
 'lowcv':r'anti.inflammatory|methotrexate|colchicine|omega[- ]?3|aspirin|vitamin|inflammation|statin.intolerant|\bpufa',
}
AREA = {k:re.compile(v) for k,v in AREA.items()}
AGENT = {k:re.compile(v) for k,v in AGENT.items()}


def evaluate(a,g,cancer,usage,approved,off,arms,n,year,phase,industry,age):
    # Ordinal expectations on an approximate log-odds scale, mainly for
    # confirmatory trials. Mechanism activity and difficulty of endpoint.
    cv = a['cardio_end'] or (a['ckd'] and (n>1700 or a['hard']))
    acute = a['stroke']
    difficult = a['difficult'] or a['pain'] or a['prog'] or a['cog']
    evidence = 0.
    barrier = 0.
    unusual = 0
    blind = g['control']
    surrogate = a['surrogate'] or a['lungfn']
    cardio_drug = g['sglt'] or g['glp'] or g['lipid'] or g['doac'] or g['heart']
    if a['covid']:
        if a['vaccine'] or a['prophylaxis'] and g['neutral']:
            evidence = 1.65
        elif g['neutral'] and (a['early'] or not a['advanced']):
            evidence = 1.05
        elif g['antiviral'] and (a['early'] or not a['advanced']):
            evidence = .57
        else:
            barrier=.72 + .28*a['advanced']
    elif cancer and not (a['ra'] or a['derm'] or a['gi']):
        if a['support'] and g['advanced_support']:
            evidence=1.05
        else:
            barrier=.82+.48*off+.38*a['adjuvant']+.27*(arms>=3)
            if a['os2']:barrier+=.36
            if usage>=3:
                evidence=1.94
            elif approved or usage>=2:
                evidence=1.06
            elif usage>=1:
                evidence=.29
            if a['precision'] and (g['targeted'] or g['hemat'] or g['anti_pd']): evidence+=.85
            if a['hemetarget'] and g['hemat']:evidence+=.82
            elif a['selected'] and g['targeted']: evidence+=.19
            if g['anti_pd']:
                if a['io_area']:evidence+=.42
                if a['io_low']:barrier+=.36
                if not usage and not a['io_area']:barrier+=.23
            if a['salvage'] and (g['targeted'] or g['hemat'] or g['anti_pd']):evidence+=.28
            if g['cyto'] and not (g['targeted'] or g['anti_pd'] or approved):barrier+=.26
            if age<1100 and usage<2:barrier+=.31
    elif a['cog']:
        barrier=1.65
    elif a['pain'] or a['psych'] or a['prog']:
        barrier=.84 if a['pain'] else .61
        if a['prog'] and a['ms'] and g['ms']:evidence=.82
    elif a['ra'] or a['derm'] or a['spine']:
        if g['jack'] or g['tnf']:evidence=1.57
        elif (g['il'] and (a['derm'] or a['spine'])) or (g['th2'] and a['derm']):evidence=1.78
        elif g['rheum'] or g['il6']:evidence=1.05
        elif g['advanced']:evidence=.85
        else:evidence=.18
    elif a['gi']:
        barrier=.63
        evidence=(1.34 if g['jack'] or g['il'] or g['tnf'] else 1.06 if g['gut'] or g['s1p'] else .36*g['advanced'])
    elif a['hiv'] or a['hcv']:
        if a['hcv']:evidence=1.04 if g['viral'] and year>=2013 else .34
        else:
            evidence=.25
            if not blind and arms>=3:barrier=.51
    elif a['vaccine']:
        barrier=.25 if not g['noninf'] else 0.
    elif a['inf']:
        barrier=.51 if not g['noninf'] else .08
    elif g['hrt'] and not a['hf']:
        evidence=.97
    elif cv or a['throm']:
        # Differentiate hard CV outcomes from clotting or risk factor endpoints.
        barrier = .89 if cv else .52
        if g['sglt'] and year>=2016:
            evidence=2.05 if year>=2020 and (a['hf'] or a['ckd']) else 1.51
        elif g['glp'] and year>=2017:evidence=1.48
        elif g['lipid']:evidence=1.49 if year>=2016 else 1.10
        elif g['heart']:evidence=1.36
        elif g['doac']:
            evidence=.44 if acute and not a['throm'] else 1.36
            if g['noninf']:evidence+=.16
        elif g['oldgly']:barrier+=.32
        elif a['device']:evidence=.6
        elif surrogate and not a['hard']:evidence=.68
        if g['lowcv'] and not cardio_drug:barrier+=.13
        if a['hf'] and not (g['heart'] or g['sglt'] or g['hrt']):barrier+=.24
    elif a['ms']:
        if g['s1p'] or g['ms']:evidence=1.05
        elif g['advanced']:evidence=.53
        else:evidence=.16
    elif a['repro']:
        evidence=1.42 if g['sex'] else .4
    elif a['diab'] or a['lipid'] or a['metab'] or a['bp']:
        evidence=1.05 + .32*(g['glp'] or g['sglt'] or g['lipid'] or g['oldgly'])
        if a['metab'] and not (g['glp'] or a['diab']):evidence=.25
        if (a['ckd'] or a['esrd']) and g['sglt']:barrier=.84
    elif a['migraine'] and g['cgrp']:evidence=1.8
    elif a['cf'] and g['cftr']:evidence=1.88
    elif a['lung']:
        if g['resp']:evidence=.82+.4*surrogate
        elif g['th2'] or g['allergy']:evidence=.87
        else:evidence=.2
        if a['hard']:barrier=.41
    elif difficult:barrier=1.0
    elif a['better'] or g['complement']:
        evidence=.65+.5*(g['advanced'] or g['eye'])
    elif a['device']:evidence=.4
    elif surrogate:evidence=.51
    else:unusual=1
    if g['noninf'] and g['super']:barrier+=.39
    if g['bio'] and g['noninf']:evidence+=.49
    if a['change']:barrier+=.34
    # Multiple arms can lead to many primary p-values. All need to pass.
    barrier+=.2*(arms==3)+.50*(arms==4)+.94*(arms>=5)
    if not cancer and not cv and not difficult and blind:evidence+=.1
    score=evidence-barrier
    if not industry:score=.6*score-1.10
    elif phase in [1,1.5,2,.5]:score=.7*score-1.00
    elif phase==4:score=.85*score-.11
    elif phase!=3:score=.75*score+.04
    return [evidence,barrier,score,cv,surrogate,difficult,cardio_drug,unusual]


def compute(s,z,ef,year):
    res=[]
    for (brief,official,summary,cond,details), (arms,n,ind,phase,start), (cancer,usage,approved,off) in zip(
        s[['brief_title','official_title','brief_summaries','condition','detailed_descriptions']].fillna('').itertuples(index=False,name=None),
        z[['number_of_arms','enrollment','ind','phase','start_year']].itertuples(index=False,name=None),
        ef[['e_cancer','e_use','e_approved','e_off']].itertuples(index=False,name=None)):
        title=(brief+'; '+official).lower()
        disease=title+'; '+cond.lower()
        agent=title+'; '+summary[:600].lower()
        a={k:bool(p.search(disease)) for k,p in AREA.items()}
        # Additional survival targets in the trial description.
        for k in ('survival','pfs','os2'):
            a[k] |= bool(AREA[k].search(agent))
        g={k:bool(p.search(agent)) for k,p in AGENT.items()}
        out=evaluate(a,g,cancer,usage,approved,off,arms,n,year,phase,ind,(year-start)*365)
        res.append(out+list(a.values())+list(g.values()))
    names='evidence barrier score cv surrogate_cl difficult class_cv unusual'.split()+[x if x!='difficult' else 'difficult_area' for x in AREA]+['agent_'+k for k in AGENT]
    return pd.DataFrame(res,index=s.index,dtype='float32',columns=['b_'+k for k in names])
