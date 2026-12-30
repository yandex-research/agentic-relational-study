"""Clinical concept features. Patterns apply at different scopes (primarily to
study titles, not the exclusion criteria). Separate markers of likely endpoint
and comparator from markers of trial design and writeup."""
import re
import pandas as pd
import numpy as np

# Broad indications and endpoints; these are deliberately nonexclusive.
INDICATIONS = {
    'diabetes': r'diabet|t[12]dm|t[12]d\b|glyc[ea]|hba1c|insulin|glucose|a1c\b',
    't2dm': r'type (?:2|ii) diab|t2d|type ii?2?dm|metformin|glyc[ae]emic control|glycemic control|glitazone|\w+(?:gliptin|gliflozin|glutide)',
    'weight': r'\bobes|overweight|weight loss|weight management|body weight|body fat|adiposity|bariatric',
    'lipid': r'cholester|lipoprotein|triglycer|\bldl\b|\bhdl\b|\w+lipidem|\blipids?\b|pcsk9|\w+statin\b',
    'bp': r'(?<!pulmonary )hypertension|blood pressure|hypertensive',
    'heme': r'ana?emia|iron deficien|thrombocytopen|neutropenia|h[ae]+moglobin|platelet count|h[ae]+mophili|bleeding disorder|coagulation factor|erythropoi',
    'bone': r'osteoporo|osteopen|bone mineral|bone mass|bone density',
    'endo': r'testosterone|androgen deficien|hypogona|growth hormone|endocrine|short stature|acromegal|parathyroid|hyperkal|hyperuri|gout|secondary hyper|\bpotassium|menopaus|hot fl[au]sh|vasomotor symptom',
    'skin': r'psoria|dermatitis|eczema|alopecia|vitiligo|pruritu|urticaria|acne|rosacea|actinic keratos|tinea|onychomycosis|impetigo|seborrh|folliculitis|lichen|\bskin|dermatolog|dandruff',
    'psor': r'psoria|atopic dermatitis|eczema|urticaria',
    'rh': r'rheumatoid|psoriatic arthritis|spondyli|spondylo|juvenile idiopathic arthritis',
    'aesthetic': r'aesthetic|cosmetic|augmentation|glabellar|\bchin\b|nasolabial|wrinkl|facial|botulinum|botox|\bfold|hair growth|hair loss|crow.?s feet',
    'resp': r'asthma|bronchodil|bronchial|\bcopd|chronic obstruct|obstructive (?:airway|pulmonary)|fev1|bronchoconstrict|pulmonary function|lung function',
    'allergy': r'allergic|rhinitis|\ballerg\w*|pollen|\bgrass\b|\bmites?\b|allergy|rhinoconjunct|nasal poly|chronic rhinosinusitis',
    'eye': r'glaucoma|ocular hypertension|intraocular|eye pressure|macular (?:edema|degeneration)|retinopathy|\bamd\b|visual acuity|refraction|myopia|cataract|contact lens',
    'dryeye': r'dry eye|keratoconjunctivitis sicca|ocular surface',
    'oral': r'gingivi|teeth|dental|dentifrice|tooth|oral health|periodont|plaque (?!psor)|mouthwash',
    'gi': r'constipation|fecal incontinence|heartburn|esophagitis|gastroesophageal|bowel (?:movement|preparation|cleansing)|bowel prep|\bgerd\b|erosive reflux|dyspepsia|reflux disease',
    'gu': r'prostatic hyper|overactive bladder|urinary (?:incontinence|tract symptom)|nocturia|erectile dysfunct|urolog|enuresis',
    'ibd': r'crohn|ulcerative colitis|inflammatory bowel|\bibd\b|irritable bowel|\bibs\b|enteritis',
    'hep': r'hepatitis c|\bhcv\b|\w+(?:buvir|asvir|previr)\b',
    'hiv': r'\bhiv|\baids\b|immunodeficiency virus|antiretroviral|hepatitis b|\bhbv\b',
    'virus': r'viral|virus|respiratory syncytial|influenza|dengue|sars cov|covid|herpes',
    'infection': r'infection|infected|bacteri|antibiotic|antimicrob|pneumoni|tuberculosis|malaria|fungal|\binfectious|septic|sepsis|clostridi',
    'vaccine': r'vacci|immunogeni|immuni[zs]ation|inoculat|booster',
    'heart': r'heart failure|cardiac failure|ejection fraction|\bhfref|\bhfpef|\bchf\b|cardiomyopathy|\bhf\b|pulmonary (?:arterial )?hypertension',
    'cvd': r'cardiovasc|coronary|myocardial|arterial|ischemi|ischaemi|atherosclero|infarct|\bheart\b|heart disease|ventricular|perfusion|\bcardia|vascular|fibrillation|\bstroke|stent|cardiopulmon|thrombo|embolism|angioplasty|infarction',
    'kidney': r'(?:renal|kidney) (?:failure|disease|insufficien|injury|impairment)|dialysis|\bckd\b|\besrd\b|nephropathy|nephrotic',
    'organ': r'cirrho|\bnash\b|\bnafld\b|hepatitis|fatty liver|fibrosis|fibrotic|transplant|organ failure|graft|systemic lupus|scleroderma|\bsle\b|sj.gren|lupus|systemic sclerosis|amyloido|cystic fibrosis',
    'ca': r'cancer|carcinoma|neoplasm|metasta|tumou?r|malignan|glioma|glioblastoma|melanoma|sarcoma|oncolog|\bnsclc|\bsclc|\brcc\b|\bcrc\b|\bcrpc|\bher ?2|\balk positive|\begfr mutated|castrat|antineoplastic|chemotherap|radiotherapy|radiation therap',
    'adv': r'metasta|advanced|recurrent|progressi(?:ve|on)|inoperable|unresectable|refractory|chemore|\bstage (?:iv|4|iii)|relapsed|resistant|line treatment|second line|subsequent|third line|first line',
    'solid': r'colorectal|pancrea|gastric|ovarian|adenocarcinoma|gastroesophageal junction|oesophageal|biliary|gliom|glioblas|\bgist\b|glioblast|liver cancer|cervical cancer|head and neck|colon cancer|lung cancer|\bnsclc\b|hepatocellular|carcinoma|esophageal cancer|small cell lung|solid tumo',
    'bloodca': r'leuk[ae]|lymphom|myelom|myelodys|myeloid|myelofibro|hematolog|haematolog|\bcll\b|\baml\b|\bcml\b|\bmds\b|stem cell|\bnhl\b|myeloproliferative',
    'neurodeg': r'alzheimer|dementia|parkinson|huntington|cognitive (?:impairment|decline|dysfunction)|frontotemporal|multiple system atrophy|amyotrophic lateral|\bals\b|\bmci\b|neurodegener|lewy body|memory loss',
    'neuro': r'neurolog|neuropath|brain|sclerosis|neurodegener|cogniti|cerebral|spinal cord|neuropsych|neurodevelopment|dystrophy|\bms\b|head injury',
    'seizure': r'epilep|seizure|convulsion',
    'mental': r'psychos|psychia|schizo|psychotic|\bpsychol|depress|affective|\bmdd\b|mania\b|bipolar|anxiet|panic|autis|suicid|post.?traumatic stress|\bptsd\b|stress disorder|mental health|obsessive|compulsive|psychotherapy|mood disorder|anorexia|personality disorder',
    'adhd': r'adhd|attention deficit|hyperactivity disorder',
    'sleep': r'\bsleep|insomnia|narcolep|apnea|apnoea|restless leg|wakefulness|sleepiness',
    'addict': r'cocaine|methamphetamine|addict|smok|cigarette|tobacco|nicotine|substance|\bquit|abuse|alcohol|cannabis|marijuana|dependence|methadone|opioid use disorder',
    'pain': r'pain|analgesi|migraine|headache|fibromyalgia|osteoarthri|\bopioid|\bopiate|nocicept|neuralgia|\bmorphine',
    'headache': r'migraine|headache|cephalalgia',
    'surg': r'(?:(?:peri|pre|post|intra) ?op(?:erati|\b))|surg|an[ae]+sthe|laparo|resection|arthro|nerve block|epidural|reconstruction|operating room|undergoing|operated|endoscop|ectomy|\bincision|incisional|catheter|sedation|\bdental extraction|transfusion|general anesthesia|intubat',
    'obg': r'\blabo[u]?r\b|(?:pre ?|post ?)?partum|postnatal|obstetric|ca?esarean|gestation|pregnan|prematur|infant|neonat|newborn|birth|pre ?term|maternal|childbirth|lactat|breastfeed|oxytocin|fertil',
    'acute': r'\bicu\b|intensive care|critically ill|hospitali|acute (?!pain)|emergency|ventil|cardiac arrest|trauma(?!tic stress)|neonatal|\bacutely|critical care|mechanical ventilation|critical illness|life threatening|injury|resuscita|inpatient|hypoxi|lung injury|\bar[d]?s\b|sepsis|septic shock|respiratory (?:distress|failure)',
    'mort': r'mortality|survival|death|morbidity|mortal|\bevents\b|recurrence|morbidity|prognosis|\bprogression free|cardiovascular outcomes|\bcomplication|exacerbation|hospitali[zs]ation|all cause|\bincidence|designed to prevent|adverse outcomes|admission',
    'behave': r'behavio|counsel|adherence|cessation|self management|education|psychotherapy|motivational|\bgroup therap|self efficacy|quality of life|\bpeer|coping|mindful|\bparent|family based|\blifestyle|caregiv|well being|empower|yoga|meditation|psychosocial|prevention program',
    'service': r'\bcare\b|\bprogram|improving|consultation|management|\bpolicy|services|uptake|support|screening|disparit|cost|practice|satisfaction|implementation|engagement|treatment outcome|patient reported|clinical outcome|counseling|utilization|healthcare|providers?|health care|physician',
    'digital': r'digital|mobile|web based|tele|internet|computer|electronic|messag|phone|online|remote|\bapp\b|video|virtual|interactive',
    'nutrition': r'diet|food|meal|milk|nutrition|feeding|calori|supplement|beverage|\bfat\b|carbohydrate|protein intake|fiber|fruit|coffee|caffeine',
    'exercise': r'exercise|walking|\bgait|fitness|muscl|physica|motor function|rehabilitation|rehab\b|\btraining|balance|treadmill|resistance training|workout|posture|aerobic|running|athlet|cycling',
    'objective': r'\blevels?\b|\bconcentration|\bbiomarker|\bmarker|metaboli|body composition|vital sign|\bprofile|biochemical|blood flow|blood pressure|absorption|oxidative|\bvolume|metabolism|circulation|insulin|secretion|sympathetic|resting|metabolic|inflammat|blood glucose|glucose|\bflux|muscle|\bexpression|\bplasma|\bserum|tissue|cytokine|antibody response|\bviral load|gene |physiolog|\bpeak\b|energy expenditure|fat oxidation|endothelial function|immunologic|immune response|vascular function|\bdensity|hormone|\bthreshold|\bthickness|hemodynamic|sensitivity|reaction time|electro|\bclamp|activation',
    'image': r'magnetic resonance|\bmri\b|\bfmri\b|\bct\b|tomography|ultrasound|\bpet\b|imaging|radiograph|endoscop|visuali[sz]|microbiom|electroencephalo|\beeg\b|pathophysiolog|detect|locali[sz]ation|diagnos|predict|validation|accuracy|identification|sensitivity and specificity|assay|characterization|\bscan\b',
    'device': r'device|implant|pacing|prosthe|laser|ultrasound|stimulat|electric|radiofrequency|invasive|ablation|system\b|stent|wearable|\brobot|monitoring|\bsensor|catheter|pump|lens|\brobot|\bguided|technology',
    'mech': r'mechanism|\brole\b|association|acute effect|responses? to|\binfluence|modulation|contribution|correlation|correlate|regulation|within subject|function of|effect of different|effects? of acute|relationship|characteri[sz]|patterns? of|dose response|dependen[ct]|understanding|induced|experimental|\bchallenge|\bstimulation|\blaboratory',
    'pk': r'pharmacokin|pharmacodyn|bioequiv|bioavailab|drug interaction|\bpk\b|\bpk pd|absorption|food effect|dose proportional|exposure response|qt[cf]? interval|\bqtc|interaction (?:of|between)',
    'subjective': r'\bsymptom|\bfunction|\bscore|\bsatisfaction|\bquality of life|\bdistress|\bdiscomfort|\bperceived|\bperception|\bfatigue|\bseverity|patient reported|\battitude|\bsurvey|\bdisability|\bpreference|\bcraving|experience|\bstress|\bwell being|\bmanagement|\brelief',
}

# Descriptions of experimental therapy and comparison groups
DESIGN = {
    'placebo': r'placebo|pbo\b',
    'sham': r'\bsham|wait ?list|waiting list|no treatment|untreated',
    'compare': r'compar|versus|\bvs\b|either|different|between|better than|relative to|difference',
    'active': r'active (?:agent|compar|control|treatment|refer|drug)|head to head|active and placebo|double dummy|usual care|standard of care|conventional|alternative|standard (?:treatment|therapy|care)|comparing two|two different|routine (?:care|treatment)|treatment as usual|equivalent to',
    'ni': r'non ?inferior|\bequivalence|bioequiv|not (?:clinically |statistically |significantly )?(?:inferior|worse)|no worse|as (?:good|effective|efficacious)|similar (?:efficacy|effect|to)|bio ?similar|comparable (?:to|efficacy)',
    'superior': r'superior|(?:better|more effective|greater|faster) than|whether .{1,100} more effective|\boutperform',
    'addin': r'adjunct|add (?:on|to)|adding|adjuvant|in addition to|additional benefit|on top of|adjunction',
    'combo': r'combin|\bplus|with or without|and or|together with|concomitant|co ?administer|co ?administration',
    'mono': r'monotherap|alone',
    'dose': r'\bdoses?\b|\bdosing|\bdosage|\bmg\b|\bmcg\b|milligram|\bregimen',
    'doserange': r'dose (?:response|finding|determ|escalation|ranging)|different doses|two doses|multiple doses|three doses|dose levels',
    'continue': r'extension|long term|continuation|roll ?over|recurrence|sustain|relapse|maintenance|maintain|withdrawal|withdrawing|discontinuation|responders|responded|open label period|previous study|completed (?:study|a|the|trial)',
    'severe': r'moderate to severe|moderately to severely|moderate or severe|moderate and severe|moderate severe|uncontrolled|poorly controlled|inadequate|insufficient',
    'mild': r'\bmild|early stage|asymptomatic|subclinical',
    'pilot': r'\bpilot|feasibil|proof of|explorator|preliminary|first in|investigator initiated|investigator sponsored|initial study|proof of concept|explore|first human|early phase|\bnovel|open pilot|signal finding',
    'pivotal': r'pivotal|confirmatory|registration trial|\bphase (?:3|iii)\b|phaseiii|phase3|post ?market|post approval|\bdefinitive',
    'blind': r'blind|masked|masking',
    'multic': r'multi (?:cent|site|nat)|multi(?:cent|site|nat)|multi institutional|international',
    'efficacy': r'efficacy|efficacious',
    'effectiveness': r'effectiveness',
    'safety': r'safety', 'tol':r'tolerab',
    'prevent': r'prevent|prophyl|risk of|protect|delay|progression|reduce the incidence',
    'treat':r'treat|therapeutic',
    'reduce':r'reduc|decreas|improv|increas|enhanc|efficien',
    'evaluate':r'evaluat|assess|determine|investigate|demonstrate',
    'whether':r'\bwhether|\bif\b|\bcan\b|\bwill\b|hypothes|it is not known|\bmay\b|how well',
    'single':r'single (?:arm|group)|one arm|open label|non ?random|before and after|historical|pre post|retrospective|within (?:patient|subject)|paired|before and|single cohort',
    'healthy':r'healthy|normal volunteers',
    'japan':r'japan|korean|chinese|\bchina|asian|taiwan',
    'child':r'child|adolescen|p(?:a?e)diatric|you(?:ng|th)|boy|girl|teen',
    'older':r'older|elderly|aged|ageing|\baging|geriatric|\bseniors?',
    'topical':r'topical|cream|ointment|\bgel\b|\bdrops|\blotion|foam|shampoo|\bpatch\b|solution|\blocal\b',
    'subcut':r'subcutaneous|\binject|intramuscular|needle|implant',
    'oral_tx':r'oral|\btablet|capsule|\bonce daily|\bonce weekly',
    'iv':r'intravenous|infusion|\biv\b administration',
    'mab':r'\w+(?:mab|cept|cizumab|zumab|ximab|kinra|cog alfa|octocog)\b|monoclonal|\banti (?:il|tnf|cd|ige|pd)|\binterleukin',
    'nib': r'\w+(?:nib|parib|ciclib|lisib|rafenib|rubicin)\b|kinase inhibitor|\btyrosine',
    'steroid':r'\w*(?:steroid|asone|nisolone|esonide|tropium|terol|sonide|tinib|lukast)\b',
    'mechanism':r'inhibitor|antagonist|agonist|\btarget|antibody|receptor|blocking|blocker|analogu?e|modulator|selective',
    'innovative':r'gene therapy|rna\b|stem cell|regenerative|novel|first in class|cell therapy|cellular therapy|investigational|experimental',
    'otc':r'vitamin|mineral|supplement|herbal|probiotic|melatonin|omega|fish oil|extract|botanical|oil\b|acupuncture|alternative medicine|natural product',
}

# High effect-size pharmacological families with short, objective or
# semi-objective readouts. Apply separate features for indication matches.
POTENCY = {
    'met':r'\w*(?:gliflozin|gliptin|glitazone|glutide|tide|glinide|metformin|acarbose|glargine|lispro|aspart|glulisine|degludec|detemir)\b|glp 1|sglt|incretin|dpp 4|insulin|exenatide|\bsulfo?n[y]?lurea|gluca?gon like',
    'lip':r'\w*(?:statin|cumab|ciran|mipide|vinacumab|ezetimibe|evolocumab|fibrate|bempedoic)\b|pcsk9|omega 3|apolipoprotein|alirocumab|inclisiran',
    'cytok':r'\w+(?:mab|cept|itinib|citinib|acitinib|milast|imod|limumab|numab|olizumab|kinra)\b|\b(?:jak|il|tnf|interleukin|anti tnf|dmard|biologic)',
    'checkpoint':r'pembrolizumab|nivolumab|ipilimumab|durvalumab|atezolizumab|avelumab|cemiplimab|\bpd 1|\bpd l1|\bpdl1|keytruda|opdivo|checkpoint|ctla',
    'marker':r'\begfr|\bher ?2|\balk\b|\bbraf|\bvegf|\bbrca|(?:receptor|expression) positive|mutat|positive (?:advanc|metastatic|breast|cancer)|\bcd\d|\bjak|\bparp|\bcar t|\bcdk|\bbtk',
    'botox':r'\w*botulin|botox|dysport|juv.derm|hyaluronic acid|\bfiller|\brhabot',
    'airways':r'\w*(?:terol|tropium|sone|sonide|mab|lukast|clidinium)\b|bronchodilator|corticosteroid|\blaba\b|\blama\b|\bics\b|anti ige|interleukin',
    'pressure':r'\w*(?:sartan|pril|dipine|thiazide|olol|oprost)\b|ace inhibitor|angiotensin|thiazide|renin inhibitor',
    'hcv':r'\w*(?:buvir|asvir|previr)\b|direct acting antiviral|daa regimen',
    'cgrps':r'\w+(?:gepant|triptan|nezumab|zumab|numab)\b|\bcgrp',
    'opioid':r'opioid|morphine|fentanyl|caine\b|analgesi|narcotic|\bblock\b|\bopiates?\b|anesthetic|ketorolac|gabapentin|acetaminophen|pregabalin|oxycodone|tramadol',
}

REPORT = {
    'stop':r'\bfutil|lack of efficacy|not meet (?:the |its |a )?(?:pre|primary|endpoint)|prematurely|premature termination|terminat(?:ed|ion) (?:early|of (?:the|this) (?:study|trial))|early (?:termination|closure)|was (?:stopped|closed)|was terminated|insufficient (?:accrual|enrollment)|poor accrual|slow (?:accrual|recruitment)|stopped early|did not (?:achieve|demonstrate|show)|discontinued (?:early|due to)|not statistically significant|no (?:clinically |statistically )?significant difference',
    'interim':r'\binterim|sample size re|enrollment (?:closed|stopped)|data monitoring|\bdsmb\b|\bdmc\b|\bdecision|amendment|was amended',
    'termin':r'terminat|stopped|lack of|prematur|insufficient|unable to|discontinu|insufficient|inadequate|\bfailed|did not|unexpected|limited|instead of',
    'hypoth':r'\bhypothes|\bwe believe|\bour |we (?:aim|propose|plan|will|expect)|the investigators',
    'medicalclaim':r'approved|authorized|commercially|available|standard of care|marketed|licensed|brand|market|widely used|effective treatment|currently used|shown to be effective|already',
    'statistics':r'\bpower|expected|assum|enroll|planned|primary endpoint|sample size|randomization ratio|statistic|\b\d+ participants|\b\d+ subjects|\b\d+ patients',
    'multip':r'primary (?:endpoints|outcomes|goals|objectives|efficacy measures)|co primary|primary outcome measures|multiple (?:comparisons|outcomes)|one or more|secondary (?:endpoint|outcome)',
    'results':r'\bresults|\bwere|\bwas|\bhad|enrolled|participated|completed|randomized to|assigned to|showed|found|demonstrated|reported|concluded',
    'comparison':r'\bsuperiority|non ?inferior|differences? between|significantly|significance|adverse event|safety and tolerability',
    'constraint': r'speaking|read and write|english language|speak english|understand english|smartphone|access to the internet|self report|questionnaire',
}


def clean(x):
    return x.fillna('').str.lower().str.replace('[^a-z0-9]+',' ',regex=True)


def make(db,d):
    # Study text; don't let terms appearing only in the exclusion criteria
    # masquerade as the indication being treated.
    b = clean(d.brief_title); o = clean(d.official_title); s = clean(d.brief_summaries)
    t = b+' '+o
    alltxt = t+' '+s
    mesh = clean(db.condition.groupby('nct_id').mesh_term.agg(' '.join).reindex(d.index))
    indications = t+' '+mesh
    interventions = clean(db.intervention.groupby('nct_id').mesh_term.agg(' '.join).reindex(d.index))
    dsc = s+' '+clean(d.detailed_descriptions)
    bp = clean(d.baseline_population)
    x = {}
    def pats(source,regexes,prefix):
        for k,r in regexes.items():
            x[prefix+k]=source.str.contains(r).values
    pats(indications,INDICATIONS,'i_')
    pats(alltxt,DESIGN,'t_')
    pats(alltxt+' '+interventions,POTENCY,'ph_')
    pats(dsc+' '+bp,REPORT,'r_')
    pats(bp,{'fas':r'full analysis|\bfas\b','safety':r'safety|took at least', 'itt':r'intent|\bitt\b|mitt\b',
             'all':r'all random|all participants|all subjects','dose':r'dose|exposed|treat',
             'completer':r'completed|completer|finished|evaluable|per protocol|as treated',
             'drop':r'withdrew|withdraw|dropped|dropout|exclude|discontinu|did not|not included|lost|unable|only|except|missing|terminated',
             'number':r'\d{2,}'},'b_')
    pats(indications,{'cancer':r'\bmalignan|\boncolog|carcin|\bcancer|tumou?r|neoplasm|\bmetasta|melanoma|sarcoma|glioma|\bnsclc|hepatoma|\bleuk[ea]|lymphoma|\bmyeloma|myeloid|immunotherap|chemotherap|radiotherapy|castration|myelodys'},'')
    pats(t,{'placebo':r'placebo','vs':r'\bvs\b|versus|compar','biol':r'\w+(?:mab|nib|cept|milast|vir|parib|tide|gliflozin)\b', 'effect':r'\beffects? of|\binfluence|\bimpact','term':r'(?:week|month|year|day)s?\b','safety':r'safety and efficacy|efficacy and safety','adjunct':r'adjunct|adjuvant','dose':r'\b\d+ ?(?:mg|mcg|g\b|mm|ml)\b'},'title_')
    pats(clean(d.criteria),{'english':REPORT['constraint'],'labs':r'hba1c|\bldl\b|\bhdl\b|cholesterol|glycosylated|\bfasting plasma|lipoprotein|fasting glucose',
              'cancer':r'measurable disease|histologically|\becog|performance status|recist|histologic|confirmed cancer|metastatic|malignant neoplasm|\btumou?r|\bchemotherap',
              'psych':r'\bdsm\b|\bham\b|suicid|antidepressant|major depressi|schizo|bipolar',
              'pain':r'\bpain|opioid|\banalges|\bmorphine', 'severe':r'severity|\bscore|scale|symptom|at least (?:two|\d+)|frequen'},'c_')
    # Brand and molecule codes
    x['brand'] = (d.brief_title+' '+d.official_title.fillna('')+' '+d.brief_summaries).str.contains(r'®|™|\([RT]M?\)').values
    # Empirical design cues: resolution of phase III power, control comparisons,
    # likelihood of more than one test, or a test of change within subjects.
    ind = d.source_class.eq('INDUSTRY').values
    rnd = d.allocation.eq('Randomized').values
    phase3 = d.phase.eq('Phase 3').values
    x['no_placebo'] = rnd & ~(x['t_placebo']|x['t_sham'])
    x['vs_active'] = x['no_placebo'] & (x['t_compare']|x['t_active'])
    x['vs2'] = x['vs_active'] & d.number_of_arms.eq(2).values
    x['possibly_equiv'] = x['t_ni'] | (x['vs_active'] & (x['i_hiv']|x['t_combo']|x['t_active']))
    x['secondary'] = (x['t_addin']|x['t_combo']|x['t_continue']|x['t_prevent']|x['i_mort']) & ~x['t_mono']
    x['confirm'] = ind & (phase3|x['t_pivotal']) & x['t_placebo']
    x['ind3'] = ind & phase3
    x['insufficient'] = rnd & (d.enrollment.values < d.number_of_arms.values*25) & d.intervention_model.eq('Parallel Assignment').values
    x['any_vs'] = rnd & (x['t_compare']|x['t_placebo']|x['t_active']|x['t_sham'])
    x['placebo2'] = x['t_placebo'] & d.number_of_arms.eq(2).values
    x['parallel2'] = d.intervention_model.eq('Parallel Assignment').values & d.number_of_arms.eq(2).values
    x['add_active'] = x['secondary'] & (x['title_vs']|x['t_compare'])
    x['ca_adv'] = x['i_ca'] & x['i_adv']
    x['ca_mab'] = x['cancer'] & (x['t_mab'] | x['t_nib'])
    x['ca_marker'] = x['cancer'] & (x['ph_marker'] | x['ph_checkpoint'])
    x['ca_nonspec'] = x['i_ca'] & ~x['ca_marker']
    x['surg_pain'] = x['i_surg'] & (x['i_pain'] | x['ph_opioid'])
    x['immune'] = x['i_psor']|x['i_rh']|x['i_ibd']
    x['surro'] = x['i_diabetes'] | x['i_lipid'] | x['i_bp'] | x['i_heme'] | x['i_bone'] | x['i_endo']
    x['metab'] = x['i_diabetes'] | x['i_weight'] | x['i_lipid']
    x['measurable'] = x['surro'] | x['i_skin'] | x['i_oral'] | x['i_hep'] | x['i_image'] | x['i_aesthetic'] | x['i_resp'] | x['i_eye'] | x['i_allergy']
    x['hard_neuro'] = x['i_neurodeg'] | x['i_mental'] | x['i_addict'] | x['i_pain'] | x['i_neuro']
    x['complex'] = x['i_ca'] | x['i_acute'] | x['i_mort'] | x['i_heart'] | x['i_organ'] | x['i_obg'] | x['i_kidney'] | x['i_cvd']
    x['highrisk'] = x['hard_neuro'] | x['complex'] | x['i_surg']
    x['risk2'] = x['highrisk'] & ~x['measurable']
    x['efficacious'] = (
        (x['ph_met'] & (x['i_diabetes']|x['i_weight'])) | (x['ph_lip'] & x['i_lipid']) |
        (x['ph_cytok'] & (x['immune'] | x['i_skin'] | x['i_allergy'])) |
        (x['ph_airways'] & x['i_resp']) | (x['ph_hcv'] & x['i_hep']) |
        (x['ph_pressure'] & (x['i_eye'] | x['i_bp'])) | (x['ph_cgrps'] & x['i_headache']) | (x['ph_botox'] & x['i_aesthetic']))
    x['eff_placebo'] = x['efficacious'] & x['t_placebo']
    x['physiol'] = x['i_objective'] | x['i_image'] | x['i_mech'] | x['i_pk'] | x['i_nutrition'] | x['i_exercise']
    x['subjective'] = (x['i_subjective']|x['i_pain']|x['i_addict']|x['i_mental']|x['i_behave']) & ~x['physiol']
    x['stress'] = (x['i_mort']|x['i_obg']|x['i_acute']|x['i_surg']) & (x['t_prevent']|x['t_addin']|x['i_pain']|x['t_compare'])
    x['amenable'] = (x['measurable']|x['physiol']|x['efficacious']|x['i_device']) & ~x['complex']
    return pd.DataFrame(x,index=d.index).astype('float32')
