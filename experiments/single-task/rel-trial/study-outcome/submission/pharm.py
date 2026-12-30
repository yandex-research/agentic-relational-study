"""Pharmacological prior. Match the *joint* intervention/indication and
plausibility of moving the endpoint. Includes codes, brands, INN stems,
and mechanisms of action, not study IDs. Rules are deliberately coarser
than drug-level predictions; experimental molecules in the same class get
the same prior. Text may mention a comparator rather than a test drug.
"""
import numpy as np
import pandas as pd
from clinical import clean

# Class, keywords, condition keywords. Separate indications within a disease
# area when a targeted mechanism requires a specific phenotype.
MATCH=[
 ('metabolic',r'glutide|zepatide|exenatide|lixisenatide|glp 1|incretin|dulaglutide|byetta|victoza|ly2189265|ly3298176|semaglutide',r'diabet|glucose|glyc[ea]|obes|overweight|weight loss|\bhba|t2d'),
 ('metabolic',r'gliflozin|sglt|gliptin|dpp 4|dpp4|glitazone|\binsulin|glargine|degludec|lispro|metformin|biguanide|glimepiride|sulfo[n]?ylurea|acarbose|\bmk ?0431|\bb[i]? 10773|\bids|insulin pump|closed loop',r'diabet|glucose|glyc[ea]|t[12]d|hba1c|insulin'),
 ('metabolic',r'statin|fibrate|evolocumab|alirocumab|inclisiran|pcsk ?9|bempedoic|ezetimibe|lomitapide|volanesorsen|\bldl|triglyceride|lipid lowering|\bomega 3|\bamg ?145|\bregn ?727',r'cholester|lipoprotein|\bldl|triglyc|dyslip|hyperlip|\blipids|\bhdl'),
 ('metabolic',r'sartan|pril\b|dipine|thiazide|olol|aliskiren|renin inhibitor|aldosteron|diuretic|spironolactone|angiotensin|neprilysin|antihypertensive|hydralazine|\bblood pressure lowering',r'blood pressure|essential hypertens|hypertensive subjects|uncontrolled hypertension'),
 ('metabolic',r'potassium|patiromer|zirconium|\bzs ?9',r'hyperkale|potassium'),
 ('metabolic',r'alendron|zoledron|denosumab|parathyroid|teriparatide|abaloparatide|romosozumab|raloxifene|calcitonin|bisphosphonate',r'bone (?:loss|mineral|density)|osteopor|osteopen'),
 ('metabolic',r'febuxostat|allopurinol|pegloticase|lesinurad|urate|uric acid',r'gout|hyperuric|urate lower'),
 ('metabolic',r'growth hormone|somatropin|somatrogon|somapacitan|lonapegsomatropin|vosoritide|testosterone|estrogen|estradiol|pegvisomant|somatostatin|reotide|parathyroid|elagolix|relugolix|gonadotropin|cortisol',r'growth hormone|deficien|short stature|acromegal|hypogonad|atrophy|hot fl[au]sh|menopaus|testosterone|acromegaly|cushing|parathyroid|uterine fibroid|endometriosis'),
 ('blood',r'erythropoi|poetin|daprodustat|roxadustat|vadadustat|molidustat|luspatercept|iron|ferrous|ferric|transfus|transferrin',r'ana?emia|iron deficien|anemia|hemoglobin|transfusion|thalassemia'),
 ('blood',r'romiplostim|eltrombopag|fostamatinib|thrombopoietin|trombopag|coagulat|factor (?:viii|ix|x|eight)|emicizumab|octocog|clotting|fibrinogen',r'thrombocytopen|platelet|bleeding disorder|h[ae]+mophilia|bleeding events|von willebrand'),
 ('blood',r'eculizumab|ravulizumab|complement (?:inhib|c5)|pegcetacoplan|anti c5|\bc5 inhibitor|c1 inhibitor|c1 inh|lanadelumab|berotralstat|kallikrein|icatibant',r'hemoglobinuria|haemoglobinuria|pnh\b|h[ae]+molyt|\bahus|angioedema|\bhae\b|myasthenia gravis|neuromyelitis'),
 ('inflammation',r'adalimumab|infliximab|etanercept|golimumab|certolizumab|\btnf\b|humira|remicade|\benbrel|abatacept|tocilizumab|sarilumab|rituximab|tofacitinib|filgotinib|upadacitinib|baricitinib|peficitinib|janus kinase|\bjak|\w+citinib|\bcp ?690',r'rheumatoid|arthritis|spondyli|spondylo|crohn|ulcerative colitis|psoria|uveitis|hidradenitis|atopic derm|alopecia'),
 ('inflammation',r'\bil ?(?:17|23|12|4|13|31)|interleukin (?:17|23|12|4|13|31)|tyk2|ustekinumab|guselkumab|risankizumab|tildrakizumab|brodalumab|bimekizumab|secukinumab|ixekizumab|\blyk|ly2439821|dupilumab|tralokinumab|lebrikizumab|nemolizumab|\bpde ?4|apremilast|crisaborole|tapinarof|deucravacitinib|roflumilast|ruxolitinib|calcipotriene|calcipotriol|betamethasone|clobetasol|corticosteroid',r'psoria|eczema|spondylo|spondyli|dermatitis|crohn|ulcerative colitis|prurigo|vitiligo|pruritus'),
 ('inflammation',r'vedolizumab|integrin|ustekinumab|ozanimod|\bs1p|infliximab|mesala|budesonide',r'ulcerative colitis|inflammatory bowel|crohn'),
 ('resp',r'\w+(?:terol|tropium|dinium|casone|sonide|clidinium)\b|bronchodilator|corticosteroid|\blaba\b|\blama\b|\bics\b|montelukast|fluticasone|\bspi[r]?iva|\bqva|\bnva|\bfev|\bgsk ?57',r'copd|asthma|chronic obstruct|obstructive (?:airway|pulmonary)|\bfev|airflow|bronchial'),
 ('resp',r'omalizumab|dupilumab|tezepelumab|mepolizumab|benralizumab|reslizumab|anti ige|anti il ?[45]|il ?5|tslp|\beosinophil',r'asthma|rhinosinusitis|nasal polyp|urticaria|eosinophilic|chronic spontaneous|nasal congestion'),
 ('resp',r'budesonide|fluticasone|desloratadine|loratadine|fexofenadine|cetirizine|allergen|sublingual|mometasone|azelastine|beclomet|montelukast|immunotherapy|grass pollen|peanut',r'rhinitis|rhinoconjunct|allerg|nasal congest'),
 ('eye',r'aflibercept|ranibizumab|bevacizumab|brolucizumab|faricimab|lucentis|eylea|vegf|dexamethasone|steroid',r'macular edema|macular degeneration|neovascular|macular oedema|diabetic retinopathy|wet amd|vein occlusion'),
 ('eye',r'pro[s]?t\b|timolol|brimonidine|brinzolamide|dorzolamide|netarsudil|intraocular|trabecular|glaucoma',r'ocular hypertension|glaucoma|intraocular pressure'),
 ('infection',r'buvir|asvir|previr|sofosbuvir|\bdaa\b|direct acting antiviral|harvoni|epclusa|\babt ?450|\bgs ?7977',r'hepatitis c|hcv\b'),
 ('infection',r'vaccine|immunization|booster',r'immunogen|antibody|seroconversion|neutraliz'),
 ('infection',r'vaccine|antibody|neutraliz|antiviral',r'sars cov|covid|coronavirus'),
 ('rare',r'caftor|cftr|\bvx ?(?:770|809|445|661)',r'cystic fibrosis|cftr|f508del'),
 ('rare',r'enzyme replacement|\w+ase alfa|recombinant human|gene replacement|gene therapy|nusinersen|risdiplam|antisense|transthyretin',r'\bdeficien|pompe|fabry|mucopolysaccharid|gaucher|atrophy|hereditary|amyloid polyneuropath|transthyretin'),
 ('rare',r'natalizumab|ocrelizumab|ofatumumab|rituximab|alemtuzumab|fingolimod|siponimod|ozanimod|dimethyl fumarate|cladribine|interferon|teriflunomide|\bs1p',r'multiple sclerosis|relapsing remitting'),
 ('cns',r'gepant|cgrp|triptan|galcanezumab|erenumab|eptinezumab|fremanezumab|botulinum|botox|\bditan|lasmiditan',r'migraine|cluster headache'),
 ('cns',r'methylphenidate|amphetamine|atomoxetine|guanfacine|clonidine|stimulant',r'attention deficit|adhd|hyperactivity disorder|binge eating'),
 ('cns',r'pregabalin|chronic migraine|lacosamide|perampanel|levetiracetam|brivaracetam|cannabidiol|eslicarbazepine|topiramate|oxcarbazepine|clobazam|valproat|fenfluramine|cenobamate|anti ?epileptic',r'epilep|seizure|convuls|drave|lennox'),
 ('cns',r'\w+rexant|orexin|\w+afinil|oxybate|pitolisant|solriamfetol|zolpidem|eszopiclone|zopiclone|ramelteon|melatonin',r'insomnia|sleep|narcolepsy|wakefulness|sleepiness'),
 ('cns',r'levodopa|carbidopa|pramipexole|ropinirole|safinamide|apomorphine|rotigotine|opicapone|dopamine agonist|deep brain stimulation|amantadine|\w+benazine',r'parkinson|motor fluctuation|\boff time|restless legs|dyskinesia|chorea|tremor'),
 ('cns',r'aripiprazole|brexpiprazole|cariprazine|risperidone|paliperidone|olanzapine|lurasidone|quetiapine|ziprasidone|asenapine|clozapine',r'schizophren|psychosis|bipolar|mania|schizoaffective'),
 ('action',r'botulin|botox|dysport|onabot|abobot|juv.derm|hyaluronic acid|\bfiller|\btoxin type|deoxycholic',r'wrinkle|glabellar|\bline|nasolabial|\bfold|\blip|facial|forehead|augmentation|spasticity|dystonia|hyperhidrosis|overactive bladder|incontinence|\bchin|submental|face|aesthetic'),
 ('action',r'tadalafil|sildenafil|vardenafil|\bpde ?5|solifenacin|fesoterodine|mirabegron|vibegron|tolterodine|oxybutynin|tamsulosin|\w+zosin|\bbeta 3|antimuscarinic|dutasteride|finasteride',r'erectile|ed\b dysfunction|\bbph|prostatic hyper|urinary|incontinence|overactive bladder|nocturia'),
 ('action',r'\w+prazole|potassium competitive|vonoprazan|proton pump|linaclotide|lubiprostone|prucalopride|naldemedine|naloxegol|methylnaltrexone|plecanatide|polyethylene glycol',r'esophagitis|heartburn|reflux|\bgerd|\bacid|constipat|bowel movement'),
 ('action',r'benzoyl|tretinoin|adapalene|isotretinoin|minocycline|tazarotene|azelaic|clindamycin|ivermectin|metronidazole|doxycycline|imiquimod|photodynamic|ingenol|fluorouracil|tavaborole|efinaconazole|antifungal|\w+azole|terbinafine',r'\bacne|rosacea|actinic keratos|tinea|onychomycosis|nail|dermatophyt|fungal infection'),
 # Cancer: targets matter, especially in biomarker-defined populations.
 ('precision',r'anti her ?2|trastuzumab|herceptin|pertuzumab|\bher ?2|tucatinib|t dm1|lapatinib|\btdm',r'her ?2 positive|her ?2 over|her ?2 amplif|her2|her 2 expressing'),
 ('precision',r'palbociclib|abemaciclib|ribociclib|cdk ?4|alpelisib',r'breast|hormone receptor'),
 ('precision',r'olaparib|rucaparib|niraparib|talazoparib|\bparp',r'brca|ovarian|platinum sensitive|homologous recombin'),
 ('precision',r'\w+lutamide|abiraterone|caba[z]?itaxel|androgen receptor|\bmdv ?3100|\barn ?509|castration|\bpsma',r'prostate|crpc|\bpc\b'),
 ('precision',r'osimertinib|gefitinib|erlotinib|afatinib|dacomitinib|egfr inhibitor|\begfr|\balk|crizotinib|alectinib|lorlatinib|brigatinib|ceritinib|\bros1',r'\begfr (?:gene |activation |activating |sensitizing )?mut|mutated|mutation positive|\balk|\bros1|\bt790m|egfr positive|egfr activating|egfrm'),
 ('precision',r'\bbraf|\w+rafenib|\w+metinib|\bmek',r'\bbraf|v600|melanoma'),
 ('precision',r'\btkis?|\w+tinib|\w+limus|anti vegf|\bvegf|\bpazopanib|axitinib|\bsunitinib|\bcabozantinib|lenvatinib',r'renal cell|\brcc\b|\bgist|stromal tumou?r|\bvegfr|refractory thyroid|differentiated thyroid|\bflt3|\bflt 3|chronic myeloid|\bcml\b|philadelphia'),
 ('precision',r'rituximab|obinutuzumab|brentuximab|\bcd20|\bcd30|\bbtk|ibrutinib|acalabrutinib|zanubrutinib|venetoclax|\bbcl|\bcd19|car t|\bcd22|\bpi3k|idelalisib|polatuzumab|\bmannose|\bbendamustine',r'lymphom|lymphocytic|lymphoblastic|\bcll|\ball\b|\baml\b|\bnhl|\br r|chronic lymphoid'),
 ('precision',r'proteasome inhibitor|\w+zomib|lenalidomide|pomalidomide|daratumumab|elotuzumab|isatuximab|\bcd38|\bbcma|\bcar t',r'myeloma|plasma cell'),
 ('checkpoint',r'\bpd 1|\bpd l1|\bpdl1|\banti pd|checkpoint inhibitor|nivolumab|opdivo|pembrolizumab|keytruda|atezolizumab|ipilimumab|durvalumab|cemiplimab|avelumab|\bctla 4',r'melanoma|non small cell lung|\bnsclc|\bmsi h|high microsatellite|mismatch repair|renal cell|\brcc|urothelial|bladder|cutaneous squamous|head and neck|\bpd l1 positive|\bcps|\begfr wild|triple negative'),
]


def make(db,d,st,c,e):
    tx=clean(d.brief_title)+' '+clean(d.official_title)
    mesh=clean(db.condition.groupby('nct_id').mesh_term.agg(' '.join).reindex(d.index))
    rx=clean(db.intervention.groupby('nct_id').mesh_term.agg(' '.join).reindex(d.index))
    short=clean(d.brief_summaries)
    disease=tx+' '+mesh
    topic=tx+' '+rx+' '+short
    ind=st.industry.to_numpy()>0
    x={}
    match=np.zeros(len(d)); txmatch=np.zeros(len(d)); use=np.zeros(len(d)); off=np.zeros(len(d))
    for key,drug,cond in MATCH:
        med=topic.str.contains(drug).values
        respond=disease.str.contains(cond).values
        both=med&respond
        k='mi_'+key
        x[k]=x.get(k,False)|both
        match+=both;use+=med;off+=med&~respond
        txmatch+=both&tx.str.contains(drug).values
    # Several distinct mechanisms, exposure to comparators etc.
    x['mechanisms']=use;x['off_label']=off;x['num_match']=match;x['title_match']=txmatch
    x['matched_fraction']=match/np.maximum(use,1)
    x['recognized']=use>0;x['repositioned']=(use>0)&(match==0)
    ismatch=match>0
    x['matched']=ismatch
    x['validated_target']=anticancer=x['mi_precision']|x['mi_checkpoint']
    placebo=c.t_placebo.values>0
    x['placebo_valid']=ismatch&placebo
    x['trial_valid']=ismatch&(st.phase3.values==1)&ind
    x['pharma_valid']=ismatch&ind
    x['onlabel_rct']=ismatch&ind&(st.randomized.values>0)
    x['potent']=potent=x['mi_blood']|x['mi_metabolic']|x['mi_inflammation']|x['mi_resp']|x['mi_eye']|x['mi_action']|x['mi_rare']
    x['new_match']=ismatch&(c.efficacious.values==0)
    # Active comparison and off-mechanism outcomes moderate the prior.
    x['refractory']=disease.str.contains(r'\bmild|inadequate|uncontrolled|refractory|treatment resistant|resistant to|failed|not respond|unresponsive|despite').values
    x['hard_tumor']=disease.str.contains(r'gastric|gastroesophageal|\bcrc\b|colorectal|glioblas|pancreatic|ovarian|\bgbm\b|glioma|brain cancer|small cell lung|\bsclc\b|head and neck').values & ~anticancer
    x['onc_unselected']=(c.i_ca.values>0)&~anticancer&~(c.i_bloodca.values>0)
    x['onc_target']=anticancer|(c.i_bloodca.values>0)
    x['specific_ca']=disease.str.contains(r'positive|\bmutation|mutated|mutant|wild type|braf|her ?2|hormone sensitive|triple negative|triple neg|hormone receptor|\bbrca|\bpd l1|\begfr|alk|\bcd\d|castration resistant|biomarker').values&(c.i_ca.values>0)
    x['add_on_active']=(c.t_addin.eq(1)|((c.t_combo.eq(1))&c.t_mono.eq(0))).values
    x['poor_fit']=(x['repositioned'] | (e.clinical_risk.values>0)) & ~anticancer & ~(e.on_target.values>0)
    x['clinical_event']=event=tx.str.contains(r'mortality|survival|morbidity|cardiovascular (?:outcome|event)|cv events|hospitaliz|recurrence|renal outcomes|\brisk of|\brate of|disease progression|prevention of|\bstroke|\bheart failure|mild cognitive|acute myocardial|\bcomplications|transplant|treatment resistant|alzheimer').values
    x['inference_ready']=trt=ismatch & (~event | anticancer)
    x['pharm_specificity']=matched_prior=(.53*trt+.21*potent+.20*(trt&placebo)+.23*(trt&ind)+.32*anticancer-.21*x['repositioned']-.21*x['hard_tumor']-.18*x['poor_fit'])
    x['hard_treat']=np.maximum.reduce([.65*event,.49*x['onc_unselected'],.53*x['hard_tumor'],.36*x['repositioned'],.34*x['refractory']])
    x['ph_prior']=matched_prior-.5*x['hard_treat']
    return pd.DataFrame(x,index=d.index).astype('float32')
