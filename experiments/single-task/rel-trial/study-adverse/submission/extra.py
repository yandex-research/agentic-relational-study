"""More detailed time, severity and historical follow-up features."""
import numpy as np
import pandas as pd
from features import flags, clean, get_times
from database import db


def extra_signals(x, f):
    title=clean(x.brief_title)+' | '+clean(x.official_title)
    core=title+' | '+clean(x.condition)
    inc=clean(x.criteria).str.split(r'exclusion|exclude[ds] |not eligible',n=1,regex=True).str[0].str[:1800]
    pop=inc+' | '+clean(x.population).str[:1000]+' | '+clean(x.baseline_population)
    summary=clean(x.brief_summaries)
    extra=pop+' | '+summary
    s=flags(extra,{
        'ae':r'serious adverse|\bsaes?\b|adverse events|adverse drug|adverse reactions?|treatment emergent',
        'onc_visit':r'until (?:disease )?progression|until (?:intolerable|unacceptable)|unacceptable toxicity|until (?:death|the disease)',
        'prior':r'previously treated|prior (?:systemic|chemotherapy|lines?)|failed|resistant|salvage|refractory|intoleran|failed to respond|progressed|no standard',
        'pp':r'histologic|cytologic|\brecist\b|measurable disease|progression free',
        'control':r'placebo controlled|placebo group|compared to placebo|standard (?:treatment|therapy)|vs\.? placebo|vs\.? standard',
        'aggressive':r'extensive|high risk|high grade|unresectable|metasta|advanced stage|stage iv|brain metasta|inoperable|progressive disease',
        'window':r'(?:(?:death|survival|mortality).{0,70}(?:endpoint|end point|outcome|evaluat|objective|primary)|(?:endpoint|end point|objective|primary).{0,125}(?:death|survival|mortality))',
        'sick':r'cardiac or|serious|mortality|life threatening|disabling|acute care|worsening|critically|admission|severe or|\bdied\b|\bdeaths?\b|organ failure',
        'broad':r'health ?care (?:provider|worker)|treatment patterns|medical records?|healthy|population based|data ?base|chart review|electronic|registers?|administrative|retrospective|survey|web based|digital',
        'cure':r'curative|adjuvant|(?:following|after) surgery|early stage|resected|localized|resectable|remission|disease free|non ?metasta|early breast|prevention|ductal carcinoma|carcinoma in situ|prostate specific|low risk|non muscle invasive|locally confined',
        'dmc':r'data (?:and )?safety monitoring|\bdsmb\b|stopping rules|safety monitoring|\bdmc\b|interim analys',
        'reported':r'we conducted|were (?:enrolled|assigned|randomi[sz]ed)|was terminated|terminated early|study was stopped|was conducted|was performed',
        'continuous':r'safety (?:extension|follow)|long term (?:use|effect|safety|follow)|extension (?:study|phase|period)|open label (?:period|phase|extension)|completed (?:a|the|study)|parent study|prior stud',
    },'x_')
    s.update(flags(core,{
        'allcause':r'all cause|mortality|morbidity|\bdeath|survival|overall survival|fatal',
        'clinic':r'clinic|hospita|health ?care|health system|pragmatic|utilization|clinical practice|drug use|nursing|management|routine care|real world|efficiency|decision support|general practice|implementation',
        'procedure':r'surgical|surgery|operative|operation|implant|fracture|arthroplas|replacement|prosthe|coronary intervention|stent|insert|biopsy|resection|procedure|excision|ablation',
        'single':r'single dose|single administration|local anesthe|pain relief|post operative|topical|bioequivalence|pharmacokinetics',
        'advanced':r'stage (?:iv|4)\b|high risk|relapsed|metasta|refractory|recurrent|advanced |resistant|unresectable|inoperable|\bmcrpc|\bmbc\b|castration|platinum resistant|small cell lung',
        'nonaggressive':r'non metastatic|early stage|adjuvant|curative|early breast|nonmetastatic|indolent|low grade|carcinoma in situ|localized|acromegal|survivors?|maintenance|resectable|\blow risk|prevention|remission',
        'highdeath':r'cancer of the pancreas|pancreatic|glioblast|mesothelioma|small cell lung|nsclc|hepatocellular|esophageal|gastric (?:cancer|carcinoma)|extensive stage|platinum resistant|acute myel|refractory|biliary tract|high grade glioma',
        'antibody':r'\w+mab\b|\w+nib\b|\w+zumab\b|monoclonal|\bcar t\b|chimeric antigen receptor|cell therapy|adc\b',
        'regional':r'locally|regional|in situ|intra|adjuvant|maintenance|operable|localized|low risk|\bm0\b|stage i\b|surgical',
        'cardiorenal':r'cardio|heart|atrial|cardiac|vascular|coronary|kidney|renal|\bcv\b|dialysis|congestive|ckd|nephro|artery|arterial|myocardial|ventricular',
        'inflame':r'crohn|rheumatoid|colitis|multiple sclerosis|spondy|psoriasi|atopic|lupus|asthma|inflammatory|autoimmune',
        'hospital':r'patient.{0,30}admit|critical illness|sepsis|acute respiratory|admitted|acute heart|intensive care|hospitali[sz]ed|critically ill|inpatients|in hospital|renal failure|hospital acquired|decompensat|exacerbation|dialysis|acute coronary|severe acute|infarct|acute stroke|hospital discharge',
        'social':r'counsel|social|behavior|behaviour|education|encourag|communication|students|community|mhealth|ehealth|\bapp\b|coaching|lifestyle|mental health|\bcaregivers?\b|self care|ambulatory|text messaging|psychological|cognitive training|wellness|online',
        'fup':r'longitudinal|long term|extended |extension|open label follow|follow ?up|surveillance|registry|post ?approval|roll ?over|continuation|continued access',
        'serious':r'serious adverse|complication|survival|fatal|death|mortality|morbidity|outcomes?|progression|prevent.{0,30}(?:events|failure)|compared (?:to|with)|event driven|all cause|exacerbation|worsening|end stage|reducing |major (?:adverse|cardio)',
    },'t_'))
    # Title/summary follow-up indicators. Time points written in e.g.
    # 'at week 24' format do not match regular '24 weeks' extraction.
    longtext=summary.str[:3500]+' | '+clean(x.detailed_descriptions).str[:4500]
    s.update(flags(longtext,{
        'mortality':r'\bdeath|mortality|\bdied\b|fatality|deceased|fatal |survival status|vital status',
        'meduse':r'drug safety|effectiveness|medical records?|real world|retrospective|claims|health data|drug utiliz|practice|observational',
        'protocol':r'adverse event|follow ?up|return visits?|study visit|continuation|followed for|long term follow',
        'sustained':r'maintenance|continuous|chronic treatment|regular treatment|long term|extended |extension|every (?:[0-9]|month|year)|per year',
        'short':r'short term|single dose|single administration|bioavailability|rescue|single visit|single center|day 1\b|within \d{1,2} hours|immediately after|\bminutes\b',
        'years':r'\b(years|year [1-9]|[1-9] year|one year|two year|[0-9]{2} months?|[5-9][0-9] weeks?)\b',
        'months':r'\b[1-9] months?\b|\b[1-4][0-9] weeks?\b|\bmonth [0-9]|week [1-4][0-9]',
        'days':r'\bhours?\b|\b[0-9]+ days?\b|\bday [0-9]|\bvisit [0-9]',
    },'time_'))
    s.update(flags(clean(x.baseline_population),{
        'eligible':r'subset|eligible|inclusion|exclu|consent|withdraw|included|participants with|at least|attended|completed|available|full analysis',
        'report':r'set|random|assessment|analysis|treated|dose|assigned|subject|patient|drug|safety',
        'cluster':r'clinical sites?|social|village|facilit|unit of|community|cluster|schools?|providers?|clinics?|population|nursing home|hospital',
        'hazard':r'adverse|care|treated|hospital|concomitant|diagnos|inpatient|cohort|mortality|\bdied|\bdeath|decedent|event',
    },'base2_'))
    s['t_dose']=core.str.count(r'mg\b|\bdose|treatment|drug|therapy|treating|patients')
    s['t_exposure']=get_times(longtext.str.replace(r'\b(day|week|month|year) (\d{1,3})\b',r'\2 \1',regex=True))
    b=f>0
    s['t_time']=(np.maximum(s['t_exposure'],f.follow_title)).clip(upper=f.study_age+.5)
    s['t_explained']=s['t_time']/(f.study_age+.5)
    s['time_mortality_any']=s['time_mortality']|s['t_allcause']|s['x_window']
    s['n_global']=(b.industry&b.drug&(f.num_facility>=50)).astype(float)
    s['n_unique']=(f.unique_facilities/(1+f.enroll))
    s['n_facyear']=f.num_facility/(f.study_age+.5)
    s['n_us']=f.us_sites/(f.enroll+1)
    s['pat_age']=.35*f.min_age+.65*f.max_age
    s['reg_drug']=(b.is_fda_regulated_drug|b.is_fda_regulated_device|b.drug|b.industry)
    s['t_severity']=(2*b.heme.astype(float)+b.solid+b.aml+b.lung+b.poor_onc+b.advanced_onc+b.int_chemo+b.inc_metastatic+b.inc_os+b.int_checkpoint+b.crit_ecog+b.crit_life+s['x_onc_visit']+s['x_aggressive']+s['x_prior']+s['t_highdeath']+s['t_advanced']-s['t_nonaggressive']-s['x_cure']-s['t_regional']-b.behavior-b.imaging)
    return pd.DataFrame(s,index=x.index,dtype='float32')


def auxiliary(g,x,cutoff):
    # Clinical results used strictly as training targets for outcome summaries.
    # These are never joined to the current (query) trial.
    ix=g.index
    r=db('drop_withdrawals');r=r[r.nct_id.isin(ix) & (r.date<=cutoff)]
    o=db('outcomes');o=o[o.nct_id.isin(ix) & (o.date<=cutoff)].set_index('nct_id')
    tmp=o.time_frame.fillna('').str.lower().str.replace(r'[-~_/–—]',' ',regex=True).str.replace(r'\b(day|week|month|year) (\d{1,3})\b',r'\2 \1',regex=True)
    tim=get_times(tmp);oc=o.outcome_type=='Primary'
    y=pd.DataFrame(index=ix)
    y['months']=np.log1p(12*tim.groupby(level=0).max())
    y['primary']=np.log1p(12*tim[oc].groupby(level=0).max())
    y['outcome_n']=np.log1p(o.groupby(level=0).size())
    y['duration']=np.log1p(((g.completion-x.start_date.loc[ix]).dt.days/30).clip(lower=0))
    y['exposure']=np.exp(y.months-y.duration).clip(upper=1)
    title=clean(o.title)
    y['death_endpoint']=title.str.contains('death|mortal|died|overall survival|survival rate|overall survival').groupby(level=0).max().astype(float)
    y['sae_endpoint']=title.str.contains('serious adverse|sae|adverse event|adverse reac|teaes').groupby(level=0).max().astype(float)
    y['med_endpoint']=title.str.contains('death|mortal|adverse|progression|survival|hospita|serious|fatal').groupby(level=0).max().astype(float)
    for key,pat in [('death',r'death|died|decease|mortality'),('ae',r'adverse|toxicity|side effect'),('progress',r'progress|efficacy'),('all',r'.')]:
        c=r[r.reason.str.lower().str.contains(pat)].groupby('nct_id')['count'].sum()
        y['wd_'+key]=np.sqrt((c.reindex(ix,fill_value=0)/x.enrollment.loc[ix]).clip(upper=1))
    return y.fillna(0.).astype('float32')


def history_features(x,g,z,parts,history,pre,seed):
    """Exposure and safety profiles of related studies.

    history contains auxiliary labels only for the len(g) completed studies.
    OOF fits and neighbors exclude the current training study, even when
    estimating auxiliary (non-task) responses.
    """
    from scipy import sparse as sp
    from sklearn.model_selection import KFold
    from text import targets,combine,ridge_oof
    n=len(g); e=z.enroll.iloc[:n]
    y=targets(g,e).astype('float32')
    folds=[k for _,k in KFold(5,shuffle=True,random_state=seed+123).split(y)]
    history=history.loc[g.index]
    yi=pd.concat([history,y],axis=1)
    age=(z.study_age.iloc[:n]+.55).clip(upper=10)
    # Learn from similar indications, adjusting for enrollment and exposure.
    yi['s_rate']=np.log1p(y.sae*80/age)
    yi['death_rate']=np.sqrt(y.d/age)
    yi['d_all']=np.maximum(y.sqd.fillna(0),history.wd_death)
    yi['d_resid']=y.sqd-np.sqrt(z.d_prior.iloc[:n].clip(lower=0))
    yi['s_resid']=y.sqs-np.sqrt(z.s_prior.iloc[:n].clip(lower=0))
    yi['log_s']=np.log((g.serious.fillna(0).clip(upper=e)+.5)/(e+1))
    yi['log_d']=np.log((g.deaths.clip(upper=e)+.5)/(e+1))
    yi['null_risk']=(g.risk.fillna(0)<e*.1)*1.
    yi['miss']=g.deaths.isna()*1.
    A=combine(parts,dict(title=1,med=.45,inc=.75,criteria=1,summary=1,baseline=.45,source=.4,sites=.15,
                         sponsors=.15,conditions=.28,interventions=.25,details=.4,mesh=.32))
    b=z[['drug','interventional','industry','any_nih','any_industry','healthy_vol','random','phase','year','mid_age','num_facility','enroll','study_age','mask','has_dmc','primary_purpose_Treatment','arms','is_fda_regulated_drug','is_fda_regulated_device','len_criteria','len_baseline_population','len_detailed_descriptions']].copy()
    b['year']=b.year-2012
    for k in ['num_facility','enroll','study_age','arms','len_criteria','len_baseline_population','len_detailed_descriptions']:
        b[k]=np.log1p(b[k].values)
    b=((b-b.iloc[:n].mean())/b.iloc[:n].std().clip(lower=.01)).clip(-3,3)
    a=sp.hstack([A,sp.csr_matrix(b.values.astype(np.float32)*.075)],format='csr')
    wt=(e.values.clip(20,2000)/200)**.32
    v=ridge_oof(a,yi,wt,folds,.65,iters=85)
    out={'rr_'+k:v[:,i] for i,k in enumerate(yi.columns)}
    # Compare a trial with its nearest textual neighbors and with neighbors
    # having a similar investigation type, stage and elapsed duration.
    sim,ids=pre
    ra=np.arange(len(x))[:,None]
    df=x.source.iloc[:n].drop_duplicates();code=x.source.map({s:i for i,s in enumerate(df)}).fillna(-1).values
    match_source=code[:,None]==code[ids]
    def gap(col):
        return np.abs(col[:,None]-col[ids])
    def ln(col):return np.log(col.values+.6)
    da=gap(ln(z.study_age)); de=gap(ln(z.enroll)); ds=gap(ln(z.num_facility))
    cost=.41*da+.16*de+.10*ds+.29*gap(z.industry.values)+.5*gap(z.interventional.values)+.45*gap(z.drug.values)
    fast=sim*np.exp(-.32*cost)*(1+.18*match_source)
    similar=(.20+sim)**2.4*np.exp(-2.*cost)*(1+.55*match_source)
    # Extra weight on modern controls and informative trial sizes.
    sel=similar * ((1+z.regime.values[ids])*.5) * (e.values[ids].clip(10,500)/100.)**.23
    weights=sel/(1e-8+sel.max(axis=1,keepdims=True))
    ii=(-weights).argsort(axis=1,kind='stable')[:,:48]
    wr=weights[ra,ii]
    ix=ids[ra,ii]
    out['local_score']=fast.max(axis=1);out['local_w']=wr.sum(axis=1)
    for key in ['outcome_n','months','primary','exposure','death_endpoint','med_endpoint','sae_endpoint','wd_death','s_rate','death_rate','sqs','sqd','sqa','new','s_resid','d_resid','other','risk','null_risk','p0','sae','d','log_s','log_d','d_all']:
        v=yi[key].values[ix];aval=np.isfinite(v)
        out['local_'+key]=(np.nan_to_num(v)*wr).sum(axis=1)/(aval*wr).sum(axis=1).clip(min=1e-7)
    for key in ['study_age','regime','industry','num_facility']:
        h=z[key].values[ix];out['local_'+key]=(h*wr).sum(axis=1)/wr.sum(axis=1).clip(min=1e-7)
    # Very close sister studies are most useful for rate transfer when
    # conducted at a similar stage and by a similar sponsor.
    js=(-fast).argsort(axis=1,kind='stable')[:,:4]
    nn=ids[ra,js]
    w=np.exp((fast[ra,js]-fast.max(axis=1)[:,None])*14)
    for key in ['sae','d','d_all','other','months','outcome_n','death_endpoint','wd_death','s_rate','risk','sqs','sqd','new']:
        v=yi[key].values[nn];aval=np.isfinite(v)
        out['pair_'+key]=(np.nan_to_num(v)*w).sum(axis=1)/(aval*w).sum(axis=1).clip(min=1e-7)
    for key in ['regime','study_age','industry','enroll','num_facility','onc_rx']:
        h=z[key].values[nn];out['pair_'+key]=(h*w).sum(axis=1)/w.sum(axis=1)
    out['pair_sim']=sim[ra[:,0],js[:,0]]
    out['pair_is_same']=match_source[ra[:,0],js[:,0]]
    out['pair_duration']=(z.study_age.values+.6)/(out['pair_study_age']+.6)
    out['pair_ratio']=(z.enroll.values+.6)/(out['pair_enroll']+.6)
    return pd.DataFrame(out,index=x.index,dtype='float32')
