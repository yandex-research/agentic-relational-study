"""Study design, recruitment and registry features."""
import numpy as np
import pandas as pd
import re


def to_years(age):
    n = pd.to_numeric(age.str.split(' ').str[0], errors='coerce')
    mul = age.str.split(' ').str[1].str.lower().str.rstrip('s').map(dict(year=1,month=1/12,week=1/52,day=1/365,hour=1/8766,minute=1/525960))
    return n*mul


def static(db, d):
    # Design
    x = {}
    x['industry'] = ind = d.source_class.eq('INDUSTRY')
    x['federal'] = d.source_class.isin(['NIH','FED','NETWORK'])
    x['other'] = d.source_class.eq('OTHER')
    x['observational'] = d.study_type.ne('Interventional')
    x['nophase'] = d.phase.eq('Not Applicable')
    x['phase1'] = d.phase.isin(['Early Phase 1','Phase 1'])
    x['phase12'] = d.phase.eq('Phase 1/Phase 2')
    x['phase2'] = d.phase.eq('Phase 2')
    x['phase23'] = d.phase.eq('Phase 2/Phase 3')
    x['phase3'] = d.phase.eq('Phase 3')
    x['phase4'] = d.phase.eq('Phase 4')
    x['phase'] = d.phase.map({'Early Phase 1':0.5,'Phase 1':1,'Phase 1/Phase 2':1.5,'Phase 2':2,'Phase 2/Phase 3':2.5,'Phase 3':3,'Phase 4':4,'Not Applicable':0}).fillna(-1)
    x['age'] = age = d.age
    x['startyear'] = d.start_date.dt.year
    x['exact_date'] = (d.start_date.dt.day != 1)
    x['enrollment'] = n = d.enrollment.fillna(0)
    x['arms'] = arms = d.number_of_arms.fillna(0.)
    x['ngroups'] = d.number_of_groups.fillna(0.)
    x['arm2'] = arms.eq(2)
    x['arm1'] = arms.eq(1)
    x['arm3plus'] = arms.ge(3)
    x['parallel'] = d.intervention_model.eq('Parallel Assignment')
    x['single'] = d.intervention_model.eq('Single Group Assignment')
    x['cross'] = d.intervention_model.eq('Crossover Assignment')
    x['factorial'] = d.intervention_model.eq('Factorial Assignment')
    x['randomized'] = d.allocation.eq('Randomized')
    x['nonrandomized'] = d.allocation.eq('Non-Randomized')
    x['mask'] = d.masking.map({'None (Open Label)':0,'Single':1,'Double':2,'Triple':3,'Quadruple':4}).fillna(-1)
    for key in ['subject_masked','investigator_masked','caregiver_masked','outcomes_assessor_masked']:
        x[key] = d[key]=='t'
    for key in ['has_dmc','is_fda_regulated_drug','is_fda_regulated_device','is_us_export','is_unapproved_device']:
        x[key] = d[key].map({'t':1,'f':0}).fillna(-1)
    x['share'] = d.plan_to_share_ipd.map({'Yes':2,'No':0,'Undecided':1}).fillna(-1)
    for p in ['Treatment','Prevention','Supportive Care','Diagnostic','Basic Science','Health Services Research','Screening','Other']:
        x['pp_'+p[:6]] = d.primary_purpose.eq(p)
    x['male'] = d.gender.eq('Male')
    x['female'] = d.gender.eq('Female')
    x['child'] = d.child.eq('t')
    x['adult'] = d.adult.eq('t')
    x['older'] = d.older_adult.eq('t')
    x['minage'] = lo = to_years(d.minimum_age).fillna(0)
    x['maxage'] = hi = to_years(d.maximum_age).fillna(110)
    x['agerange'] = hi-lo
    x['healthy'] = d.healthy_volunteers.eq('Accepts Healthy Volunteers')
    # Funding and concepts
    sp = db.sponsor
    x['nsponsors'] = sp.groupby('nct_id').size().reindex(d.index, fill_value=0)
    for agency in ['INDUSTRY','NIH','OTHER','FED','NETWORK']:
        x['collab_'+agency] = d.index.isin(sp.loc[sp.lead_or_collaborator.eq('collaborator') & sp.agency_class.eq(agency),'nct_id'])
    x['anyNIH'] = d.index.isin(sp.loc[sp.agency_class.eq('NIH'),'nct_id'])
    x['anyInd'] = ind | x['collab_INDUSTRY']
    for key in ['condition','intervention']:
        x['n'+key] = getattr(db,key).groupby('nct_id').size().reindex(d.index, fill_value=0)
    # Sites and geography. Note that facility IDs in this DB can collapse
    # multiple sites of the same network together, so we use both counts.
    loc = db.facility[db.facility.nct_id.isin(d.index)].copy()
    regions = {
        'us':['United States'], 'can':['Canada'], 'jp':['Japan'],
        'eastasia':['China','Taiwan','Korea, Republic of','Hong Kong','Singapore'],
        'otherasia':['Turkey','India','Thailand','Malaysia','Pakistan','Indonesia','Viet Nam','Bangladesh','Philippines','Iran, Islamic Republic of','Egypt','Saudi Arabia'],
        'lat':['Argentina','Brazil','Mexico','Chile','Peru','Colombia','Ecuador','Venezuela','Costa Rica'],
        'ee':['Russia','Russian Federation','Poland','Ukraine','Czech Republic','Slovakia','Romania','Bulgaria','Hungary','Serbia','Croatia'],
        'we':['United Kingdom','Belgium','France','Germany','Netherlands','Austria','Switzerland','Denmark','Finland','Sweden','Norway','Ireland','Australia','New Zealand'],
        'se':['Italy','Spain','Portugal','Greece','Israel'],
    }
    for reg,countries in regions.items():
        loc[reg] = loc.country.isin(countries)
    loc['anon'] = loc.name.isna() | loc.name.str.contains(r'site|investigat|research|study|location|facility|contact|recruit|sponsor|clinical trial|^\d+$',case=False,na=False)
    loc['missing'] = loc.name.isna() | loc.country.isna()
    g = loc.groupby('nct_id')
    x['sites'] = sites = g.size().reindex(d.index,fill_value=0)
    for key in ['country','city','facility_id','state']:
        x['n_'+key] = g[key].nunique().reindex(d.index,fill_value=0)
    for reg in [*regions,'anon','missing']:
        x['pr_'+reg] = g[reg].mean().reindex(d.index,fill_value=-1)
    x['us'] = x['pr_us']>0
    x['nonus'] = x['pr_us']==0
    x['usonly'] = x['pr_us']==1
    x['site_ratio'] = x['n_facility_id']/sites.clip(lower=1)
    # Recruitment intensity. +0.5 year accounts for censored study age.
    x['en_site'] = n/sites.clip(lower=1)
    x['en_age'] = n/(age+0.5)
    x['en_site_age'] = x['en_site']/(age+0.5)
    x['en_arm'] = n/arms.clip(lower=1)
    x['en_arm_age'] = x['en_arm']/(age+0.5)
    x['en_arm_site'] = x['en_arm']/sites.clip(lower=1)
    x['en_arm_site_age'] = x['en_arm_site']/(age+0.5)
    x['en_tens'] = n.mod(10)==0
    x['en_even'] = n.mod(2)==0
    x['en_arm_bal'] = x['en_arm'].mod(1)==0
    x['en_arm_5'] = x['en_arm'].mod(5)==0
    x['en_round'] = np.minimum(n.mod(10),(-n).mod(10))
    # Amount and style of information in registry
    for col in ['acronym','source','baseline_population','brief_title','official_title','brief_summaries','detailed_descriptions','masking_description','intervention_model_description','criteria']:
        x['len_'+col] = d[col].str.len().fillna(0)
    x['baseline_units'] = d.baseline_type_units_analyzed.notna()
    x['title_dup'] = d.brief_title.str.lower()==d.official_title.str.lower()
    x['desc_count'] = d.detailed_descriptions.str.count('~').fillna(0)
    x['criteria_count'] = d.criteria.str.count('~').fillna(0)
    x['criteria_numbers'] = d.criteria.str.count(r'\d+').fillna(0)
    return pd.DataFrame(x,index=d.index).astype('float32')
