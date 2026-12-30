"""Three views of the labeled clinical trial context for TabPFN."""
import gc
import numpy as np
import pandas as pd
from scipy.special import logit

CHECKPOINT = '/input/models/tabpfn/tabpfn-v3.5-20260909.safetensors'

CLINICAL = """
enrollment number_of_arms per_arm per_site nfac nu nstates ncountries pctUS pctJapan pctAsia pctEur
genericfac nsponsor nindustry nnih repeat start_year phase ind p3ind p2 mask gender has_dmc ipd
is_fda_regulated_drug is_fda_regulated_device minimum_age maximum_age age age_per_patient base
title_days abstract_days len_official_title len_criteria len_detailed_descriptions
len_baseline_population len_brief_summaries len_acronym len_intervention num_intervention
num_condition primary randomized parallel crossover subject_masked cancer solid blood marker line
oncfirst chemo immune skin arthritis gi lung pulm cardio diabetes metabolic psych neuro ms pain
viral vacc eye children cvd hard surrogate efficacy safety safetyeff tolerability pk dose placebo
blind active noninf combo add maint extension poc severe name code mab nib brand early pbo_only head
abs_hard abs_noninf abs_placebo base_eligible base_full base_treated spon_total spon_rate spon_mult
spon_count spon_p_rate spon_p_count spon_p_mult spon_mn_size spon_relative_dur spon_relative_enr
spon_primary spon_p_base_rate cond_total cond_count cond_rate cond_mult cond_mn_size cond_mn_enr
cond_p3 cond_relative_dur interv_total interv_rate interv_mult interv_count sc_rate sc_total si_rate
si_count ic_rate ic_count rx_total rx_familiar rx_codes rx_newinn rx_age_min rx_onlyunknown rx_age1
rx_recentall e_risk e_mech e_use e_off e_approved e_selected e_specific e_heme e_low_onc e_high_onc
e_onc e_strong e_established e_cv e_sur e_difficult e_dementia e_cancer e_pbo e_twoactive e_jack
e_sglt_t tr_first_n tr_first_rate tr_first_p3 tr_first_last tr_first_pre tr_first_post
tr_first_post3 tr_first_last_rel tr_first_recent tr_co_rate tr_co_count tr_dis_rate tr_npost tr_npre
tr_nparallel tr_npost_other tr_parallel_fail tr_parallel_success
""".split()

SIMILARITY = """
txt_lr2 txt_lr16 txt_summary_lr txt_title_lr txt_mesh_lr txt_lr_multi txt_lr_primarypos txt_knn_y
txt_adv txt_smooth txt_same_rate txt_strength txt_similarity txt_similarity3 txt_knn_multi
txt_knn_age txt_gap txt_base_smooth txt_title_smooth txt_mesh_smooth
""".split()

COMPACT = """
enrollment nfac per_site nu number_of_arms per_arm phase p3ind p2 ind nindustry primary mask
randomized parallel has_dmc ipd is_fda_regulated_drug is_fda_regulated_device age start_year base
pctUS pctJapan ncountries nstates len_official_title len_criteria len_detailed_descriptions
len_baseline_population len_brief_summaries len_intervention name early placebo head active noninf
efficacy pk extension dose combo title_days abstract_days cancer immune diabetes surrogate hard
spon_rate spon_count spon_p_rate spon_p_count spon_p_mult spon_mn_size spon_relative_enr
spon_relative_dur cond_count cond_rate cond_mult cond_mn_size cond_mn_enr cond_p3 cond_relative_dur
interv_total interv_rate sc_rate sc_total si_rate ic_rate e_risk e_mech e_use e_approved e_onc
e_cancer e_cv e_sur e_strong e_difficult e_vaccine e_mental e_inflammatory e_pbo e_twoactive
rx_recentall rx_age_min rx_onlyunknown rx_total rx_newinn txt_lr2 txt_adv txt_lr_multi
txt_knn_pvalue txt_title_adv txt_title_smooth txt_knn_age txt_similarity txt_strength txt_smooth
txt_same_rate txt_knn_multi txt_title_lr txt_lr_primarypos tr_first_n tr_first_rate tr_new_rate
tr_new_pre tr_npost_ratio tr_first_recent_main tr_first_p3 tr_first_post3 tr_nparallel tr_co_rate
tr_dis_rate tr_npost tr_npre tr_npost_other tr_parallel_fail tr_parallel_success
""".split()


def predict(train,y,test,seed=0):
    import torch
    from tabpfn import TabPFNClassifier
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    # The larger studies have a different mix of therapeutic areas,
    # reporting practices, arms, and effect sizes than most small studies.
    use=(train.nfac>=3) | ((train.ind==1)&(train.nfac>0))
    target=y.loc[use].to_numpy().astype(int)
    members = []
    for names in [CLINICAL,CLINICAL+SIMILARITY,COMPACT]:
        x=train.loc[use,names]
        xt=test[names]
        print('TabPFN: context',x.shape,'forecast',xt.shape,flush=True)
        clf=TabPFNClassifier(n_estimators=8, device='cuda',model_path=CHECKPOINT,random_state=seed,
                fit_mode='fit_with_cache',ignore_pretraining_limits=True,
                inference_config={'FINGERPRINT_FEATURE':False})
        clf.fit(x,target)
        pred=[]
        for chunk in np.array_split(np.arange(len(xt)),1+len(xt)//5000):
            pred.append(clf.predict_proba(xt.iloc[chunk])[:,1])
        members.append(logit(np.clip(np.concatenate(pred),.001,.999)))
        del clf
        gc.collect()
        torch.cuda.empty_cache()
    return pd.Series(np.mean(members,axis=0),index=test.index)
