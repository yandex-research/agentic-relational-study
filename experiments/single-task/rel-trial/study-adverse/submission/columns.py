"""Ordered feature subsets used by the different in-context models."""

CORE = """
enroll study_age year phase industry any_industry any_nih num_facility countries frac_us
per_arm per_site_per_year num_intervention num_condition arms min_age max_age healthy_vol
has_dmc is_fda_regulated_drug is_fda_regulated_device mask random primary_purpose_Treatment
primary_purpose_Prevention len_criteria len_detailed_descriptions len_baseline_population
len_brief_summaries base_safety crit_ecog crit_life inc_mortality death advanced_onc poor_onc
onc_rx heme breast lung int_chemo int_checkpoint kidney_fail sick_cv cvd_score cv_outcomes
arrest_pop vaccine_pop frail_pop icu acute diabetes copd active_safety follow extension
subject_time follow_text s_hazard d_hazard s_prior d_prior expected_rate registry technology
behavior suppress ridge_text_sqs ridge_text_logs ridge_text_sae ridge_text_d ridge_text_p0
ridge_text_new ridge_text_other ridge_text_risk ridge_med_sae ridge_med_sqd ridge_med_sqs
ridge_med_p0 ridge_spon_sqa ridge_spon_other ridge_crit_logs ridge_crit_d ridge_mesh_sae
ridge_mesh_d ridge_mesh_logs ridge_desc_sqa ridge_base_other
""".split()

RICH = """
start interventional drug source_class_OTHER primary_purpose_Diagnostic
primary_purpose_Supportive sites_per_country per_site is_us_export in_Japan in_China has_us
plan_to_share_ipd_Yes gender_Female len_acronym len_official_title len_condition
len_intervention len_brief_title numlines_criteria has_baseline_type_units_analyzed per_year
inc_os inc_hosp inc_life inc_advanced inc_chemo inc_drug base_random base_excluded
base_several safety treatment diagnostic nci cancer onc advanced metastatic transplant early
lower_onc firstline combo aml lymphoma myeloma chronic_leuk checkpoint kidney hosp_pop
dialysis mi arrhythmia device severe_cv cv hf frail anemia infection neuro pain surgery
pregnancy peds healthy vaccine hosp prevention severe pk bowel mild maternal mort_title
mort_ep service sepsis covid follow_title follow_summ age_range smon dmon initial inc_cv
cvhigh composite imaging followup total_prior reg_prior ridge_spon_p0 ridge_spon_d
ridge_spon_risk ridge_text_p30 ridge_text_sqa ridge_text_sqd ridge_text_no_other ridge_text_dt
ridge_text_highrisk ridge_med_logs ridge_med_d ridge_desc_sae ridge_crit_p0 ridge_crit_other
ridge_mesh_sqs ridge_mesh_other ridge_base_logs
""".split()

KNN = """
knn_raw_sim knn_raw_sim5 knn_raw_sqs knn_raw_other knn_raw_p0 knn_raw_d knn_meta_sim
knn_meta_wsum knn_meta_sim5 knn_meta_sae knn_meta_sqs knn_meta_sqd knn_meta_sqa knn_meta_d
knn_meta_p0 knn_meta_other knn_meta_risk knn_meta_e knn_meta_era knn_meta_years knn_1_sqs
knn_1_d knn_1_diff_duration
""".split()

EXTRA = """
t_advanced t_nonaggressive t_highdeath t_severity t_fup t_hospital t_serious t_clinic
t_cardiorenal t_social x_pp x_aggressive x_cure x_onc_visit x_prior x_sick x_continuous x_ae
x_window x_broad time_mortality_any time_days time_years t_time t_explained base2_eligible
base2_report n_facyear time_protocol
""".split()

HISTORY = """
rr_months rr_exposure rr_death_endpoint rr_sae_endpoint rr_wd_death rr_wd_ae rr_wd_all
rr_d_all rr_s_rate rr_s_resid rr_d_resid rr_null_risk local_score local_w local_sae local_d
local_sqs local_sqd local_risk local_other local_p0 local_s_resid local_d_resid local_s_rate
local_d_all local_exposure local_med_endpoint pair_sim pair_sqs pair_sqd pair_sae pair_other
pair_risk pair_study_age pair_regime pair_duration pair_ratio pair_d_all
""".split()

FOCUS = """
enroll study_age year phase industry any_industry any_nih interventional drug num_facility
countries frac_us per_site_per_year num_intervention num_condition arms min_age max_age
healthy_vol has_dmc is_fda_regulated_drug is_fda_regulated_device mask random
primary_purpose_Treatment primary_purpose_Prevention len_criteria len_detailed_descriptions
len_baseline_population len_brief_summaries base_safety crit_ecog inc_mortality crit_life
onc_rx heme breast lung int_chemo int_checkpoint kidney_fail sick_cv cvd_score cv_outcomes
arrest_pop vaccine_pop frail_pop icu diabetes follow extension subject_time follow_text
s_hazard d_hazard expected_rate registry technology behavior suppress ridge_text_sqs
ridge_text_logs ridge_text_sae ridge_text_d ridge_text_p0 ridge_text_new ridge_text_other
ridge_med_sae ridge_med_sqd ridge_med_p0 ridge_spon_sqa ridge_crit_logs ridge_crit_d
ridge_mesh_sae ridge_mesh_d ridge_mesh_logs ridge_desc_sqa knn_meta_sim knn_meta_sqs
knn_meta_sqd knn_raw_sqs knn_raw_d
""".split()

META = """
nn_y_q50 nn_y_q25 nn_y_q75 nn_y_avg nn_y_any nn_y_10 nn_y_high nn_s_q50 nn_s_avg nn_s_any
nn_s_10 nn_d_q50 nn_d_avg nn_d_any nn_d_high nn_o_avg nn_months nn_exposure nn_death_endpoint
nn_sae_endpoint nn_wd_death nn_outcome_n nn_no_monitor nn_extra_period
""".split()
