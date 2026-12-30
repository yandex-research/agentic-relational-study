"""Feature views for models of varying capacity."""

CORE = set('''
evt_n evt_ago evt_in7 evt_in30 evt_in91 evt_in365 evt_span evt_first evt_days evt_weeks evt_months
evt_day2 evt_day5 evt_days_rate evt_evt_per_day evt_days30 evt_days91 evt_days365 evt_gap_last
evt_gap_max evt_overdue evt_overdue_day evt_frac_age evt_mean_age evt_ret1 evt_ret7 evt_ret30
evt_ret365 evt_mean_loggap evt_end1 evt_end7 evt_days730 evt_last_run30 evt_gap_initial
evt_loggap_std evt_max_pause evt_pace evt_weekend evt_yearly91 evt_memory10 evt_memory90
evt_memory365 thread_n thread_ago thread_span thread_lag1 thread_in30 thread_in91 thread_in365
thread_ret thread_ret30 thread_days thread_variety thread_idle thread_rate thread_gap_max
thread_switch ev_q_n ev_q_ago ev_q_span ev_q_in91 ev_q_in365 ev_q_frac ev_q_init ev_a_n ev_a_ago
ev_a_span ev_a_in91 ev_a_in365 ev_com_n ev_com_ago ev_com_days ev_post_ago ev_away_n ev_away_ago
ev_away_days ev_away_init ev_bounty_n ev_tomyq_n ev_comment_rate ev_answer_frac ev_replies_per_q
ev_thread_age ev_thread_old ev_first_others reg_age reg_gap reg_zero reg_start reg_net_gap
reg_net_diff reg_net_frac reg_net_age reg_net_first reg_account pr_name_len pr_default pr_name_space
pr_name_stat pr_website pr_https pr_location pr_about pr_about_stat pr_about_study pr_about_coder
pr_complete act_n act_ago act_span act_first act_in1 act_in30 act_in365 act_days act_months act_day2
act_day3 act_days_rate act_gap_last act_gap_max act_overdue act_overdue_day act_frac_age act_mean_age
act_ret1 act_ret7 act_ret30 act_ret90 act_after1 act_diff act_prior act_delay_ratio ac_accept_n
ac_accept_frac ac_selfedit_n ac_extedit_n ac_extra_ago ac_extra_days ac_extra_span bdg_n bdg_ago
bdg_span bdg_in91 bdg_days bdg_uniq bdg_after b_Autobiographer b_Autobiographer_delay b_Student
b_Scholar b_Informed b_Editor b_Supporter b_Supporter_delay b_Supporter_has b_Critic b_Yearling_n
b_Popular_Question b_Tumbleweed_n b_Custodian_n pr_bio_status in_all_ago in_all_in91 in_all_in365
in_rate in_rep in_rep_per_day in_ans_n in_ans_after in_ans_frac in_com_n in_down_n in_accepted_n
in_closed_n in_react_ago in_react_recent in_up_n in_up_after in_up_frac in_accept_rate sty_length
sty_length_last sty_title sty_tags sty_novice sty_study sty_code sty_r sty_ml sty_math sty_stat
sty_link sty_stack sty_dollar sty_question sty_number sty_backticks sty_tag_self sty_com_length
sty_total_chars sty_total_per_thread txt_tag_mean txt_text_mean txt_body_mean txt_durable_mean
txt_durable_last int_habit_mean int_late_mean int_dialog_mean int_profile_durable
int_profile_interest ex_direct_signup ex_guest_net ex_exact ex_established ex_initbio ex_prevbio
ex_bio_change ex_bio_after ex_secure ex_clicks ex_thread_once ex_event_sessions ex_act_wait_rate
ex_elsewhere_n ex_mixed ex_onlycomments bg_record bg_location1 bg_location2 bg_location3 bg_academic
bg_datascientist bg_expert rp_later rp_supp_net rp_bonus rp_badge_ago rp_nonpost_days tm_day_decay0
tm_day_decay1 tm_th_decay1 tm_season91 rsp_a_times rsp_a_revisit rsp_a_speed rsp_senders
rsp_react_net_avg rsp_q_ans
'''.split())


def select(names, group):
    if group == 'full':
        return names
    if group == 'core':
        return [s for s in names if s in CORE]
    if group == 'base':
        return [s for s in names if not s.startswith(('ex_', 'bg_', 'rp_', 'rsp_', 'tm_', 'calendar_', 'int_'))]
    if group == 'focus':
        exclude = ('calendar_', 'ex_event', 'ex_act', 'ex_thread', 'ex_responder', 'tm_',
                 'evt_hour', 'evt_season', 'ac_', 'in_', 'b_', 'ev_post', 'ev_ownq', 'rsp_', 'sty_')
        more = '''
in_rep in_rep_per_day in_uniq in_rate in_accepted_n in_ans_n in_ans_frac in_com_n in_up_n in_down_n
in_closed_n in_accept_rate in_all_ago in_all_n b_Informed b_Supporter b_Supporter_delay
b_Supporter_has b_Scholar b_Autobiographer b_Autobiographer_delay b_Editor b_Critic b_Tumbleweed
b_Custodian b_Yearling b_Enthusiast ac_extra_n ac_accept_n ac_extedit_n ac_selfedit_n ac_extra_days
ac_extra_span ac_extra_ago rsp_a_revisit rsp_a_times rsp_a_rate rsp_q_ans rsp_senders
rsp_react_net_any rsp_react_net_avg sty_length sty_stack sty_tags sty_total_chars
sty_total_per_thread sty_link sty_dollar sty_backticks sty_question sty_thanks sty_wordsize sty_title
sty_first sty_number sty_com_length sty_paper sty_ml sty_novice sty_tag_self sty_prob sty_math
sty_tag_ml sty_code sty_number_density sty_stat sty_total_per_day sty_com_math sty_r sty_words
sty_upper sty_punct tm_season91
'''.split()
        return [s for s in names if not s.startswith(exclude) or s in more]
    raise ValueError(group)
