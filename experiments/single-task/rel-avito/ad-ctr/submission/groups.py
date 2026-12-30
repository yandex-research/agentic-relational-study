"""Feature subsets for the neural and few-shot regressors."""

adset = """
cat price pr_rank n_cat n_price n_first n_first2 n_title l_title latin digits special upper
nw_title cyr sim1 sim5 sim50 kn_aprice kn_dprice kn_eff kn_same_price n_close cat_seen cat_hot
cat_logy cat_logr cat_lognew cat_rare cat_kw cat_top cat_multi cat_cr kn_seen kn_hot kn_logy
kn_logr kn_lognew kn_rare kn_kw kn_top kn_multi kn_disp kn_hz kn_small kn_cr kn_weight kn_geo
kn_uq org_1 org_max org_sum ctx_sum ctx_max query_1 query_max demand_sum
""".split()

actset = """
n u rate pre pc ph ctr0 c_smooth click multi floc h hlog hhi zero top kw htrim htop hnq qtop
hlow fh ac same n_q n_ac n_top n_nonq w4_u w4_click w4_multi w4_h w4_kw w4_top w4_zero w4_ac rec
age trend ratioactive lateness varratio neff umax maxfrac userdays dup_ud nperday n1 n2 u1 u2
tn1 etu1 etu3 tn4 n8rate eadu3 mixctr w1_top w1_kw
""".split()

opset = """
op_cap1 op_cap2 op_cap3 op_repeats op_user_busy op_user_few op_hpop op_hdom op_hreal op_keyrate
op_sharekey op_locpop op_locshare op_local op_peerpos op_peerh op_peerlog op_peer_count
op_frac_sin op_frac_cos op_weekend op_evening op_t_min op_t_max op_last_4h op_useract op_last_kw
op_last_zero op_gaplast op_gap20
""".split()

sel_ad = """
cat price pr_rank n_first n_title l_title n_cat digits latin sim1 sim5 cat_logy cat_kw cat_hot
kn_logy kn_logr kn_rare kn_disp kn_seen kn_kw org_max ctx_sum query_max
""".split()

sel_act = """
rate pre pc ph click kw top htrim hhi zero multi ac fh floc age rec trend etu1 etu3 tn4 n1 u
c_smooth varratio nperday w4_kw w4_h w4_top
""".split()

broad = """
cat price pr_rank n_cat n_first n_first2 n_title l_title latin digits special sim1 sim5 cat_logy
cat_logr cat_rare cat_kw cat_top cat_multi cat_cr kn_seen kn_hot kn_logy kn_logr kn_rare kn_kw
kn_top kn_multi kn_disp kn_hz kn_small kn_cr org_max ctx_sum query_max
""".split()

intensity = """
pre rate pc ph ctr0 c_smooth click multi floc h hlog hhi zero top kw htrim htop hnq qtop hlow fh
ac same w4_multi w4_h w4_kw w4_top w4_zero w4_ac rec age trend ratioactive lateness varratio
maxfrac dup_ud nperday tn1 etu1 etu3 tn4 mixctr w1_top w1_kw
""".split()

small_int = """
rate pre pc multi kw top htrim hhi zero ac rec age trend lateness etu1 etu3 tn4 floc varratio
nperday w4_kw w4_h w4_top
""".split()

camp = """
s_price s_prtag s_form s_last s_punc s_numend s_ndig s_nalpha s_sim s_sim5 s_tag s_eff
launch_seen launch_low launch_win launch_new launch_ini launch_now launch_peak launch_kw
launch_ac launch_hz launch_loc launch_repeat launch_geo launch_rl launch_burst
""".split()

simple = """
rate ph pc pre kw top zero h htrim hhi multi fh floc age rec trend click u days n1 n4 rn4 etu1
w4_h w4_kw w4_top pr_rank price cat n_first n_title latin cat_logy kn_logr kn_logy kn_disp
kn_seen kn_rare org_max ctx_sum sim5
""".split()

sm2 = """
rate ph pc pre top htrim multi fh age rec trend n1 etu1 w4_kw price cat cat_logy kn_logr kn_logy
kn_seen
""".split()

full = adset + actset + opset + camp
