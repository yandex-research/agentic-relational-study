"""Additional return/eligibility and user profile features."""
import numpy as np
import pandas as pd
from data import day, sub, HORIZON
from features import bc,hi,lo,at,valid,NEVER,B_ACTIVE
from language import extract


def profiles(date):
    z = extract(date,'users',r"""
        regexp_matches(DisplayName, '^[a-z]+$') lower_nm,
        regexp_matches(DisplayName, '^[A-Z][a-z]+$') first_nm,
        regexp_matches(DisplayName, '^[A-Z]+$') upper_nm,
        regexp_matches(DisplayName, '^[A-Z][a-z]+[A-Z]$') short_nm,
        regexp_matches(DisplayName, '^[a-zA-Z]([. ]?[a-zA-Z][.]?)+$') ascii_nm,
        regexp_matches(DisplayName, '^[a-zA-Z][a-zA-Z]+[0-9]+$') digits_nm,
        regexp_matches(DisplayName, '[^ -~]') nonlatin,
        regexp_matches(DisplayName, '^(user|guest|anonymous|nobody|test|learner|student|unknown|none|anon|newbie|hello)', 'i') generic,
        regexp_matches(DisplayName, '([19]9[0-9]|8[0-9]|200[0-5])$') birth,
        length(regexp_replace(DisplayName,'[^a-zA-Z]','','g')) nm_letters,
        length(regexp_replace(DisplayName,'[^a-z]','','g')) nm_lower,
        length(regexp_replace(DisplayName,'[^0-9]','','g')) nm_digs,
        length(regexp_replace(DisplayName,'[^aeiouyAEIOUY]','','g')) nm_vowels,
        length(regexp_replace(DisplayName,'[^ ]','','g')) nm_spaces,
        try_cast(regexp_extract(DisplayName,'^user([0-9]+)$',1) as bigint) nr,
        regexp_matches(WebsiteUrl,'^https://') secure,
        regexp_matches(WebsiteUrl,'(github|bitbucket|gitlab|stackexchange|stackoverflow|codepen|dev.to|blogspot)','i') git,
        regexp_matches(WebsiteUrl,'(linkedin|about.me|twitter|facebook|medium|wixsite|wordpress)','i') media,
        regexp_matches(WebsiteUrl,'(research|scholar|university|\.edu|publi|academ|google|arxiv)','i') edu,
        regexp_matches(Location, '[^ -~]') loc_foreign,
        regexp_matches(Location, '(usa|u\.s|united states|, [A-Z][A-Z]$|california|new york|toronto|canada|london|united kingdom|australia|british|seattle|boston|new zealand|, UK)','i') anglo,
        regexp_matches(Location, '(germany|france|italy|europe|swiss|switzerland|norway|netherlands|spain|portugal|berlin|sweden|finland|denmark|belgium|austria|london|paris|poland|ireland)','i') europe,
        regexp_matches(Location, '(china|india|pakistan|sri lanka|bangladesh|taiwan|korea|hong kong|japan|brazil|brasil|indonesia|egypt|iran|turkey|nigeria)','i') intl,
        regexp_matches(AboutMe, '(statistic|regression|causal|data scien|bayes|biostat|data analy|data min|time series|epidemi|econometr|quantita)','i') bio_stats,
        regexp_matches(AboutMe, '(learn|machine|deep|neural|artificial|tensorflow|nlp|\bAI\b)','i') bio_ml,
        regexp_matches(AboutMe, '(\b[Rr]\b|numpy|pandas|scipy|sklearn|matlab|spss|stata|python|ggplot|rstats)','i') bio_tools,
        regexp_matches(AboutMe, '(\bjava|javascript|php|front.end|backend|full.stack|android|web|angular|react|css|html|c#|developer|.net |linux|sql)','i') bio_dev,
        regexp_matches(AboutMe, '(master|student|phd|grad|msc|bsc|research|professor|candidate|postdoc|doctoral)','i') bio_study,
        regexp_matches(AboutMe, '(love|passion|enthusi|interes|learn|hobby|trying|enjoy|like|problem|learning)','i') bio_interest,
        regexp_matches(AboutMe, '(github|stack|http|www\.|href|blog|linkedin|twitter|google)','i') bio_web,
        regexp_matches(AboutMe, '(stack.?overflow|stack.?exchange| SO | CV |cross.?validated)','i') bio_stack,
        regexp_matches(AboutMe, '(by day|by night|bad pun|Favorite quote|helping to build|trying to learn)','i') bio_template,
        regexp_matches(AboutMe, '(2018|2019|2020)') bio_recent,
        regexp_matches(AboutMe, '[^ -~\n\r]') bio_foreign,
        length(regexp_replace(AboutMe,'[^<]','','g')) bio_markup,
        length(regexp_replace(AboutMe,'[^ ]','','g')) bio_spaces
        """, text=False)
    z = z.astype(np.float32).fillna(0)
    z['nm_vfrac'] = z.nm_vowels/(1+z.nm_letters)
    z['nm_cfrac'] = (z.nm_letters-z.nm_lower)/(1+z.nm_letters)
    z['anon_local'] = (z.nr>0)&(np.abs(z.nr/1.18-z.index)<np.maximum(2500,.08*z.index))
    z['anon_import'] = (z.nr>0)&~z.anon_local
    return z.add_prefix('pf_').astype(np.float32)


def extra(s,x):
    t,u,b,p,c,v = s.t,s.users,s.badges,s.posts,s.comments,s.votes
    n = len(x)
    z={}
    b = sub(b,valid(b.u,n))
    active = np.isin(b.b,[a for a in B_ACTIVE if a not in ['Caucus','Constituent','Autobiographer']])
    z['return_badge'] = lo(n,b.u[active],t-b.d[active])
    z['return'] = r = np.minimum.reduce([x.u_age.values,x.a_direct_last.values,z['return_badge']])
    z['network'] = x.u_seage/(.25+x.u_age)
    z['relage'] = x.u_age/(1+x.u_net_age)
    z['local_rate'] = np.log1p(x.u_age)*x.u_newacct
    z['time_adj'] = np.log1p(r)*np.log1p(x.u_net_age)
    z['since_active'] = (x.u_age-r)/(10+r)
    z['past_year'] = np.minimum(r,365)
    z['assoc_age'] = (x.u_net_age+x.u_age)/(x.u_age+60)
    z['acct_crossover'] = (x.u_newacct==1) & ((x.u_fields>=1)|(x.b_supporter==1))
    z['profile_mismatch'] = (x.u_fields>0)&(x.b_autobiographer==0)&(x.u_bio==0)
    z['via_network'] = (x.b_autobiographer_delay<1)&(x.u_newacct==0)
    z['recent_auto'] = np.where(x.b_autobiographer_delay>1,x.b_autobiographer_last,NEVER)
    z['action_rate'] = x.a_all_days/(x.a_after_join+7.)
    z['action_history'] = (x.a_all_days-1).clip(lower=0)/(x.a_all_span+3.)
    z['sustain'] = x.a_direct_days/np.sqrt(30+x.a_direct_last)
    z['initiative'] = x.a_all/(x.i_all+1.)
    z['independent'] = x.a_direct/(1.+x.b_action)
    # Distinguish history implied by badges on deleted posts from cold signups.
    z['no_post_despite'] = ((x.b_student==1)&(x.a_q==0)).astype(int)+((x.a_ans==0)&(x.b_teacher==1))+((x.a_post==0)&(x.b_tumbleweed>0))
    z['edited_missing'] = (x.b_editor==1)&(x.a_edit+x.a_edit_else==0)
    z['unanswered'] = (x.a_q-x.q_sum_any).clip(lower=0)
    z['unaccepted'] = (x.q_sum_any-x.a_accept).clip(lower=0)
    z['new_answer'] = np.where((x.b_scholar==0)&(x.i_answers_last<x.a_join_last),x.i_answers_last,NEVER)
    z['new_answer2'] = np.where((x.b_supporter==0)&(x.i_answers_last<x.a_join_last),x.i_answers_last,NEVER)
    z['new_comment'] = np.where((x.b_editor==0)&(x.i_comment_last<x.a_join_last),x.i_comment_last,NEVER)
    z['new_inbound'] = np.where(x.i_all_last<x.a_join_last,x.i_all_last,NEVER)
    z['rep14'] = np.where(x.b_supporter==0,x.r_rep,-10)
    z['rep125'] = np.where(x.b_critic==0,x.r_rep,-10)
    z['can_down'] = (x.b_critic==0)&((x.r_rep>=124)|((x.r_rep>=24)&(x.r_assoc==1)))
    z['voteable'] = (x.b_supporter==0)&((x.r_rep>=14)|(x.u_net_age>100)|(x.r_assoc==1))
    z['vote_recency'] = np.where(z['voteable'],r,NEVER)
    z['comm_left'] = np.where(x.b_commentator==0,10-x.a_comment,999)
    z['still_to_get'] = (1-x.b_editor)+(1-x.b_informed)+(1-x.b_supporter)+(1-x.b_scholar)+(1-x.b_teacher)+(1-x.b_student)
    z['unlock'] = (1-x.b_teacher)*(x.a_ans>0)+(1-x.b_student)*(x.a_q>0)+(1-x.b_scholar)*(x.i_replies>0)+(1-x.b_supporter)*(x.r_rep>=14)+(1-x.b_editor)*(x.a_post>0)
    z['bio_inactive'] = (x.u_bio_ready>0)&(x.a_all==0)
    z['bio_delay'] = np.where(x.u_bio_ready>0,x.u_age,NEVER)
    # When did a user first seem to have enough rep to upvote? Can they
    # definitely have the cross-site association bonus?
    good = valid(v.p,len(p.d)) & np.isin(v.k,[1,2])
    vv = sub(v,good)
    own = p.u[vv.p]
    keep = valid(own,n)
    own = own[keep]
    d = vv.d[keep]
    earned = np.where(vv.k[keep]==1,15,np.where((p.kind[vv.p[keep]]==1)&(t<day('2019-11-15')),5,10))
    ix = np.argsort(own,kind='stable')
    cum = np.cumsum(earned[ix]); ids = own[ix]
    starts = np.flatnonzero(np.diff(ids,prepend=-1))
    base = np.r_[0,cum][starts]
    cum -= np.repeat(base,np.diff(starts,append=len(ids)))
    for score in [14,49,124]:
        match = cum>=score
        z[f'first{score}'] = hi(n,ids[match],t-d[ix][match])
    z['could_vote'] = np.where((x.b_supporter==0)&(x.r_rep>=14),z['first14'],NEVER)
    z['could_critic'] = np.where((x.b_critic==0)&(x.r_rep>=124),z['first124'],NEVER)
    z['assumed_bonus'] = ((x.b_supporter>0)&(x.b_supporter_last>z['first14']))|(x.a_com_else_first>z['first49'])|((x.b_critic>0)&(x.b_critic_last>z['first124']))
    z['newly_eligible'] = (z['could_vote']<x.a_join_last)&(z['could_vote']<91)
    z['eligible_since_visit'] = z['voteable']&(x.a_join_last<z['first14'])
    # Day zero of the account vs later visits, frequency of recent returns.
    event_users = [np.where(valid(p.u,n),p.u,n), np.where(valid(c.u,n),c.u,n), b.u[active]]
    times = [t-p.d,t-c.d,t-b.d[active]]
    ids = np.concatenate(event_users)
    days = np.concatenate(times)
    sincejoin = at(x.u_age.values,ids,0)-days
    for nm,sel in [('immediate',sincejoin<1),('come',sincejoin>=1),('cameback',sincejoin>21),('return_month',sincejoin>90)]:
        z[nm+'_n'] = bc(n,ids[sel]);z[nm+'_last'] = lo(n,ids[sel],days[sel])
        z[nm+'_first'] = hi(n,ids[sel],days[sel])
    z['qtr'] = np.full(n,(pd.Timestamp('1970-01-01')+pd.Timedelta(days=t)).quarter)
    return pd.DataFrame({'e_'+k:np.asarray(v,np.float32) for k,v in z.items()})


def aux(s, db):
    """Extra labels for auxiliary engagement tasks in the multi-task MLP."""
    n,t = len(s.users.d),s.t
    assert t+HORIZON<=db.end
    labels = {}
    def future(a):
        return sub(a,(a.d>t)&(a.d<=t+HORIZON)&valid(a.u,n))
    p,c,h,b = map(future,[db.posts,db.comments,db.history,db.badges])
    labels['posts'] = bc(n,p.u)>0
    labels['asks'] = bc(n,p.u[p.kind==1])>0
    labels['answer'] = bc(n,p.u[p.kind==2])>0
    labels['comments'] = bc(n,c.u)>0
    labels['edits'] = bc(n,h.u[h.k>3])>0
    labels['active'] = bc(n,b.u[np.isin(b.b,[bd for bd in B_ACTIVE if bd not in ('Constituent','Caucus','Autobiographer')])])>0
    labels['return'] = np.logical_or.reduce(list(labels.values()))
    return pd.DataFrame(labels,dtype=np.int8)
