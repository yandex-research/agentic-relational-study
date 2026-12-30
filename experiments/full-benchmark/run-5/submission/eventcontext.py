"""Invitation burden relative to the user's onboarding and activity in their region."""
from common import *
DAY=pd.Timedelta('1d')

def more(u,z,h,ki,t):
    xx=[];loc=u.loc[z.index,['location','timezone','locale','gender','joinedAt','birthyear']].copy()
    loc['since']=(t-loc.joinedAt)/DAY
    h=h.copy()
    h['signed']=(h.start_time-h.user.map(loc.joinedAt))/DAY
    h['early']=(h.signed<0)*1
    h['later']=(h.signed>0)*1
    h['near']=(h.signed.abs()<10)*1
    h['active']=(h['no']+h.going>0)*1
    h['many']=(h['size']>=2500)*1
    h['tiny']=(h['size']<200)*1
    h['localhour']=(h.hr+h.user.map(loc.timezone)/60.)%24
    h['odd']=(h.localhour<8)*1
    h['weekend']=((h.weekday==5)|(h.weekday==6))*1
    h['day']=h.start_time.dt.floor('D')
    h['user_host']=(h.user==h.user_id).fillna(False).astype(int)
    h['expected']=(h.eyes+h.emaybe-h.going+3)/(h['size']+20)
    h['binary_expected']=(h.expected>.16)*1
    h['known_host']=h.user_id.notna().astype(int)
    h['off_ratio']=(h.ff+10)/(h.off+10)
    h['logknown']=np.log1p(h.known)
    h['proximity']=h.signed.abs()
    g=h.groupby('user');base=pd.DataFrame(index=z.index)
    base['priorjoin']=g.early.sum();base['afterjoin']=g.later.sum();base['nearjoin']=g.near.sum()
    base['future_ratio']=(base.afterjoin+.35)/(base.priorjoin+1.)
    base['pre_rate']=base.priorjoin/(base.afterjoin+base.priorjoin+.6)
    base['post_rate']=base.afterjoin/(loc.since+9.)
    base['nearest']=g.proximity.min();base['furthest']=g.proximity.max()
    base['tocurrent']=g.signed.max();base['fromfirst']=g.signed.min()
    base['span']=g.age.max()-g.age.min();base['distinct']=g.day.nunique()
    base['stops']=g.city.nunique();base['cityratio']=base.stops/(base.distinct+1)
    base['normed']=(g.going.sum()+.4)/(g.expected.sum()+.7)
    base['attend']=g.going.sum()/(g.active.sum()+.45)
    base['positiverate']=(g.going.sum()+.35)/(g.size()+1.)
    base['invitefreq']=g.invited.sum()/(base.distinct+2.)
    base['relative']=base.positiverate-g.expected.mean()
    base['f_expect']=(g.invited.sum()+.25)/np.log(z.friends+5.)
    base['launch']=base.tocurrent/(loc.since+5)
    base['density']=base.distinct/(g.age.max()+15)
    base['samedate']=g.size()-base.distinct
    base['weekends']=g.weekend.sum()
    xx.extend([base,g[['active','user_host','many','tiny','weekend','early','odd','known_host','near','off_ratio','logknown','binary_expected']].mean().add_prefix('m_')])
    for tag,flag in [('pre',h.signed<0),('post',h.signed>=0),('going',h.going==1),('inv',h.invited==1)]:
        q=h[flag].groupby('user');d=q[['going','invited','many','active','maybe','weekend']].sum()
        d['nd']=q.day.nunique();d['pr']=(d.going+.45)/(q.size()+1.35);d['ivrate']=(d.invited+.95)/(q.size()+1.3)
        d['last']=q.signed.max();d['first']=q.signed.min();d['volume']=(q.size()+1)/(q.age.max()+7)
        d['rate_diff']=d.pr-q.expected.mean();d['penetration']=q.logknown.mean()
        xx.append(d.add_prefix(tag+':'))
    # Recent distinct occasions, including the tail of the invitation counts
    h2=h.groupby(['user','day'])[['going','invited','active','yes','maybe','many']].sum().reset_index().sort_values('day')
    h2['idle']=h2.groupby('user').day.diff()/DAY;h2['multiple']=(h2.invited>2)*1
    h2['attend']=(h2.going>0)*1;h2['cnt']=h2.active+h2.invited
    q=h2.groupby('user');fields=['idle','going','invited','multiple','attend','many','cnt']
    xx.extend([q[fields].mean().add_prefix('daily_mean'),q[fields].last().add_prefix('daily_last'),q[fields].max().add_prefix('daily_max')])
    for k in [12,45]:
        w=np.exp(-h.age/k);d=h[['invited','going','active','many']].multiply(w,axis=0);d['cnt']=w
        d=d.groupby(h.user).sum();d['intensity']=(d.invited+.1)/(g.invited.sum()+1.)
        d['response']=(d.going+.45)/(d.cnt+1.5);d['invite']=(d.invited+.75)/(d.cnt+1.5)
        xx.append(d.add_prefix(f'wt{k}_'))
    # Historical activity in the same locale and time zone
    loc['active']=base.distinct.notna();loc['friends']=z.friends;loc['n']=z.n999
    loc['inv']=z.invited999;loc['go']=z.going999;loc['quiet']=(z.n999>0)&(z.going999==0)
    loc['has_many']=(z.invited999>=6);loc['fresh']=(loc.since<14)
    loc['response']=base.positiverate;loc['recent']=z.n14;loc['recent_inv']=z.invited14;loc['recent_go']=z.going14
    loc['repeated']=(z.going14>0)&(z.going999>1)
    for k in ['timezone','locale']:
        fields=['active','friends','n','inv','go','quiet','has_many','fresh','response','recent_inv','recent_go','repeated']
        g=loc.groupby(k);d=g[fields].transform('mean');d['size']=g.friends.transform('size')
        d['norm_friends']=loc.friends/(d.friends+10);d['relvotes']=loc.inv/(d.inv+1);d['join']=loc.since/(g.since.transform('mean')+1)
        xx.append(d.add_prefix(k+':'))
    # interest record timestamps and still unseen events (without using their dates)
    a=ki.copy();a['unseen']=(~a.event.isin(h.event))*1;a['uninv']=a.invited*a.unseen;a['unint']=a.interested*a.unseen
    a['latency']=(a.timestamp-a.user.map(loc.joinedAt))/DAY
    q=a.groupby('user');d=q[['unseen','uninv','unint','not_interested']].sum();d['latency']=q.latency.min();d['seen_times']=q.timestamp.nunique()
    d['long']=q.latency.max();xx.append(d.add_prefix('suggest_'))
    return pd.concat(xx,axis=1).reindex(z.index).astype('float32').add_prefix('adj:')
