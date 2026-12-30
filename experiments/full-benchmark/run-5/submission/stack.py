"""Stack Exchange: history of participation and attention, and badge mechanics."""
from common import *
import gc
D=Data('stack')
C=pl.col
U='UserId'; P='PostId'; G='ParentId';Q='isq'; A='isa'; TS='age'
PATH=Path('/work/stack_val' if VAL else '/work/stack_train'); PATH.mkdir(exist_ok=True)
DAY=pd.Timedelta('1d')

def read(name,time='CreationDate'):
    return D.scan(name,time).with_columns(((D.cut-C(time)).dt.total_milliseconds()/86400000).alias('t'))

def common_text(c):
    # normalized fingerprint of the words, tolerant of formatting, HTML,
    # math, links and markdown. Compare the public post and its edit log.
    return c.str.replace_all(r'<[^<>\n]*>',' ').str.replace_all(r'https?://\S+',' ').str.to_lowercase().str.replace_all(r'[^a-z]+',' ').str.replace_all(r'\b[a-z]{1,3}\b','').str.replace_all(' +','').hash(seed=42)

def load():
    global users,posts,history,comments,votes,badges,links
    users=read('users').select([
        C('Id').alias(U),'t','AccountId',C('DisplayName').str.contains('^user[0-9]+$').cast(pl.Int8).alias('anon'),
        *[C(c).str.len_chars().fill_null(0).alias(c+'Len') for c in ['DisplayName','WebsiteUrl','Location','AboutMe']],
        C('DisplayName').str.count_matches(' ').alias('spaces'),C('DisplayName').str.count_matches('[0-9]').alias('digits'),
        C('AboutMe').str.contains('(?i)statistics|statistician|mathematics').cast(pl.Int8).alias('stats'),
        C('AboutMe').str.contains('(?i)phd|ph.d|university|research').cast(pl.Int8).alias('acad'),
        C('AboutMe').str.contains('(?i)developer|engineer|software').cast(pl.Int8).alias('sw'),
        C('Location').str.contains('(?i)usa|united states|canada|london|united kingdom').cast(pl.Int8).alias('eng'),
        C('CreationDate').dt.weekday().alias('joinday'),C('CreationDate').dt.hour().alias('joinhr')
    ]).collect().sort(U)
    # Relative age of a network-wide account at the time of registration.
    users=users.with_columns((C('AccountId').rolling_max(400,min_samples=1)-C('AccountId')).alias('netage')).with_columns((C('netage')/(C('netage')+C('AccountId')+2)).alias('netfrac'))
    posts=read('posts').select([
        C('Id').alias(P),C('OwnerUserId').alias(U),G,'t',(C('PostTypeId')==1).cast(pl.Int8).alias(Q),(C('PostTypeId')==2).cast(pl.Int8).alias(A),
        C('CreationDate').dt.hour().alias('phour'),C('CreationDate').dt.weekday().alias('pdow'),
        C('Title').str.to_lowercase().str.strip_chars().hash().alias('titlehash'),C('Tags').hash().alias('taghash'),
        C('Title').str.len_chars().alias('titlelen'),C('Tags').str.count_matches('<').alias('ntags'),C('Tags').str.extract('<([^<>]+)>',1).alias('tag1'),
        C('Title').str.contains(r'(?i)^(how|why|what|when|which|difference)').cast(pl.Int8).alias('how'),
        C('Title').str.contains(r'\?').cast(pl.Int8).alias('qm'),
        C('Body').str.len_chars().alias('blen'),C('Body').str.count_matches('<p>').alias('np'),C('Body').str.count_matches('href=').alias('urls'),
        C('Body').str.count_matches(r'\$').alias('math'), C('Body').str.count_matches('<code>').alias('code'), C('Body').str.count_matches('<img').alias('img'),
        common_text(C('Body')).alias('bodyhash'),
        *[C('Tags').str.contains('<'+s+'>').cast(pl.Int8).alias('topic'+str(i)) for i,s in enumerate(['r','regression','machine-learning','python','self-study','hypothesis-testing','time-series','neural-networks','probability','distributions','correlation','logistic'])]
    ]).collect().sort(P)
    ht=C('PostHistoryTypeId')
    history=read('postHistory').select([P,U,'t',ht.alias('ht'),(ht>3).cast(pl.Int8).alias('edited'),ht.is_between(4,9).cast(pl.Int8).alias('edit'),
        ht.is_in([10,12]).cast(pl.Int8).alias('closed'),ht.is_in([11,13]).cast(pl.Int8).alias('reopened'),
        pl.when(ht.is_in([1,4,7])).then(C('Text').str.to_lowercase().str.strip_chars().hash()).alias('titleh'),
        pl.when(ht.is_in([3,6,9])).then(C('Text').hash()).alias('tagh'),
        pl.when(ht.is_in([2,5,8])).then(common_text(C('Text'))).alias('bodyh')]).collect().sort('t',descending=True)
    comments=read('comments').select([P,U,'t',C('Text').str.len_chars().alias('clen'),C('Text').str.contains('@').cast(pl.Int8).alias('mention')]).collect()
    v=C('VoteTypeId')
    votes=read('votes').select([P,U,'t',*[v.eq(n).cast(pl.Int8).alias(c) for n,c in [(2,'up'),(1,'accept'),(3,'down'),(10,'fav'),(8,'bounty'),(9,'won')]]]).collect()
    badges=read('badges','Date').select([U,'t','Name','Class','TagBased']).collect()
    links=read('postLinks').select([P,'RelatedPostId','t']).collect()
    log('loaded')

def past(df,n):return df.filter(C('t')>=n).with_columns((C('t')-n).alias(TS))
def future(df,n):return df.filter((C('t')<n)&(C('t')>=n-91))
def agg(df,key,prefix,exprs):
    x=df.group_by(key).agg(exprs)
    return x.rename({c:prefix+c for c in x.columns if c!=key})
def stats(cols,func):return [getattr(C(c),f)().alias(c+'_'+f) for f in func.split() for c in cols.split()]

def acts(windows=(7,30,91,365),full=False):
    age=C(TS)
    f=[pl.len().alias('n'),age.min().alias('last'),age.max().alias('first')]
    if full:
        f+=[(age.max()-age.min()).alias('span'),age.std().alias('std'),age.mean().alias('mean'),
            age.floor().n_unique().alias('days'),(age/30).floor().n_unique().alias('months'),
            (age/7).floor().n_unique().alias('weeks'),(age/91).floor().n_unique().alias('qtrs'),
            (age<2).sum().alias('now'),((age>=330)&(age<400)).sum().alias('annual'),
            age.filter(age<91).floor().n_unique().alias('days91'),age.filter(age<365).floor().n_unique().alias('days365'),
            (-age/45).exp().sum().alias('wt'), (1/(age+1)).sum().alias('intensity')]
    return f+[(age<w).sum().alias('n'+str(w)) for w in windows]

def post_features(p,h,c,v,l):
    # visible votes, thread activity and latest revision for each post
    ups=v.filter(C('up')==1)
    z=p.join(agg(v,P,'',stats('up accept down fav bounty won','sum')+[(C(TS).min()).alias('lastvote')]),on=P,how='left')
    z=z.join(agg(ups,P,'v',acts([1,3,7,14,30,60,91,180,270,365,730],True)),on=P,how='left')
    z=z.join(agg(c,P,'c',acts()+[C(U).n_unique().alias('unique'),C('clen').mean().alias('len')]),on=P,how='left')
    z=z.join(agg(l,P,'out',acts([91])),on=P,how='left').join(agg(l,'RelatedPostId','in',acts([30,91,365])),left_on=P,right_on='RelatedPostId',how='left')
    hfeat=agg(h,P,'',stats('edit closed reopened','sum')+[C(TS).min().alias('hlast'),*[C(k+'h').drop_nulls().last().alias(k+'h') for k in ['tag','body','title']]])
    z=z.join(hfeat,on=P,how='left')
    tags=['tag','body','title']
    z=z.with_columns([C(c).fill_null(0) for c in ['up_sum','down_sum','accept_sum','fav_sum','bounty_sum','won_sum','edit_sum','closed_sum','reopened_sum']]+[(C(k+'hash')!=C(k+'h')).cast(pl.Int8).alias(k+'diff') for k in tags]).drop(*[k+s for k in tags for s in ['hash','h']])
    z=z.with_columns((C('up_sum')-C('down_sum')).alias('score'),(C('age')-C('vfirst')).alias('firstlag'),(C('age')-C('hlast')).alias('editlag'),(C('up_sum')/(C(TS)+90)).alias('votesperday'))
    z=z.with_columns((C('vn91').fill_null(0)/(C('up_sum')+1)).alias('vratio'),((C('vn365').fill_null(0)-C('vn91').fill_null(0))).alias('prior'),(C('up_sum')+C('fav_sum')*1.5).alias('interest'))
    # answer engagement drives both reputation and question reach
    ans=agg(z.filter(C(A)==1),G,'a',acts()+stats('up_sum score vn7 vn30 vn91 vn365 accept_sum fav_sum cn cn91 edit_sum bodydiff','sum')+stats('up_sum score blen math urls votesperday','max')+stats('vlast clast hlast','min'))
    z=z.join(ans,left_on=P,right_on=G,how='left')
    z=z.with_columns((C('aup_sum_sum').fill_null(0)+C('up_sum')).alias('totup'),
        (C('avn91_sum').fill_null(0)+C('vn91').fill_null(0)).alias('tot91'),(C('avn365_sum').fill_null(0)+C('vn365').fill_null(0)).alias('tot365'),
        pl.min_horizontal('vlast','clast','hlast','avlast_min','aclast_min','alast','inlast').alias('threadlast'))
    z=z.with_columns((C('totup')/(C(TS)+100)).alias('rate'),(C('tot91')/(C('tot365')+1)).alias('hot'),(C('tot365')/(C('totup')+1)).alias('hotyear'))
    return z

def user_features(n,z,c,h,v,b):
    # split out actions by the user from those by others on their content
    age=C('age'); profile=past(users,n).drop('t')
    eng=pl.concat([d.select(U,TS).drop_nulls(U) for d in (z,c,v)])
    r=agg(eng,U,'part',acts(full=True))
    x=profile.join(r,on=U,how='full',coalesce=True)
    mine=z.drop_nulls(U); myq=mine.filter(C(Q)==1); mya=mine.filter(C(A)==1)
    owner=mine.select(P,U,TS).rename({U:'author',TS:'postage'})
    c=c.join(owner,on=P,how='left').with_columns((C('author')==C(U)).cast(pl.Int8).alias('self'))
    edits=h.filter(C('edit')==1).join(owner,on=P,how='left').with_columns((C('author')==C(U)).cast(pl.Int8).alias('self'))
    hs=agg(edits,U,'e',acts()+stats('self','sum mean')+[C(P).n_unique().alias('posts')])
    for r in [
        agg(c,U,'c',acts(full=True)+stats('clen mention self','mean')+[C(P).n_unique().alias('posts'),C('author').n_unique().alias('authors')]),
        agg(c.filter(C('self')==0),'author','receive',acts()),hs,
        agg(v.filter(C(U).is_not_null()),U,'give',acts((91,))),
        agg(mine,U,'p',acts(full=True)+stats('up_sum down_sum accept_sum bounty_sum won_sum','sum')+stats('blen phour','mean')+stats('hlast vlast','min')),
        agg(myq,U,'q',acts()+stats('up_sum down_sum accept_sum score fav_sum an aaccept_sum_sum closed_sum cn edit_sum tagdiff titlediff bodydiff totup tot91 tot365','sum')+
            stats('up_sum score fav_sum totup tot91 tot365 rate','max')+stats('threadlast vlast alast','min')+stats('blen titlelen ntags how qm math urls code img','mean')+[C('tag1').n_unique().alias('topics'),(age<365).sum().alias('recent')]),
        agg(mya,U,'a',acts()+stats('up_sum score vn91 vn365 accept_sum cn','sum')+stats('up_sum score votesperday','max')+stats('blen','mean')+stats('vlast','min')),
    ]:
        if 'author' in r.columns:r=r.rename({'author':U})
        x=x.join(r,on=U,how='left')
    # counts by name and recency, including passive awards
    names=['Student','Autobiographer','Supporter','Editor','Popular Question','Scholar','Informed','Tumbleweed','Yearling','Notable Question','Teacher','Nice Answer','Nice Question','Commentator','Revival','Custodian','Famous Question','Enlightened','Necromancer','Curious','Critic','Good Answer','Good Question','Enthusiast','Favorite Question','Promoter','Announcer']
    bc=acts(full=True)+[C('Name').n_unique().alias('diversity'),(C('Class')<3).sum().alias('silver')]
    for j,key in enumerate(names):
        flag=C('Name')==key
        bc.append(flag.sum().alias('b'+str(j)))
        if j<12 or j==16:bc.append(age.filter(flag).min().alias('since'+str(j)))
    auto=['Popular Question','Nice Question','Nice Answer','Notable Question','Famous Question','Yearling','Tumbleweed','Good Answer','Good Question','Enlightened','Favorite Question']
    flag=C('Name').is_in(auto)
    bc.extend([flag.sum().alias('passive'),age.filter(~flag).min().alias('lastactive'),age.filter(flag).min().alias('lastpassive'),(~flag).sum().alias('active')])
    x=x.join(agg(b,U,'bd',bc),on=U,how='left')
    # Counts of opportunities close to vote thresholds for each kind of badge.
    for f,k in [(myq,'qt'),(mya,'at')]:
        goals=[]
        for threshold in [1,5,10,25,100]:
            gap=threshold-C('score')
            goals += [gap.filter(gap>0).min().alias('gap'+str(threshold)),
                      (gap<=0).sum().alias('earned'+str(threshold)),
                      (C('vn365')/(gap+1).clip(1,1e9)).filter(gap>0).max().alias('moment'+str(threshold))]
        x=x.join(agg(f,U,k,goals),on=U,how='left')
    f=lambda col:C(col).cast(pl.Float32).fill_null(0)
    rep=f('pup_sum_sum')*10+f('paccept_sum_sum')*15-2*f('pdown_sum_sum')+f('qaaccept_sum_sum_sum')*2
    rn=(f('bdb8')+1)*200
    years=(age/365.25).floor()
    x=x.with_columns(rep.alias('reputation'),(rep-rn).alias('need'),(rep/(age+10)).alias('rep_rate'),
            (rn/(1+rep.clip(0,10000000))).alias('reprel'),(age-365.25*(f('bdb8')+1)).alias('offset'),
            (years-f('bdb8')).alias('years_waiting'),(years*200-rep).alias('balance'),(age%365.25).alias('anniversary'),
            (f('qn')-f('bdb4')).alias('unpopular'),(f('bdb4')-f('bdb9')).alias('unnotable'),(f('bdb9')-f('bdb16')).alias('unfamous'),
            (f('bdb4')/(f('qn')+1)).alias('popfrac'),(C('qfirst')-C('bdsince4')).alias('poplag'),(C('qfirst')-C('bdsince9')).alias('notlag'),
            (C('qfirst')/(C('qfirst')-C('bdsince4')+1)).alias('popage'),(C('qfirst')/(C('qfirst')-C('bdsince9')+1)).alias('notage'),
            (C('qtotup_sum')/(f('bdb4')+f('bdb9')*2+f('bdb16')*8+1)).alias('viewsrate'),
            ((f('AboutMeLen')>0)&(f('bdb1')==0)).cast(pl.Int8).alias('bio'),
            (age-C('partfirst')).alias('signupgap'),(age-C('bdfirst')).alias('bdsignupgap'),(C('partlast')-C('bdlast')).alias('diff'),
            pl.min_horizontal('partlast','bdlastactive','elast').alias('latest'),
            (C('partdays')/(age+10)).alias('activity'),(C('partlast')/(C('partfirst')+1)).alias('absence'),
            (f('partdays91')/(C('partdays')+1)).alias('activeratio'),(age-C('partlast')).alias('life'),
            (C('partdays365')/(C('partdays')+1)).alias('yr_ratio'),(C('partdays')/(C('partspan')+1)).alias('daily'))
    x=x.with_columns(((C('offset')>=-91)&(C('offset')<=0)).cast(pl.Int8).alias('possible'),(C('need')/(f('qtot91_sum')+f('avn91_sum')+1)).alias('needrate'),(C('latest')-C('partlast')).alias('diff2'))
    return x

def question_features(z):
    authors=agg(z,U,'usr',acts((91,))+stats('score up_sum isq','sum'))
    q=z.filter(C(Q)==1).drop('t','isq','isa','ParentId').join(authors,on=U,how='left').drop(U)
    q=q.with_columns([pl.len().over('tag1').alias('ntag')]+[C(k).mean().over('tag1').alias('tag'+k) for k in ['up_sum','vn91','tot91','age']]).drop('tag1')
    return q

def save(x,idcol,task,n):
    x=x.filter(C(idcol).is_not_null()).sort(idcol)
    x=x.cast({k:pl.Float32 for k in x.columns if k!=idcol})
    x.write_parquet(PATH/f'{task}_{n}.parquet',compression='lz4')

def snapshot(n):
    p,h,c,v,b,l=[past(df,n) for df in (posts,history,comments,votes,badges,links)]
    z=post_features(p,h,c,v,l)
    usr=user_features(n,z,c,h,v,b)
    q=question_features(z)
    if n:
        engagements=pl.concat([future(df,n).select(U).drop_nulls() for df in [posts,comments,votes]])
        usr=usr.join(agg(engagements,U,'',[pl.len().alias('yeng')]),on=U,how='left').join(agg(future(badges,n),U,'',[pl.len().alias('ybd')]),on=U,how='left')
        usr=usr.with_columns(C('yeng','ybd').fill_null(0).clip(0,1))
        q=q.join(agg(future(votes,n),P,'',[C('up').sum().alias('yv')]),on=P,how='left').with_columns(C('yv').fill_null(0))
    import stackplus
    eu,eq=stackplus.plus(z,c,h,v,b,usr,q,profile)
    save(eu,U,'usrex',n)
    save(eq,P,'posex',n)
    save(usr,U,'user',n)
    save(q,P,'post',n)
    log('snapshot',n,usr.shape,q.shape)

# Days back from frozen DB; recent snapshots have higher density.
STEPS=[0]+[91*i for i in range(1,17)]+[91*i+45 for i in range(1,6)]

if __name__=='__main__':
    if '--cached' not in sys.argv:
        import stackplus
        profile=stackplus.prep(D)
        load()
        for n in STEPS:snapshot(n)
        del users,posts,history,comments,votes,badges,links
        gc.collect()
    if '--features' not in sys.argv:
        from stackfit import train
        train(D,PATH,STEPS)
