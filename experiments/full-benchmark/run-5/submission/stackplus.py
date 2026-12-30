"""Additional intervals, responses to posts, and network reputation features."""
from common import *
C=pl.col
U='UserId'; P='PostId'; G='ParentId';Q='isq'; A='isa'; TS='age'

def agg(df,key,prefix,exprs):
    z=df.group_by(key).agg(exprs)
    return z.rename({c:prefix+c for c in z.columns if c!=key})

def stats(cols,func):return [getattr(C(c),f)().alias(c+'_'+f) for f in func.split() for c in cols.split()]

def prep(D):
    about=C('AboutMe').fill_null('');name=C('DisplayName').fill_null('');web=C('WebsiteUrl').fill_null('')
    x=D.scan('users','CreationDate').sort('Id').select([
        C('Id').alias(U),C('AccountId'),C('CreationDate').dt.year().alias('registered'),
        about.str.count_matches('href').alias('bio_links'),about.str.count_matches('(?i)stack|exchange|overflow|stats|quora|github').alias('bio_social'),
        web.str.contains('(?i)github|linkedin|facebook|twitter|blog').alias('soc_url'),web.str.contains('(?i)edu|university').alias('edu_url'),
        about.str.contains('(?i)machine learning|deep learning|artificial intelligence|data scien').alias('bio_data'),
        about.str.contains('(?i)master|student|learning|beginner').alias('bio_student'),
        name.str.contains('^[A-Z][a-z]+ [A-Z][a-z]+$').alias('fullname'),name.str.contains('^[a-zA-Z]+$').alias('word'),
        name.str.contains(r'[^A-Za-z0-9 ]').alias('special'),name.str.contains('(?i)stat|data|prob|math|learn|machine').alias('statname'),
        (name.str.to_lowercase()==name).alias('lower'),name.str.count_matches('[A-Z]').alias('num_upper'),
        C('CreationDate').dt.month().alias('regmonth'),C('CreationDate').dt.day().alias('regday'),
        C('Location').str.contains('(?i)india|bangalore|hyderabad|delhi|mumbai').alias('asia'),
        C('Location').str.contains('(?i)germany|france|italy|spain|berlin|paris').alias('europe')]).collect()
    return x.with_columns([(C('AccountId').rolling_quantile(q,window_size=300,min_samples=5)-C('AccountId')).alias('account'+str(int(q*100))) for q in [.5,.95]]).drop('AccountId')

def byday(d,key,prefix):
    # Separate distinct occasions from bursts on a single day
    r=d.select(key,C('age').floor().alias('day')).drop_nulls(key).group_by(key,'day').len().sort(key,'day')
    gap=C('day').shift(-1).over(key)-C('day')
    r=r.with_columns(gap.alias('gap'))
    a=C('day')
    out=agg(r,key,prefix,[*stats('gap','max min mean median std first'),*stats('len','max first mean'),
          *[a.get(i,null_on_oob=True).alias('date'+str(i)) for i in [1,2,4,9]],
          *[(-a/k).exp().sum().alias('exp'+str(k)) for k in [10.,60.,300.,1000.]],
          (C('gap')<7).mean().alias('short'),(C('gap')<90).mean().alias('quarter'),
          (a<31).sum().alias('month'),(a<90).sum().alias('qtr'),(a<730).sum().alias('two'),
          ((a.max()+2).log()-(a.min()+1).log()).alias('logspan'),(a.max()-a.min()).alias('lifetime'),
          (a.min()/(C('gap').median()+3)).alias('overdue'),((a+1).log()).mean().alias('logmean'),
          (a.max()/pl.len()).alias('inverse'),(pl.len()/(15.+a.max())).alias('longrate')])
    return out

def actions():
    age=C('age')
    return [pl.len().alias('n'),age.min().alias('latest'),age.floor().n_unique().alias('days'),
            (age<5).sum().alias('new'),(age<91).sum().alias('q'),(age<365).sum().alias('year'),
            (-age/40.).exp().sum().alias('activity')]

def plus(z,c,h,v,b,usr,question,profile):
    u=usr.select(U,'age','reputation','qn','partlast','partfirst','bdb8','bdb4','bdb9','bdb16','need','offset','bdsince4','bdsince9','bdsince16','bdsince8','netage','paccept_sum_sum','pdown_sum_sum','pup_sum_sum','bio','bdb2','bdb13','bdb1','bdb0','cn','bdn')
    # Build on post and user histories, not task tables
    u=u.join(profile,on=U,how='left')
    eng=pl.concat([x.select(U,TS).drop_nulls(U) for x in (z,c,v)])
    u=u.join(byday(eng,U,'occ'),on=U,how='left')
    age=C('age')
    own=z.select(P,U,TS,Q,G).rename({U:'author',TS:'postage'})
    c=c.join(own,on=P,how='left')
    h=h.filter(C('edit')>0).join(own,on=P,how='left')
    others=c.filter(C(U)!=C('author'))
    # Last question and reactions to the question; responses to answers
    answers=z.filter(C(A)==1).select(G,U,TS,'score','up_sum','accept_sum','blen').join(own.select(C(P).alias(G),'author','postage'),on=G,how='left')
    for r in [agg(others.filter(C(Q)==1),'author','received_q',actions()),
              agg(others.filter(C(Q)==0),'author','received_a',actions()),
              agg(answers.filter(C(U)!=C('author')),'author','reply',actions()+[C('accept_sum').sum().alias('accepted'),(C('postage')-age).mean().alias('delay')]),
              agg(h.filter(C('author')!=C(U)),'author','edited_by_others',actions())]:
        u=u.join(r.rename({'author':U}),on=U,how='left')
    for r in [agg(others,U,'otherthread',actions()+[(age<C('postage')-3).mean().alias('late'),C('mention').mean().alias('ping')]),
              agg(c.filter(C(U)==C('author')),U,'mythread',actions()),
              agg(h.filter(C(U)==C('author')),U,'myedits',actions()),
              agg(answers,U,'answers',[(C('postage')-age).median().alias('delay'),(C('postage')-age).max().alias('oldest')]),
              agg(v.join(own.select(P,'author'),on=P,how='left').rename({U:'actor','author':U}),U,'myvotes',actions())]:
        u=u.join(r,on=U,how='left')
    mine=z.drop_nulls(U)
    thread=mine.with_columns([
        (C('totup')/(age+60)).alias('trate'),(C('tot365')/(age+60).clip(60,425)).alias('yrate'),
        (C('tot91')/(age+30).clip(30,121)).alias('qrate'),(C('score')==0).alias('zero'),
        (C('an').fill_null(0)<1).alias('unanswered'),(C('totup')==0).alias('cold'),
        (C('score')>=9).alias('near'),(C('score')==9).alias('verynear'),
        (C('tot365')>0).alias('alive'),(C('tot91')>0).alias('hotq')])
    for flag,p in [(Q,'ques'),(A,'ans')]:
        s=thread.filter(C(flag)==1)
        feats=stats('zero cold near verynear alive hotq unanswered bodydiff','sum')+stats('trate yrate qrate tot91 tot365','max mean')
        feats+=[C(k).sort_by('age').first().alias('last_'+k) for k in ['score','totup','tot91','blen','threadlast','closed_sum','edit_sum','bodydiff','cn','an']]
        if flag==Q:
            feats.extend(stats('titlediff tagdiff closed_sum reopened_sum inn outn fav_sum','sum')+stats('inn fav_sum','max')+[
             (C('totup')>5).sum().alias('n5'),(C('totup')>=2).sum().alias('n2'),(C('totup')>=10).sum().alias('n10'),
             (C('totup')+1).log().sum().alias('logvotes'),(C('tot365')+1).log().sum().alias('logrecent'),(C('tot91')+1).log().sum().alias('logquarter'),
             C('totup').sort(descending=True).get(1,null_on_oob=True).alias('secondvotes'),C('totup').sort(descending=True).get(2,null_on_oob=True).alias('thirdvotes'),
             C('totup').median().alias('medvotes'),C('age').mean().alias('meanage'),
             (C('age')-C('threadlast')).max().alias('attention'),(C('age')-C('vlast')).max().alias('lastvote'),
             C('age').filter(C('score')==0).min().alias('lastno'),C('vfirst').max().alias('firstv')])
        u=u.join(agg(s,U,p,feats),on=U,how='left')
    f=lambda c:C(c).cast(pl.Float32).fill_null(0)
    u=u.with_columns((age-C('bdsince8')).alias('whenyr'),(age-C('bdsince4')).alias('whenpop'),
        ((C('partlast')-C('replylatest'))).alias('afterreply'),(C('partlast')-C('received_qlatest')).alias('aftercomm'),
        (C('partlast')-C('myvoteslatest')).alias('aftervote'),(C('partlast')-C('myeditslatest')).alias('afteredit'),
        (f('need').abs()).alias('absneed'),((f('need')+100).abs()).alias('absneednet'),
        ((f('need')+95).abs()<=7).alias('near_net'),(f('need').abs()<10).alias('near0'),
        ((age-C('partfirst'))<2).alias('samejoin'),(f('qn')-f('bdb4')).alias('nopop'),
        (f('quesn5')-f('bdb4')).alias('notyet5'),(f('quesn10')-f('bdb9')).alias('notyet10'),
        (f('queslogrecent')/(f('queslogvotes')+.5)).alias('recentvotes'),(f('queslogvotes')/(f('qn')+1)).alias('avglog'),
        (f('queslogvotes')/(f('bdb4')+.5)).alias('viewslog'),(f('queslogrecent')/(f('bdb4')+.5)).alias('recentlog'),
        (f('quesalive_sum')/(f('qn')+.1)).alias('alivefrac'),(f('queshotq_sum')/(f('qn')+.1)).alias('hotfrac'),
        (f('quesalive_sum')-f('bdb4')).alias('await'),(f('cn')%10).alias('commres'),(10-f('cn')).alias('commgoal'),
        (f('reputation')-10*f('quesfav_sum_sum')).alias('repfav'),(f('reputation')%200).alias('repmod'))
    # Vote dynamics of a whole thread, plus indicators of the reach of a
    # question inferred from the owner's earned view badges.
    positive=v.filter(C('up')==1)
    q=question.select(P).join(own,on=P,how='left')
    q=q.join(usr.select(U,'bdb4','bdb9','bdb16','qn','bdsince4','bdsince9','bdsince16','reputation','partlast','partdays'),left_on='author',right_on=U,how='left')
    q=q.join(byday(positive,P,'vote'),on=P,how='left')
    ta=positive.join(own.select(P,G),on=P,how='left').with_columns(pl.coalesce(G,P).alias('thread'))
    q=q.join(byday(ta,'thread','view'),left_on=P,right_on='thread',how='left')
    q=q.join(agg(positive,P,'lag',[(age==k).sum().alias(str(k)) for k in [0,1,2,3,4,5,6]]+
                [((age>=k)&(age<2*k)).sum().alias('interval'+str(k)) for k in [7,15,30,60,90,180,365,730]]),on=P,how='left')
    q=q.join(agg(answers.join(usr.select(U,'reputation','partdays'),on=U,how='left'),G,'answer',stats('reputation partdays','mean max')+[(C('postage')-age).min().alias('firstdelay')]),left_on=P,right_on=G,how='left')
    q=q.join(agg(others,P,'response',actions()),on=P,how='left')
    q=q.join(agg(h.filter(C(U)==C('author')),P,'ownedit',actions()),on=P,how='left')
    q=q.with_columns((C('postage')-C('bdsince4')).alias('poplag'),(C('postage')-C('bdsince9')).alias('notlag'),
        (f('bdb4')/(f('qn')+.1)).alias('popfrac'),(f('bdb9')/(f('qn')+.1)).alias('notfrac'),
        (C('viewexp60.0')/(C('viewexp300.0')+.1)).alias('viewratio'),(C('voteexp60.0')/(C('voteexp300.0')+.1)).alias('voteratio'))
    q=q.drop('author','postage',G,Q)
    return u.select(U,*[k for k in u.columns if k not in usr.columns]),q
