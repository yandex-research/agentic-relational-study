"""Read the RelBench tables and form one time-ordered activity log."""
from pathlib import Path
import time
import numpy as np
import duckdb
import pandas as pd

DB = Path('/input/relbench/rel-avito/db')
DAY = 86400
T0 = '2015-04-25'
CUTOFF = 19  # midnight on May 14


def load(until=CUTOFF):
    start = time.time()
    con = duckdb.connect(config={'threads': 10})
    for path in sorted(DB.glob('*.parquet')):
        con.sql(f"create view {path.stem} as select * from '{path}'")
    user = con.sql('''select UserID, UserAgentID ua, UserAgentOSID osid, UserAgentFamilyID family,
                    UserDeviceID device from UserInfo order by UserID''').df().fillna(-1).astype(np.int32)
    assert (user.UserID == np.arange(len(user))).all()
    print('Preparing log through day', until, flush=True)
    con.sql(f'''create macro secs(t) as date_diff('second',date '{T0}',t)::int;
               create table visits as
                 select UserID::int u, coalesce(AdID,-1)::int ad, IPID::int ip, secs(ViewDate) t
                 from VisitStream where UserID is not null and secs(ViewDate)<={DAY*until};
               create table searches as
                 select s.UserID::int u, s.SearchID, secs(s.SearchDate) t, s.IPID::int ip,
                    (coalesce(hash(SearchQuery)%2000000000,0)*(SearchQuery is not null)::int)::int query_id,
                    coalesce(length(SearchQuery),-1)::int qlen, s.LocationID loc, s.CategoryID cat,
                    s.IsUserLoggedOn::int logged,
                    coalesce(st.results,0) results, coalesce(st.num_c,0) num_c,
                    coalesce(st.clicks,0) clicks, st.ctr
                 from SearchInfo s left join (
                   select SearchID, count(*)::int results, sum(ObjectType=3)::int num_c,
                        sum(IsClick)::int clicks, round(avg(HistCTR)*100000)::int ctr
                   from SearchStream where secs(SearchDate)<={DAY*until} group by SearchID) st using(SearchID)
                 where s.UserID is not null and secs(s.SearchDate)<={DAY*until};
               create table phones as
                 select UserID::int u, coalesce(AdID,-1)::int ad, IPID::int ip, secs(PhoneRequestDate) t
                 from PhoneRequestsStream where UserID is not null and secs(PhoneRequestDate)<={DAY*until};
              ''')
    # Previous popularity (strictly before the event time). Exclude a user's own views.
    con.sql('''create table enriched as
             select v.*, coalesce(a.LocationID,-1)::int loc, coalesce(a.CategoryID,-1)::int cat,
               round(ln(1+coalesce(a.Price,0))*1000)::int price, coalesce(length(a.Title),0)::int tlen,
               (rank() over (partition by ad order by t) - rank() over (partition by ad,u order by t))::int other,
               t-min(t) over(partition by ad) age from visits v left join AdsInfo a on v.ad=a.AdID''')
    out = con.sql('''with events as (
                select u,t,0 typ,ad id,ip,cat,loc,price x,tlen y,other z,age w,0 b,0 c from enriched
                union all select u,t,1,query_id,ip,cat,loc,qlen,logged,results,num_c,clicks,coalesce(ctr,0) from searches
                union all select u,t,2,ad,ip,-1,-1,0,0,0,0,0,0 from phones)
             select u,t,typ,id,ip,cat::int cat,loc::int loc,coalesce(c.ParentCategoryID,-1)::int parent,
                coalesce(l.RegionID,-1)::int reg, x,y,z,w,b,e.c::int cc from events e
             left join Category c on e.cat=c.CategoryID left join Location l on e.loc=l.LocationID
             order by u,t,typ,id,cat,loc,x,y,z,w,b,cc''').fetchnumpy()
    con.close()
    mat = np.ascontiguousarray(np.column_stack(list(out.values())), np.int32)
    print('Read',mat.shape,'time',round(time.time()-start,1), flush=True)
    assert mat.shape[1] == 15
    return user, mat


def future(log, start, stop, n_users):
    """Supervision only. Define the cohort via the range join in the task SQL."""
    u,t,typ,a = log[:, :4].T
    m = (t > start) & (t <= stop) & (typ == 0)
    uu, tt, aa = u[m], t[m], a[m]
    result = np.zeros((n_users,6), dtype=np.int32)
    if len(uu):
        first = np.r_[True, uu[1:] != uu[:-1]]
        ids = uu[first]
        idx = np.nonzero(first)[0]
        valid = aa >= 0
        na = np.zeros(n_users,dtype=np.int32)
        seen = np.unique((uu[valid].astype(np.int64)<<32)+aa[valid])
        na[:] = np.bincount(seen >> 32, minlength=n_users)
        day = (tt-start-1)//DAY
        nd = np.add.reduceat(first | np.r_[False,day[1:]!=day[:-1]],idx)
        nsess = np.add.reduceat(first | np.r_[False,np.diff(tt)>1200],idx)
        result[ids,0] = na[ids]
        result[ids,1] = np.diff(np.r_[idx,len(uu)])
        result[ids,2] = nd
        result[ids,3] = nsess
        result[ids,4] = tt[idx]-start
        result[ids,5] = tt[np.r_[idx[1:],len(uu)]-1]-tt[idx]
    return pd.DataFrame(result,columns=['ads','n','ndays','nsess','first','span'])
