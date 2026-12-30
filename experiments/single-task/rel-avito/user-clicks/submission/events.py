"""Turn Avito relations into event records. No fitting on query inputs."""
from pathlib import Path
import time
import duckdb

DATA = Path('/input/relbench/rel-avito')
DAY = 86400
ORIGIN = '2015-04-25'
TEST_DAY = 19


def load_db(history_end=TEST_DAY):
    start = time.time()
    db = duckdb.connect()
    db.execute('set threads=10')
    def run(q):
        db.execute(q)
    for table in ('UserInfo','SearchInfo','SearchStream','VisitStream','PhoneRequestsStream',
                  'AdsInfo','Category','Location'):
        run(f"CREATE VIEW {table} AS FROM '{DATA}/db/{table}.parquet'")
    # t in seconds. Day j runs from j midnight (exclusive) to j+1 midnight (inclusive).
    # Include any events at time 0 in the initial history.
    run(f"""
    CREATE MACRO sec(dt) AS date_diff('second',date '{ORIGIN}',dt)::INTEGER;
    CREATE MACRO getday(t) AS greatest((t-1)//{DAY},0)::TINYINT;
    CREATE MACRO lp(price) AS least(8,log10(1+coalesce(price,0)))::FLOAT;
    CREATE TEMP TABLE agents AS
      SELECT UserID::INTEGER u, UserAgentID::INTEGER agent, UserAgentOSID::INTEGER os,
          UserDeviceID::INTEGER device, UserAgentFamilyID::INTEGER family
      FROM UserInfo;
    CREATE TEMP TABLE locs AS
      SELECT LocationID::INTEGER loc, Level::INTEGER loc_level, RegionID::INTEGER region FROM Location;
    CREATE TEMP TABLE cats AS
      SELECT CategoryID::INTEGER cat, Level::INTEGER cat_level, ParentCategoryID::INTEGER parent FROM Category;
    CREATE TEMP TABLE ads AS
      SELECT AdID::INTEGER ad, CategoryID::INTEGER cat, LocationID::INTEGER loc,
             lp(Price) price, length(Title)::INTEGER title_len, IsContext::TINYINT ctx FROM AdsInfo;
    CREATE TEMP TABLE searches AS
      SELECT s.UserID::INTEGER u, s.SearchID::INTEGER id, sec(SearchDate) t,
        getday(sec(SearchDate)) d, IPID::INTEGER ip, IsUserLoggedOn::TINYINT login,
        LocationID::INTEGER loc, CategoryID::INTEGER cat,
        hash(coalesce(SearchQuery,'')) as q, coalesce(length(SearchQuery),0)::INTEGER as qlen,
        regexp_matches(coalesce(SearchQuery,''), '[0-9]')::TINYINT as digits
      FROM SearchInfo s
      WHERE UserID IS NOT NULL AND sec(SearchDate)<={DAY*history_end};
    CREATE TEMP TABLE results AS
      SELECT SearchID::INTEGER id, AdID::INTEGER ad, Position::TINYINT pos,
        ObjectType::TINYINT typ, HistCTR::FLOAT h, IsClick::TINYINT click
      FROM SearchStream WHERE sec(SearchDate)<={DAY*history_end} AND SearchID IS NOT NULL;
    CREATE TEMP TABLE org AS
      SELECT id, count(*)::TINYINT n,
             countif(typ=1)::TINYINT n1, countif(typ=2)::TINYINT n2, countif(typ=3)::TINYINT n3,
             avg(price) filter(typ=1)::FLOAT orgprice, avg(price) filter(typ=2)::FLOAT prmprice,
             avg(title_len) filter(typ=1)::FLOAT orgtitle
      FROM results left join ads using(ad) group by id;
    CREATE TEMP TABLE context AS
      SELECT s.u, r.*, s.t, s.d, s.ip, s.login, s.cat,s.loc,s.q,s.qlen,s.digits,
        a.price,a.title_len,a.cat as acat,
        row_number() over(partition by s.u,r.ad order by s.id,r.pos)::INTEGER as anum,
        s.t-lag(s.t) over(partition by s.u,r.ad order by s.id,r.pos) as adgap,
        row_number() over(partition by s.u,s.cat,s.q order by s.id,r.pos)::INTEGER as qnum,
        row_number() over(partition by s.u,s.cat order by s.id,r.pos)::INTEGER as cnum
      FROM results r join searches s using(id) left join ads a using(ad) WHERE typ=3;
    """)
    # Impressions in the top and lower positions. Simple prior for click opportunities:
    # history CTR, whether the page had other results, and diminishing returns on repeats.
    run("""
    CREATE TEMP TABLE cx AS
      SELECT id,
         sum(coalesce(click,0))::TINYINT as y,
         sum(if(pos=1,coalesce(click,0),0))::TINYINT ytop,
         max((click is null)::TINYINT) as missing,
         max(if(pos=1,ad,null))::INTEGER ad1, max(if(pos=7,ad,null))::INTEGER ad7,
         sum(h)::FLOAT hsum, max(h)::FLOAT hmax, avg(h)::FLOAT h,
         avg(price)::FLOAT price, avg(title_len)::FLOAT title,
         sum((cat=acat)::INTEGER)::TINYINT as match,
         sum((anum=1)::INTEGER)::TINYINT fresh,
         sum((adgap>7200 or adgap is null)::INTEGER)::TINYINT fresh2,
         sum(if(anum=1,h,0))::FLOAT freshh,
         sum(if(anum=1,click,0))::TINYINT as newclick,
         min(cnum)::INTEGER cnum,min(qnum)::INTEGER qnum,
         sum( (case when h<=0.000011 then 0.006 else least(h,0.04) end)**0.8 * 0.38
              * (case when anum=1 then 1.35 when anum<=3 then 0.87 else 0.55 end)
              * (case when n=5 then 1.55 when n=4 and pos=7 then 1.1
                    when n=3 and n1>0 and pos=1 then 1.05 when n=3 and pos=1 then 0.35
                    when n=2 and n3=1 then 1.6 else 0.08 end)
          )::FLOAT eh
      FROM context join org using(id) group by id;
    CREATE TEMP TABLE sr AS
      SELECT s.*, cats.* exclude(cat), locs.* exclude(loc), org.* exclude(id), cx.* exclude(id),
        t-lag(t) over w as gap, (s.cat<>lag(s.cat) over w)::TINYINT change,
        (s.q<>lag(s.q) over w)::TINYINT qchange,
        row_number() over w as seq
      FROM searches s left join cx using(id) left join org using(id)
      left join locs using(loc) left join cats using(cat)
      WINDOW w as (partition by u order by id);
    """)
    print('search tables', round(time.time()-start,1), flush=True)
    # Visits only observe non-contextual ads. Match the user to results previously
    # displayed to them to estimate interest in the organic (non-contextual) slots.
    run(f"""
    CREATE TEMP TABLE vv AS
      SELECT v.UserID::INTEGER u, sec(ViewDate) as t, getday(sec(ViewDate)) d,
         IPID::INTEGER ip,v.AdID::INTEGER ad,
         a.price, a.title_len, a.cat, a.loc,c.parent,l.region
      FROM VisitStream v left join ads a on v.AdID=a.ad left join cats c using(cat)
      left join locs l using(loc) WHERE v.UserID IS NOT NULL AND sec(ViewDate)<={DAY*history_end};
    CREATE TEMP TABLE vv1 AS
      SELECT v.*, r.typ, r.pos, v.t-r.ts as rdelay
      FROM vv v ASOF LEFT JOIN
        (select u,ad,t as ts,min(typ) typ,min(pos) pos from results join searches using(id)
           where typ<3 group by u,ad,t) r
      ON v.u=r.u AND v.ad=r.ad AND v.t>=r.ts;
    DROP TABLE vv;
    CREATE TEMP TABLE visits AS
      SELECT v.*, v.t-s.ts as delay,s.sc, s.sp,
        v.t-lag(v.t) over w as gap,
        (v.cat<>lag(v.cat) over w)::TINYINT change,
        row_number() over(partition by v.u,v.ad order by v.t)::INTEGER as anum
      FROM vv1 v ASOF LEFT JOIN
        (SELECT u, t as ts, arg_max(cat,id) sc, arg_max(parent,id) sp from sr group by u,t) s
      ON v.u=s.u AND v.t>=s.ts
      WINDOW w as (partition by v.u order by v.t,v.ad);
    DROP TABLE vv1;
    CREATE TEMP TABLE phones AS
      SELECT v.UserID::INTEGER u, sec(PhoneRequestDate) as t, getday(sec(PhoneRequestDate)) d,
         IPID::INTEGER ip, v.AdID::INTEGER ad, a.price, a.cat, a.loc
      FROM PhoneRequestsStream v left join ads a on v.AdID=a.ad
      WHERE v.UserID IS NOT NULL AND sec(PhoneRequestDate)<={DAY*history_end};
    """)
    print('visits and phone requests',round(time.time()-start,1),flush=True)
    return db


def event_frames(db):
    tables = {'agents':'u','sr':'u,id','visits':'u,t,ad,ip','phones':'u,t,ad,ip'}
    return {t: db.sql(f'select * from {t} order by {o}').pl() for t,o in tables.items()}


