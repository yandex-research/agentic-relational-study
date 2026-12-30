// Time-respecting statistics over the prefix of a user's merged event stream.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;

constexpr int day = 86400;
constexpr int inf = 10000000;
inline double div0(double a, double b, double missing=-1) { return b>0?a/b:missing; }
inline bool off(int t) {
    // Russian weekends/holidays: Apr 25-26, May 1-4 and May 9-11.
    int d = t/day;
    return d<=1 || (d>=6 && d<=9) || (d>=14 && d<=16) || (d%7<=1);
}
struct Event {
    int uid,t,type,id,ip,cat,loc,parent,region,x,y,z,w,b,c;
    // visit:  id ad, x log price*1000, y title length, z previous views by others, w ad age.
    // search: id query, x query len, y login, z results, w context ads, b clicks, c ctr.
    // phone:  id ad.
    int hour() const { return t%day/3600; }
    int date() const { return (t>0?t-1:0)/day; }
};
static_assert(sizeof(Event)==15*sizeof(int));
struct Row {
    float *out;
    string *header;
    int pos=0;
    const char *pref="";
    void add(const char *key,double v) {
        if(header){ *header+=pref; *header+=key; *header+=' '; }
        else out[pos]=v;
        ++pos;
    }
};
struct Moments {
    double n=0,s=0,ss=0,lo=1e20,hi=-1e20;
    void put(double x) {++n;s+=x; ss+=x*x; lo=min(lo,x);hi=max(hi,x);}
    double mean() const {return n?s/n:-1;}
    double sd() const {return n>1?sqrt(max(ss/n-mean()*mean(),0.)):-1;}
    double mx() const {return n?hi:-1;}
    double mn() const {return n?lo:-1;}
};
struct Freq {
    unordered_map<int,int> f;
    int total=0,best=-1,top=0,rep=0;
    double sq=0;
    int put(int id) {
        int a=++f[id]; total++; sq+=2*a-1;
        if(a>top) {top=a; best=id;}
        if(a==2) ++rep;
        return a;
    }
    int size() const {return (int)f.size();}
    int get(int k) const {auto p=f.find(k); return p==f.end()?0:p->second;}
    double share() const {return div0(top,total);}
    double eff() const {return div0(double(total)*total,sq);}
};
struct Block {
    int first=inf,last=-inf,n=0,s=0,p=0,v0=inf,v1=-inf,na=0,prev=0,novel=0,login=0;
    int startday=-1;
    int len() const {return max(last-first,0);}
    int span() const {return max(v1-v0,0);}
    void put(const Event &e, bool newblockad, bool newad) {
        first=min(e.t,first);last=e.t;
        if (e.type==0) {
            if(!n) startday=e.date();
            v0=min(e.t,v0);v1=e.t;++n;
            na+=newblockad;prev+=newblockad && !newad;novel+=newad;
        } else if (e.type==1) {s++; login+=e.y;} else p++;
    }
};

// Session/day size distribution. Include zero-visit blocks when measuring conversion from search.
void block_features(Row &r,const vector<Block> &blocks,int cut,int detail) {
    int n=0,zero=0,n1=0,n2=0,n4=0,n10=0,ns=0,nos=0,s1=0,s2=0,old=0,nph=0,multi=0,
        nc=0,tot_v=0,tot_s=0,tot_a=0,offn=0,one_off=0,ndup=0,
        last4=0, recent=0, nno=0, conv=0;
    double inv=0,ew=0,ewa=0,ew1=0;
    int last_one=-inf,last_mult=-inf,first=-1,prev_day=-1,last=-inf;
    Moments la,lv,lt,ls,secs,gaps,span,sw,logsearch,logorg;
    Block last_b,pen_b,first_b;
    vector<int> ads;
    for(auto &b: blocks) {
        if(!b.n) {++zero;continue;}
        if(n==0){first_b=b;first=b.v0;}
        if(n) gaps.put(b.v0-last);
        pen_b=last_b; last_b=b;last=b.v1;
        n++;tot_v+=b.n;tot_s+=b.s;tot_a+=b.na;
        n1+=b.na==1;n2+=b.na<=2;n4+=b.na>4;n10+=b.na>10;
        nph+=b.p>0;nc+=b.n==1;old+=b.novel==0;ndup+=b.n>b.na;
        if(b.na==1) last_one=b.v1; else last_mult=b.v1;
        if(b.s>0){ns++;s1+=b.na==1;logsearch.put(log(b.na));}
        else {nos++;s2+=b.na==1;logorg.put(log(b.na));}
        if(off(b.v0)){offn++;one_off+=b.na==1;}
        inv+=1./b.na;
        lv.put(log(b.n));la.put(log(b.na));ls.put(log(1+b.s));
        lt.put(log(1+b.len()));span.put(log(1+b.span()));
        secs.put(b.len()); if(b.n>1) sw.put(log(1.+double(b.span())/(b.n-1)));
        ads.push_back(b.na);
        double w=exp2(-(cut-b.v1)/(day*3.));ew+=w;ewa+=w*log(b.na);ew1+=w*(b.na==1);
        if(n>1 && b.startday==prev_day) multi++;
        prev_day=b.startday;
        if(b.v1>cut-4*day){last4+=b.na==1;recent++;}
        if(b.s==0 && b.novel==0) ++nno;
        if(b.s>0 && b.novel>0) ++conv;
    }
    int med=-1;
    if(n){nth_element(ads.begin(),ads.begin()+n/2,ads.end());med=ads[n/2];}
    r.add("count",n);r.add("all",blocks.size());r.add("zero",zero);
    r.add("mean",div0(tot_a,n));r.add("avgviews",div0(tot_v,n));r.add("meanS",div0(tot_s,n));
    r.add("log",la.mean()); r.add("logV",lv.mean());r.add("logS",ls.mean());
    r.add("med",med);r.add("sd",la.sd());r.add("min",la.mn());r.add("max",la.mx());
    r.add("one",n1);r.add("pos",n-n1);r.add("fone",div0(n1,n));
    r.add("smooth1",(n1+.65)/(n+3.));r.add("finv",div0(inv,n));
    r.add("sloginv",(inv+1.15)/(n+3.));r.add("few",div0(n2,n));r.add("many",div0(n4,n));
    r.add("search",ns);r.add("fsearch",div0(ns,n));r.add("fphone",div0(nph,n));
    r.add("empty",div0(zero,blocks.size()));r.add("frepeat",div0(old,n));
    r.add("span",span.mean());r.add("length",lt.mean());r.add("seconds",secs.s);
    r.add("one_last",last_one>=0?cut-last_one:inf); r.add("pos_last",last_mult>=0?cut-last_mult:inf);
    r.add("last_n",last_b.n); r.add("last_s",last_b.s);r.add("last_a",last_b.na);r.add("last_p",last_b.p);
    r.add("last_len",last_b.len());r.add("last_span",last_b.span());r.add("last_old",div0(last_b.prev,last_b.na));
    if(detail>0) {
        r.add("smooth",(la.s+4.5)/(n+3.));r.add("Vsd",lv.sd());r.add("Ssd",ls.sd());
        r.add("big",n10);r.add("fbig",div0(n10,n));r.add("cnt_1view",nc);r.add("f1view",div0(nc,n));
        r.add("fdup",div0(ndup,n));r.add("dupratio",div0(tot_a,tot_v));
        r.add("f1s",div0(s1,ns));r.add("f1o",div0(s2,nos));r.add("logsearch",logsearch.mean());
        r.add("logorg",logorg.mean());r.add("slen",sw.mean());r.add("slenstd",sw.sd());
        r.add("no_search",nos);r.add("no_s1",s2);r.add("fsm",div0(ns-s1,n));r.add("fzero",div0(nno,n));
        r.add("fconv",div0(conv,blocks.size()));r.add("fso",div0(s1,n));r.add("fno",div0(s2,n));
        r.add("off",offn);r.add("foff",div0(offn,n));r.add("foff1",div0(one_off,offn));
        r.add("gapmean",gaps.mean());r.add("gapstd",gaps.sd());r.add("gapmax",gaps.mx());
        r.add("ageavg",div0(cut-first,n));r.add("spanavg",div0(last-first,n-1));
        r.add("lastgap",div0(cut-last,gaps.mean()));r.add("lastgapmax",div0(cut-last,gaps.mx()));
        r.add("recent_count",recent);r.add("recent1",div0(last4,recent));
        r.add("wone",div0(ew1,ew));r.add("wlog",div0(ewa,ew));r.add("weight",ew);
        r.add("first_n",first_b.n);r.add("first_a",first_b.na);r.add("first_s",first_b.s);
        r.add("pen_a",pen_b.na);r.add("pen_s",pen_b.s);r.add("gap_last",n>=2?last_b.v0-pen_b.v1:-1);
        r.add("last_novel",last_b.novel);r.add("last_speed",div0(last_b.span(),last_b.n-1));
        r.add("last_login",last_b.login);r.add("last_fresh",div0(last_b.novel,last_b.na));
        r.add("last_end",blocks.empty()?-1:blocks.back().n);
        r.add("last_rel",div0(n*last_b.na,tot_a));r.add("multiday",div0(multi,n));
        r.add("delta",la.mean()-div0(ewa,ew));
    }
}

void sessions(Row &r,const Event *start,const Event *end,int cut,int gap,int detail) {
    vector<Block> bs;
    unordered_map<int,int> seen;
    int prev=-inf;
    for(auto e=start;e!=end;++e){
        if(bs.empty() || (gap>0 ? (e->t-prev>gap) : (e->date()!=prev))) bs.emplace_back();
        prev=gap>0?e->t:e->date();
        int last=0;
        if(e->type==0){int &a=seen[e->id];last=a;a=(int)bs.size();}
        bs.back().put(*e,last!=(int)bs.size(),!last);
    }
    block_features(r,bs,cut,detail);
}

void freq_features(Row &r,const Freq &f) {
    r.add("uniq",f.size()); r.add("share",f.share());r.add("effective",f.eff());
    r.add("top",f.top);r.add("rpt",f.rep);r.add("frpt",div0(f.rep,f.size()));
    r.add("ratio",div0(f.size(),f.total));r.add("mode",f.best);
}

void totals(Row &r,const Event *start,const Event *end,int cut,int detail) {
    Freq a,cat,par,loc,region,sc,sl,sq,hourf,ph;
    Moments gap,lgap,mgap,sgap,pgap,pr,tl,pop,age,hr,ctr,results,ctx,qlen;
    int v=0,s=0,p=0,d=0,ds=0,dp=0,logged=0,query=0,clk=0,offn=0;
    int lv=-inf,ls=-inf,lp=-inf,fv=-1,fs=-1,fp=-1,ld=-inf,prev_id=-1,prev_cat=-1,prev_par=-1;
    int nofind=0,aftersearch=0,recentsearch=0,afterphone=0,recentphone=0;
    int reps=0,cc=0,cp=0,cs=0,cv=0,cd=0,ncat=0,prevs=-1,sp=0,phv=0,repsame=0;
    int priced=0,popular=0,last_reg=-1,last_loc=-1,night=0;
    array<int,7> ng{};
    double st=0,lt=0,we=0,ws=0;
    vector<int> gaps;
    unordered_map<int,int> lastview;
    int prev_day=-1,prev_s_day=-1,prev_p_day=-1, before_s=0, multiday=0, unique_prev=0;
    int nfirst=0,recent_same=0;
    double sumsin=0,sumcos=0;
    for (auto e=start;e!=end;++e) {
        int t=e->t;
        if(e->type==0) {
            int num=a.put(e->id);
            if(num==1) {ld=t;}
            if(v==0) fv=t;
            else {
                int g=t-lv;
                gap.put(g);lgap.put(log(1+g));gaps.push_back(g);
                ng[0]+=g<=5;ng[1]+=g<=20;ng[2]+=g<=60;ng[3]+=g<=180;
                ng[4]+=g<=900;ng[5]+=g<=3600;ng[6]+=g<=14400;
                if(g<=1800){mgap.put(log(1+g));st+=g;}
                lt+=min(g,300);
                reps+=prev_id==e->id;
                repsame+=g<=900 && prev_id==e->id;
                cc+=prev_cat==e->cat;cp+=prev_par==e->parent;
                if(prev_id!=e->id) pgap.put(log(1+g));
                if(prev_cat!=e->cat && g<=1800) ++ncat;
            }
            if(prev_day!=e->date()) {d++;prev_day=e->date();nfirst+=num>1;}
            if(detail) {
                if(num>1) {int diff=t-lastview[e->id];multiday+=diff>3600*6;recent_same+=diff<=600;}
                lastview[e->id]=t;
            }
            int h=e->hour(); ++v;
            aftersearch+=ls>lv; recentsearch+=t-ls<1200; nofind+=t-ls>3600;
            afterphone+=lp>lv; recentphone+=t-lp<1200;before_s+=s==0;
            if(t-ls<=600 && sc.get(e->cat)>0) cs++;
            if(num==1 && t-ls>1200) unique_prev++;
            if(detail) {
                cat.put(e->cat);par.put(e->parent);loc.put(e->loc);region.put(e->region);
                pr.put(e->x*.001);tl.put(e->y);pop.put(log(1.+e->z));age.put(log(1.+e->w));
                hr.put(h);hourf.put(h); night+=h<6||h>=20;
                priced+=e->x>0;popular+=e->z>0;
                offn+=off(t);sumsin+=sin(6.2831853*h/24);sumcos+=cos(6.2831853*h/24);
                we+=exp2(-(cut-t)/(day*2.));
            }
            lv=t;prev_id=e->id;prev_cat=e->cat;prev_par=e->parent;last_reg=e->region;last_loc=e->loc;
        } else if(e->type==1) {
            if(!s) fs=t;
            if(prev_s_day!=e->date()) {ds++;prev_s_day=e->date();}
            s++; logged+=e->y;clk+=e->b;query+=e->x>=0;
            if(detail) {
                if(e->x>=0){sq.put(e->id);qlen.put(e->x);}
                sc.put(e->cat);sl.put(e->loc);ctr.put(e->c);results.put(e->z);ctx.put(e->w);
                if(ls>=0)sgap.put(log(1.+t-ls));
                cv+=t-lv<600;sp+=ls>lv;cd+=prevs==e->cat;
                ws+=exp2(-(cut-t)/(day*2.));
            }
            ls=t;prevs=e->cat;
        } else {
            if(!p)fp=t;
            if(prev_p_day!=e->date()){dp++;prev_p_day=e->date();}
            p++;ph.put(e->id);phv+=e->id==prev_id;lp=t;
        }
    }
    int k=a.size();
    r.add("v",v);r.add("s",s);r.add("p",p);r.add("a",k);r.add("d",d);
    r.add("sd",ds);r.add("pd",dp);
    r.add("dmean",div0(k,d));r.add("daymean",div0(v,d));r.add("avgs",div0(s,ds));
    r.add("s_v",div0(s,v));r.add("p_v",div0(p,v));r.add("s_a",div0(s,k));r.add("p_a",div0(p,k));
    r.add("sfrac",div0(s,v+s));r.add("aratio",div0(k,v));r.add("logins",logged);
    r.add("seq",v-ng[4]);r.add("sessions",v-ng[5]);r.add("seqmean",div0(k,v-ng[4]));
    r.add("fshort",div0(ng[2],v));r.add("fclose",div0(ng[4],v));
    r.add("fast",ng[2]); r.add("short",ng[4]);r.add("dur",lt);r.add("avgdur",div0(lt,v));
    r.add("aftersearch",div0(recentsearch,v)); r.add("repeat",div0(reps,v));
    r.add("loggap",lgap.mean());r.add("logdiffgap",pgap.mean());r.add("logingap",mgap.mean());
    r.add("rv",lv<0?inf:cut-lv);r.add("rs",ls<0?inf:cut-ls);r.add("rp",lp<0?inf:cut-lp);
    if(!detail) return;
    r.add("fv",fv<0?inf:cut-fv);r.add("fs",fs<0?inf:cut-fs);r.add("fp",fp<0?inf:cut-fp);
    r.add("ra",ld<0?inf:cut-ld);r.add("rlast",cut-(start==end?cut-inf:(end-1)->t));
    r.add("ra_v",v?lv-ld:-1);r.add("rs_v",s&&v?lv-ls:-inf);r.add("rp_v",p&&v?lv-lp:-inf);
    r.add("last_type",start==end?-1:(end-1)->type);
    r.add("first_type",start==end?-1:start->type);
    r.add("span",v?lv-fv:-1);r.add("sspan",s?ls-fs:-1);
    r.add("frv",div0(cut-lv,cut-fv));r.add("frs",div0(cut-ls,cut-fs));
    r.add("spanrate",div0(v,lv-fv));r.add("rate",div0(v,cut-fv+day));
    r.add("fracdays",div0(d,cut/day));r.add("av_days",div0(d*double(day),cut-fv+day));
    r.add("v_r",div0(v,cut-lv+day));r.add("a_r",div0(k,cut-lv+day));
    r.add("days_r",div0(d,cut-lv+day));r.add("days_sp",div0((d-1)*double(day),lv-fv+day));
    r.add("rec_freq",div0((cut-lv)*double(d),cut-fv+day));r.add("stale",div0(cut-lv,gap.mx()));
    r.add("loose",v-ng[6]);r.add("tight",v-ng[3]);r.add("aseq",div0(v,v-ng[4]));
    r.add("smseq",(k+6.)/(v-ng[4]+1.));r.add("sessk",div0(k,v-ng[5]));
    r.add("seqday",div0(v-ng[4],d));r.add("sseq",div0(s,v-ng[4]));r.add("pseq",div0(p,v-ng[4]));
    r.add("sd_d",div0(ds,d));r.add("pd_d",div0(dp,d));r.add("s_d",div0(s,d));r.add("p_d",div0(p,d));
    r.add("p_s",div0(p,s));r.add("d_s",div0(v,ds));r.add("psmooth",(p+.5)/(v+10.));r.add("ssmooth",(s+2.)/(v+6.));
    r.add("time_s",div0(st,s));r.add("dur_d",div0(lt,d));r.add("time_d",div0(st,d));
    r.add("time_v",div0(st,v));r.add("time",st);r.add("time_sess",div0(st,v-ng[4]));
    r.add("dur_sess",div0(lt,v-ng[4]));r.add("dur_a",div0(lt,k));
    r.add("gapmax",gap.mx());r.add("gapmin",gap.mn());r.add("gapmean",gap.mean());r.add("gapstd",lgap.sd());
    r.add("ingapsd",mgap.sd());r.add("gapsd",gap.sd());r.add("lastgap",gaps.empty()?-1:gaps.back());
    auto quantile=[&](double q){int i=int(q*gaps.size());if(gaps.empty())return -1;
        nth_element(gaps.begin(),gaps.begin()+i,gaps.end());return gaps[i];};
    r.add("gapmed",quantile(.5));r.add("gap25",quantile(.25));r.add("gap75",quantile(.75));
    r.add("gap5",div0(ng[0],v-1));r.add("gap20",div0(ng[1],v-1));r.add("gap60",div0(ng[2],v-1));
    r.add("gap180",div0(ng[3],v-1));r.add("gap900",div0(ng[4],v-1));r.add("gap3600",div0(ng[5],v-1));
    r.add("gap14400",div0(ng[6],v-1));r.add("f1min",div0(ng[2],ng[4]));r.add("f20",div0(ng[1],ng[4]));
    r.add("newbefore",unique_prev);r.add("fnewbefore",div0(unique_prev,k));
    r.add("fnofind",div0(nofind,v));r.add("befs",before_s);r.add("fbefs",div0(before_s,v));
    r.add("afs",aftersearch);r.add("fafs",div0(aftersearch,v));r.add("fasp",div0(recentphone,v));
    r.add("fasp2",div0(afterphone,v));r.add("fscat",div0(cs,v));r.add("afsv",recentsearch);
    r.add("norganic",v-recentsearch);r.add("afr",div0(cv,s));r.add("chain",div0(sp,s));
    r.add("nphone",ph.size());r.add("phone_m",ph.share());r.add("fphv",div0(phv,p));
    r.add("nquery",query);r.add("query",div0(query,s));r.add("uq",sq.size());r.add("fracq",div0(sq.size(),s));
    r.add("qlen",qlen.mean());r.add("ctr",ctr.mean());r.add("nclick",clk);r.add("fclick",div0(clk,s));
    r.add("nresult",results.mean());r.add("ctx",ctx.mean());r.add("flogin",div0(logged,s));
    r.add("s_gap",sgap.mean());r.add("s_std",sgap.sd());r.add("s_max",sgap.mx());
    r.add("s_uniq",sc.size());r.add("s_fcat",div0(sc.size(),s));r.add("s_top",sc.share());r.add("s_best",sc.best);
    r.add("s_frep",div0(cd,s));r.add("sl",sl.size());r.add("slshare",sl.share());
    r.add("s_overlap",div0(cat.get(sc.best),v));r.add("s_overlap2",div0(sc.get(cat.best),s));
    r.add("mcat_s",v&&s?int(cat.best==sc.best):-1);r.add("mloc_s",v&&s?int(loc.best==sl.best):-1);
    r.add("a_top",a.top);r.add("a_share",a.share());r.add("a_eff",a.eff());
    r.add("a_rep",a.rep);r.add("a_frep",div0(a.rep,k));r.add("a_dif",v-k);r.add("a_mean",div0(v,k));
    r.add("a_old",multiday);r.add("a_fold",div0(multiday,v));r.add("a_recent",div0(recent_same,v));
    r.add("a_lastcount",a.get(prev_id));r.add("a_firsts",nfirst);r.add("a_firstf",div0(nfirst,d));
    r.add("a_frepseq",div0(repsame,ng[4]));r.add("a_frepv",div0(reps,v-k));
    r.add("c_seq",div0(cc,v-1));r.add("c_seqpar",div0(cp,v-1));r.add("c_switch",div0(ncat,ng[4]));
    r.add("c_last",prev_cat);r.add("par_last",prev_par);r.add("c_lastshare",div0(cat.get(prev_cat),v));
    r.add("reg_last",last_reg);r.add("loc_last",last_loc);
    r.add("c_k",div0(cat.size(),k));r.add("l_k",div0(loc.size(),k));r.add("reg_k",div0(region.size(),k));
    r.add("w_v",we);r.add("w_s",ws);r.add("fwv",div0(we,v));r.add("fws",div0(ws,s));
    r.add("val",pr.mean());r.add("valsd",pr.sd());r.add("val0",div0(v-priced,v));
    r.add("title",tl.mean());r.add("titlesd",tl.sd());r.add("pop",pop.mean());r.add("popmx",pop.mx());
    r.add("popular",popular);r.add("popularf",div0(popular,v));r.add("age",age.mean());
    r.add("hrn",hourf.size());r.add("hre",hourf.eff());r.add("hr",hr.mean());r.add("hrsd",hr.sd());
    r.add("hrtop",hourf.best);r.add("hrshare",hourf.share());r.add("lasthr",lv>=0?lv%day/3600:-1);
    r.add("night",div0(night,v));r.add("off",div0(offn,v));r.add("offn",offn);r.add("work",v-offn);
    r.add("sine",div0(sumsin,v));r.add("cosine",div0(sumcos,v));r.add("hrspread",div0(hypot(sumcos,sumsin),v));
    r.pref="cat_";freq_features(r,cat);r.pref="par_";freq_features(r,par);
    r.pref="loc_";freq_features(r,loc);r.pref="reg_";freq_features(r,region);
}
void profile(Row &r,const Event *start,const Event *end,int cut) {
    r.pref="";totals(r,start,end,cut,1);
    r.pref="d_";sessions(r,start,end,cut,0,1);
    r.pref="m_";sessions(r,start,end,cut,1200,1);
    r.pref="h_";sessions(r,start,end,cut,7200,0);
    r.pref="b_";sessions(r,start,end,cut,180,0);
    auto since=[&](int seconds) {return upper_bound(start,end,cut-seconds,[](int t,const Event &e){return t<e.t;});};
    r.pref="w1_";totals(r,since(day),end,cut,0);
    r.pref="w2_";totals(r,since(2*day),end,cut,0);
    r.pref="w4_";totals(r,since(4*day),end,cut,0);
    r.pref="w7_";totals(r,since(7*day),end,cut,0);
    r.pref="old_";totals(r,start,since(4*day),cut,0);
    r.pref="recent_";sessions(r,since(4*day),end,cut,1200,0);
}
extern "C" int names(char *out,int n) {
    string header;Row row{nullptr,&header}; Event dummy{};
    profile(row,&dummy,&dummy,0);
    if(header.size()+1>=(size_t)n) return -1;
    strcpy(out,header.c_str());return row.pos;
}
extern "C" void features(const Event *events, const int *offsets,int n,int cut,int history,float *dest,int stride) {
    #pragma omp parallel for schedule(dynamic,128) num_threads(10)
    for(int u=0;u<n;u++){
        const Event *start=events+offsets[u], *end=events+offsets[u+1];
        end=upper_bound(start,end,cut,[](int t,const Event &e){return t<e.t;});
        if(history>0) start=upper_bound(start,end,cut-history,[](int t,const Event &e){return t<e.t;});
        Row row{dest+(long)u*stride,nullptr};
        profile(row,start,end,cut);
        assert(row.pos==stride);
    }
}

// Calendar summaries only need counts and capped gaps, not full profiles.
struct Past {
    unordered_map<int,int> ads;
    unordered_set<int> categories;
    int last=-inf,lastv=-inf,lasts=-inf;
};
void daily(Row &r,const Event *start,const Event *end,int cut,Past &past){
    int v=0,s=0,novel=0,unique_ads=0,duration=0,last=-1;
    for(auto e=start;e!=end;++e){
        if(e->type==0){
            v++;
            if(last>=0)duration+=min(e->t-last,300);
            last=e->t;
            int &when=past.ads[e->id];
            // Count all views of ads not seen before this day.
            if(when==0 || when==-cut)novel++;
            if(when!=cut && when!=-cut){
                ++unique_ads;
                when = when==0 ? -cut : cut;
            }
        }else if(e->type==1)++s;
    }
    r.add("day_v",v); r.add("day_s",s); r.add("day_a",unique_ads);
    r.add("new",novel); r.add("day_dur",duration);
}
extern "C" int daily_names(char *out,int n){
    string header;Row row{nullptr,&header}; Event dummy{};Past past;
    daily(row,&dummy,&dummy,day,past);
    if(header.size()+1>=(size_t)n)return -1;
    strcpy(out,header.c_str());return row.pos;
}
extern "C" void daily_features(const Event *events,const int *offsets,int n,int nd,float *dest,int stride){
    #pragma omp parallel for schedule(dynamic,128) num_threads(10)
    for(int u=0;u<n;u++){
        const Event *start=events+offsets[u], *stop=events+offsets[u+1];
        Past past;
        for(int d=0;d<nd;++d){
            const Event *end=start;
            while(end!=stop && end->t<=(d+1)*day)++end;
            Row row{dest+((long)u*nd+d)*stride,nullptr};
            daily(row,start,end,(d+1)*day,past);
            assert(row.pos==stride);
            start=end;
        }
    }
}

// A behavioral token describing one session (split again at date boundaries).
void token(Row &r,const Event *start,const Event *end,Past &past){
    Freq a,cat,reg,loc,par,sc,q;
    int v=0,s=0,p=0,login=0,click=0,query=0,old=0,recentold=0,oldcat=0,
        nosearch=0,s_after=0,beforev=0,s_one=0,s_many=0,v_aftersearch=0,v_organic=0,
        repeat=0,blocked=0;
    int fv=-inf,fs=-inf,lv=-inf,ls=-inf,lastad=-1,pos1=-inf,pos2=-inf;
    int ftype=start->type, ltype=(end-1)->type;
    double idle=0.;
    Moments price,title,pop,age,ctr,shown,qlen,gap,gb,vs,sv,within;
    int fast=0,slow=0,last_n=0,phones=0,firstold=0,lastold=0;
    for(auto e=start;e!=end;++e){
        if(e->type==0){
            v++;
            if(lv>=0){int dt=e->t-lv;gap.put(log(1.+dt));fast+=dt<=20;slow+=dt>120;idle+=min(dt,300);}
            if(fv<0)fv=e->t;
            int k=a.put(e->id);cat.put(e->cat);par.put(e->parent);reg.put(e->region);loc.put(e->loc);
            lastold=0;
            auto f=past.ads.find(e->id);
            if(f!=past.ads.end()) {old++;lastold=1;recentold+=e->t-f->second<=day;}
            if(v==1)firstold=lastold;
            if(k==1&&a.size()==1)pos1=e->t;
            if(k==1&&a.size()==2)pos2=e->t;
            if(k==1&&ls<0) v_organic++;
            oldcat+=past.categories.count(e->cat);
            price.put(e->x*.001);title.put(e->y);pop.put(log(1.+e->z));age.put(log(1.+e->w));
            if(ls>=0){vs.put(log(1.+e->t-ls)); if(ls>=lv) v_aftersearch++;}
            if(ls<0){nosearch++;}
            repeat+=lastad==e->id;
            last_n++; lv=e->t;lastad=e->id;
        }else if(e->type==1){
            s++;sc.put(e->cat);login+=e->y;click+=e->b;ctr.put(e->c);shown.put(e->z);
            if(e->x>=0){q.put(e->id);query++;qlen.put(e->x);}
            if(fs<0)fs=e->t;
            if(lv>=0){sv.put(log(1.+e->t-lv));if(lv>=ls)s_after++;}
            if(v==0)beforev++;
            if(a.size()==1)s_one++;
            if(a.size()>1)s_many++;
            within.put(last_n);blocked+=last_n==0;last_n=0;
            ls=e->t;
        }else {p++;phones+=e->id==lastad;}
    }
    int t=start->t; int last=(end-1)->t;
    r.add("start",t);r.add("end",last);
    r.add("gap",past.last>=0?t-past.last:-1);r.add("gap_v",past.lastv>=0?t-past.lastv:-1);
    r.add("gap_s",past.lasts>=0?t-past.lasts:-1);
    r.add("first",past.last<0);r.add("off",off(t));r.add("hour",start->hour());
    r.add("night",start->hour()>=19||start->hour()<6);
    r.add("duration",last-t);r.add("v",v);r.add("a",a.size());r.add("s",s);r.add("p",p);
    r.add("single",a.size()==1);r.add("single_v",v==1);r.add("many",a.size()>4);
    r.add("big",a.size()>14);r.add("active",v>0);r.add("anys",s>0);r.add("anyp",p>0);
    r.add("novisits",!v);r.add("visit_only",v>0&&s==0);r.add("single_org",!s&&a.size()==1);
    r.add("single_search",s&&a.size()==1);r.add("start_v",ftype==0);r.add("end_v",ltype==0);
    r.add("start_s",ftype==1);r.add("end_s",ltype==1);
    r.add("vspan",lv-fv);r.add("sspan",ls-fs);r.add("tail",lv>=0?last-lv:-1);
    r.add("first_to_2",pos2>=0?pos2-pos1:-1);r.add("tail_one",pos2>=0?pos2-pos1:(fv>=0?last-fv:-1));
    r.add("first_view",fv>=0?fv-t:-1);r.add("first_search",fs>=0?fs-t:-1);
    r.add("fast",fast);r.add("slow",slow);r.add("dur",idle);r.add("pace",div0(idle,v,0));
    r.add("gapmean",gap.mean());r.add("gapmax",gap.mx());r.add("gapmin",gap.mn());r.add("gapsd",gap.sd());
    r.add("fast_v",div0(fast,v,0));r.add("slow_v",div0(slow,v,0));r.add("reps",repeat);
    r.add("a_frac",div0(a.size(),v,0));r.add("a_eff",a.eff());r.add("a_share",a.share());
    r.add("s_frac",div0(s,s+v,0));r.add("s_v",div0(s,v,0));r.add("v_s",div0(v,s,0));
    r.add("old",old);r.add("old_fr",div0(old,v,0));r.add("old_recent",recentold);r.add("old_all",old==v&&v>0);
    r.add("firstold",firstold);r.add("lastold",lastold);r.add("new",v-old);
    r.add("oldcat",div0(oldcat,v,0));r.add("cat_n",cat.size());r.add("cat_fr",cat.share());r.add("cat",cat.best);
    r.add("cat_parent",par.best);r.add("reg_n",reg.size());r.add("loc_n",loc.size());r.add("loc_fr",loc.share());
    r.add("val",price.mean());r.add("valsd",price.sd());r.add("title",title.mean());r.add("age",age.mean());r.add("pop",pop.mean());
    r.add("logged",login>0);r.add("click",click);r.add("query",query);r.add("q_n",q.size());
    r.add("q_f",div0(query,s,0));r.add("q_len",qlen.mean());r.add("sc_n",sc.size());r.add("same",s>0&&sc.best==cat.best);
    r.add("ctr",ctr.mean());r.add("shown",shown.mean());
    r.add("s_after",s_after);r.add("s_before",beforev);r.add("s_one",s_one);r.add("s_many",s_many);r.add("s_1",s_one>0);
    r.add("s_0",beforev>0);r.add("s_2",s_many>0);r.add("s_1f",div0(s_one,s,0));r.add("s_2f",div0(s_many,s,0));
    r.add("v_after",v_aftersearch);r.add("v_before",nosearch);r.add("v_or",v_organic);r.add("v_before_f",div0(nosearch,v,0));
    r.add("v_tail",last_n);r.add("v_s_avg",within.mean());r.add("v_s_max",within.mx());r.add("s_empty",div0(blocked,s,0));
    r.add("vs",vs.mean());r.add("sv",sv.mean());r.add("phone",phones);
    if(v){past.lastv=lv;}
    if(s){past.lasts=ls;}
    for(auto e=start;e!=end;++e)if(e->type==0){past.ads[e->id]=e->t;past.categories.insert(e->cat);}
    past.last=last;
}
extern "C" int token_names(char *out,int n){
    string header;Row row{nullptr,&header}; Event dummy{};Past past;
    token(row,&dummy,&dummy+1,past);
    if(header.size()+1>=(size_t)n)return -1;
    strcpy(out,header.c_str());return row.pos;
}
extern "C" void token_features(const Event *events,const int *,int n,const int *indptr,const int *bounds,float *dest,int stride){
    #pragma omp parallel for schedule(dynamic,128) num_threads(10)
    for(int u=0;u<n;u++){
        Past past;
        for(int i=indptr[u];i<indptr[u+1];i++){
            Row row{dest+(long)i*stride,nullptr};
            token(row,events+bounds[i],events+bounds[i+1],past);
            assert(row.pos==stride);
        }
    }
}
