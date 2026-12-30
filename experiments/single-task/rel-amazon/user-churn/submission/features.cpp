// Rolling features at a database snapshot. Input is sorted by user and date.
#include "tables.h"
#include <vector>
#include <array>
#include <string>
#include <algorithm>
#include <cmath>
#include <sstream>
#include <iostream>
#include <cstdio>
#include <cassert>
using namespace std;
using I=int;
using F=float;

struct UserHist {
    int a=0, b=0, days=0, nd91=0, nr91=0;
    int age=0, rec=0, minpid=1000000;
    float batches=0, span=0, logn=0, logd=0;
    int n() const { return b-a; }
};

struct Group {
    int n=0, n91=0, n365=0, v=0, stars=0, maxu=0;
    int early=100000, late=0, nbatch=0;
    int next=0, elig=0, novels=0, debut=0;
    double rate=0, wl=0, ucount=0, udays=0, uact=0, ubatch=0, ucode=0, tenure=0;
    void add(const Review& r, int dt, const UserHist& h, bool ret, bool batch, bool fic) {
        n++; n91+=dt<91; n365+=dt<365; v+=r.ver; stars+=r.star;
        maxu=max(maxu,int(r.uid)); early=min(early,int(r.day)); late=max(late,int(r.day));
        nbatch+=batch; novels+=fic; debut+=(dt==h.age);
        if (dt>=91) { elig++; next+=ret; }
        rate+=r.rating; wl+=log1pf(r.words);
        ucount+=h.logn; udays+=h.logd; uact+=h.nd91>0; ubatch+=h.batches; ucode+=r.uid; tenure+=h.age;
    }
};

struct Snapshot {
    const Product* p;
    const Customer* u;
    const Review* r;
    int np,nu,nr,t;
    vector<UserHist> user;
    vector<Group> item, author, day, firstname;
    vector<float> volume;
    Snapshot(const Product* p_,const Customer* u_,const Review* r_,int np_,int nu_,int nr_,int t_,const int* idx):
        p(p_),u(u_),r(r_),np(np_),nu(nu_),nr(nr_),t(t_),user(nu),item(np),author(np),day(t+1),firstname(nu),volume(t+1) {
        for(int i=0;i<nu;i++) {
            auto &h=user[i]; h.a=idx[i]; int j=h.a;
            while(j<idx[i+1] && r[j].day<=t) {
                int d=r[j].day;
                if(j==h.a || r[j-1].day!=d) { h.days++; h.nd91+=t-d<91; }
                h.nr91+=t-d<91;
                h.minpid=min(h.minpid,int(r[j].pid));
                j++;
            }
            h.b=j;
            if(j==h.a) continue;
            h.age=t-r[h.a].day; h.rec=t-r[j-1].day;
            h.batches=float(h.days)/h.n(); h.span=h.age-h.rec;
            h.logn=log1pf(h.n()); h.logd=log1pf(h.days);
            for(int k=h.a, l=h.a;k<h.b;k++) {
                const auto &ev=r[k];
                while(l<h.b && r[l].day<=ev.day) l++;
                bool ret=(l<h.b && r[l].day-ev.day<=91);
                bool batch=(l-k>1 || (k>h.a && ev.day==r[k-1].day));
                const auto &q=p[(int)ev.pid];
                int dt=t-ev.day;
                item[(int)ev.pid].add(ev,dt,h,ret,batch,q.fic);
                author[(int)q.brand].add(ev,dt,h,ret,batch,q.fic);
                day[(int)ev.day].add(ev,dt,h,ret,batch,q.fic);
                firstname[(int)u[i].nameid].add(ev,dt,h,ret,batch,q.fic);
            }
        }
        for(int x=0;x<=t;x++) {
            float tot=0; for(int z=max(0,x-28);z<x;z++) tot+=day[z].n;
            volume[x]=day[x].n/(1+tot/28);
        }
    }
};

struct Stat {
    double s=0,q=0;
    float lo=1e20f,hi=-1e20f;
    int n=0;
    void push(float f){ s+=f; q+=f*f; lo=min(lo,f); hi=max(hi,f); n++; }
    float mean() const { return n?s/n:-1.f; }
    float sd() const { return n?sqrt(max(0.,q/n-(s/n)*(s/n))):-1.f; }
    float minimum() const {return n?lo:-1.f;}
    float maximum() const {return n?hi:-1.f;}
};

// Pools over full history, trailing quarter, and most recent day.
struct Pool {
    Stat all,quarter,last;
    void push(float f,int dt,int rec) {
        all.push(f); if(dt<91) quarter.push(f); if(dt==rec) last.push(f);
    }
};

template<bool names>
struct Row {
    vector<string>* columns;
    float* dest;
    int k=0;
    void add(const char *name,float val) {
        if constexpr(names) columns->emplace_back(name);
        else dest[k]=val;
        k++;
    }
    void sub(const char *base,const char *suffix,float val) {
        if constexpr(names) columns->push_back(string(base)+suffix);
        else dest[k]=val;
        k++;
    }
    void show(const char *name,const Pool& p,int opt) {
        sub(name,"_m",p.all.mean());
        if(opt&1) sub(name,"_q",p.quarter.mean());
        if(opt&2) sub(name,"_l",p.last.mean());
        if(opt&4) sub(name,"_sd",p.all.sd());
        if(opt&8) sub(name,"_min",p.all.minimum());
        if(opt&16) sub(name,"_max",p.all.maximum());
        if(opt&32) sub(name,"_qs",p.quarter.sd());
        if(opt&64) sub(name,"_trend",p.quarter.mean()-p.all.mean());
    }
};

static inline float div1(double x, double n){return n>0?x/n:-1;}

template<bool names>
static void build(const Snapshot& db, int i, Row<names>& out) {
    const auto &h=db.user[i];
    const auto &u=db.u[i];
    int t=db.t,n=h.n(),nd=h.days,rec=h.rec,age=h.age;
    const Review* r=db.r+h.a;
    const Product* p=db.p;
    assert(n>0);
#define A(s,x) out.add(#s,x)
    A(recency,rec); A(tenure,age); A(lifetime,h.span); A(nrev,n); A(nday,nd);
    A(batchrate,h.batches); A(n91,h.nr91); A(d91,h.nd91); A(batchrate91,float(h.nd91)/h.nr91);
    A(freq,float(nd-1)/(age+91)); A(freq2,float(nd)/(age+50));
    A(freq3,float(nd-1)/(h.span+30)); A(relative_recency, (rec+2)*nd/(age+20.f));
    A(recent_share,float(h.nd91)/nd); A(velocity,(age+91.f)*h.nd91/nd);
    A(snapshot,t); A(season,t%365); A(firstdate,t-age); A(lastdate,t-rec);
    // Distinct reviewing days, in reverse chronological order
    vector<int> d; d.reserve(nd);
    vector<int> sizes; sizes.reserve(nd);
    for(int k=n-1;k>=0;k--) {
        int dt=t-r[k].day;
        if(d.empty() || dt!=d.back()) { d.push_back(dt); sizes.push_back(1); }
        else sizes.back()++;
    }
    Stat gap,glog,bs,gb,glast,g91,g365,g4;
    int dow[7]={},nb=0,week=0,single=0,plus=0,older=0;
    int num7=0,num30=0,num91=0,prevstreak=0,bstreak=0;
    double decay[6]={}, decayn[6]={};
    const float tau[6]={7,21,45,91,180,365};
    float seasonal=0,anniversary=0;
    for(int j=0;j<nd;j++) {
        bs.push(sizes[j]); single+=sizes[j]==1;
        int w=(t-d[j]+1)%7; dow[w]++; week+=w>=5;
        if(j) {
            int g=d[j]-d[j-1]; gap.push(g); glog.push(log1pf(g));
            if(j<=4)g4.push(g);
            if(d[j]<=365)g365.push(g);
            if(g<=91) g91.push(g);
            if(g>=rec) {older++; plus+=g<=rec+91;}
            num7+=g<=7; num30+=g<=30; num91+=g<=91;
            if(g>30)prevstreak++;
            if(!prevstreak)bstreak++;
            if(sizes[j]>1)gb.push(g);
            if(sizes[j-1]>1)glast.push(g);
        }
        int season=d[j]%365;
        if(d[j]>250 && season>=274) seasonal++;
        if(d[j]>250 && (season<31 || season>334)) anniversary++;
        for(int a=0;a<6;a++) {float wt=expf(-d[j]/tau[a]);decay[a]+=wt;decayn[a]+=wt*sizes[j];}
    }
    A(last_batch,sizes[0]); A(first_batch,sizes.back()); A(maxbatch,bs.hi); A(minbatch,bs.lo); A(sdbatch,bs.sd());
    A(single,single); A(singlefrac,float(single)/nd); A(dayofweek,(t-rec+1)%7);
    A(weekend,float(week)/nd); A(regular_dow,float(*max_element(dow,dow+7))/nd);
    A(prev_season,seasonal); A(prev_season_share,seasonal/nd); A(anniv,anniversary);
    A(gap,gap.mean()); A(min_gap,gap.minimum()); A(max_gap,gap.maximum()); A(sdgap,gap.sd());
    A(cvgap,div1(gap.sd(),gap.mean())); A(log_gap,glog.mean()); A(sdlog,glog.sd());
    A(batch_gap,gb.mean()); A(post_gap,glast.mean()); A(shortgap,g91.mean());
    A(gap365,g365.mean()); A(gap4,g4.mean()); A(gap_trend,div1(g4.mean(),gap.mean()));
    A(gap_after,div1(plus,older)); A(recent_delay,div1(older,nd-1));
    A(frac7,div1(num7,nd-1)); A(frac30,div1(num30,nd-1)); A(frac91,div1(num91,nd-1)); A(streak,bstreak);
    A(lastgap,nd>1?d[1]-rec:-1); A(prevgap,nd>2?d[2]-d[1]:-1); A(firstgap,nd>1?age-d[nd-2]:-1);
    A(since2,nd>1?d[1]:-1); A(since3,nd>2?d[2]:-1); A(since5,nd>4?d[4]:-1);
    A(since10,nd>9?d[9]:-1); A(since20,nd>19?d[19]:-1);
    for(int j=0;j<6;j++) {
        const char* key[]={"7","21","45","91","180","365"};
        out.sub("exp_days",key[j],decay[j]); out.sub("exp_n",key[j],decayn[j]);
    }
    A(exp_trend,decay[1]/decay[4]); A(exp_trend2,decay[3]/decay[5]);
    int wc[]={14,30,61,125,182,273,365,548,730};
    int j=0,num=0;
    for(int w:wc){
        while(j<nd && d[j]<w)num+=sizes[j++];
        out.sub("days",names?to_string(w).c_str():"",j); out.sub("cnt",names?to_string(w).c_str():"",num);
        if(w==365 || w==182) {
            out.sub("fr",names?to_string(w).c_str():"",float(j)/nd);
            out.sub("prevday",names?to_string(w).c_str():"",j-h.nd91);
            out.sub("perday",names?to_string(w).c_str():"",float(num)/j);
            out.sub("gap_f",names?to_string(w).c_str():"",(d[j-1]+10.f-rec)/j);
        }
    }
    A(prior_age,nd>h.nd91?d[h.nd91]:-1); A(quarter_span,d[h.nd91-1]-rec);
    A(qday_rate,h.nd91/(d[h.nd91-1]-rec+30.f));
    A(day_rate,float(nd-h.nd91)/max(91,age-60));
    // Cardinalities and largest group in the history
    vector<int> ids(n);
    auto uniq=[&](auto field,const char* key){
        for(int k=0;k<n;k++)ids[k]=field(k);
        sort(ids.begin(),ids.end());
        int mx=0,uniq=0;
        for(int k=0;k<n;) {
            int l=k+1;
            while(l<n && ids[k]==ids[l])l++;
            mx=max(mx,l-k);uniq++;k=l;
        }
        out.sub(key,"_nu",uniq);out.sub(key,"_r",float(uniq)/n);out.sub(key,"_top",float(mx)/n);
    };
    uniq([&](int k){return r[k].pid;},"book");
    uniq([&](int k){return r[k].texthash;},"body");
    uniq([&](int k){return r[k].headhash;},"headline");
    uniq([&](int k){return p[int(r[k].pid)].brand;},"author");
    uniq([&](int k){return p[int(r[k].pid)].cat;},"genre");
    uniq([&](int k){return p[int(r[k].pid)].subcat;},"topic");
    uniq([&](int k){return int(t-r[k].day)/7;},"week");
    uniq([&](int k){return int(t-r[k].day)/30;},"month");
    uniq([&](int k){return int(t-r[k].day)/91;},"qtr");
    uniq([&](int k){return int(r[k].day)/91;},"qtr2");
    auto &fn=db.firstname[int(u.nameid)];
    A(namelen,u.nlen);A(amazon,u.namazon);A(kindle_name,u.nkindle); A(nameupper,u.nupper);A(namedigit,u.ndigit); A(nameread,u.nread);
    A(namewords,u.nwords); A(nfreq,u.nfreq); A(nffreq,u.nfirstfreq);
    A(fnactiv,(fn.udays-h.logd*n+200)/(fn.n-n+100)); A(fnfic,(fn.novels+50.f)/(fn.n+100));
    A(fnret,(fn.next+50.f)/(fn.elig+100)); A(fnbatch,(fn.nbatch+50.f)/(fn.n+100));
    A(fnver,(fn.v+70.f)/(fn.n+100)); A(fnstars,(fn.stars+15.f)/(fn.n+100));
    A(user_code,i);
    Pool pools[160];
    int anchor=-1,min_dist=2000001,min_author=2000001;
    int vnum=0,star=0,vlast=9999,uvlast=9999,nearly=0;
    // All review and graph signals. A set of bits selects aggregations.
#define S(name,x,opt) {auto &a_=pools[b++];a_.push(x,dt,rec);if(k==n-1)out.show(#name,a_,opt);}
    for(int k=0;k<n;k++) {
        int b=0;
        const Review &e=r[k];
        int pid=e.pid,dt=t-e.day;
        const Product &q=p[pid];
        const Group &g=db.item[pid],&a=db.author[(int)q.brand],&dy=db.day[(int)e.day];
        if(g.maxu-i<min_dist || (g.maxu-i==min_dist && g.n>db.item[int(r[anchor].pid)].n)) { min_dist=g.maxu-i; anchor=k; }
        min_author=min(min_author,a.maxu-i);
        vnum+=e.ver; star+=e.star; if(e.ver)vlast=dt;else uvlast=dt;
        nearly+=g.n==1;
        S(rating,e.rating,127); S(bad,e.rating<=2,3); S(five,e.rating==5,3);
        S(verified,e.ver,67); S(star,e.star,67); S(autohead,e.autohead,3);
        S(words,e.words,31); S(log_words,log1pf(e.words),101); S(chars,e.nchar,31);
        S(shortrev,e.words<20,3); S(tiny,e.words<4,1); S(twenty,e.words>=20&&e.words<=26,3);
        S(summ,e.summ,31); S(linelog,log1pf(e.line),1); S(punct,e.punct,3);
        S(caps,(e.upper+0.2)/(e.nchar+5),7); S(wordlen,e.nchar/(e.words+0.1),7);
        S(exc,e.excl,3); S(digit,e.digits>0,3);
        S(reading,e.reading,3); S(more,e.more,3); S(nextbook,e.nextbook,3); S(arc,e.arc,3);
        S(kindle,e.kindle,3); S(gift,e.gift,3); S(shipping,e.shipping,3); S(school,e.school,3);
        S(pos,e.pos,3); S(firstp,e.firstperson,3);
        S(price,q.price,31); S(lnprice,log1pf(q.price),5); S(author_size,log1pf(q.nbrand),3);
        S(series,q.series,3); S(fic,q.fic,67); S(child,q.child,3); S(romance,q.romance,3); S(christ,q.christ,3);
        S(mystery,q.mystery,3); S(health,q.health,1); S(xmas,q.xmas,1);
        S(titlelen,q.titlelen,7); S(desclen,q.desclen,3); S(bookcode,q.pid,31);
        S(lncode,log1pf(q.pid),7);
        S(pop,log1pf(g.n),31); S(popq,log1pf(g.n91),31); S(momentum,(g.n91+1.f)/(g.n+5),7);
        S(momy,(g.n365+2.f)/(g.n+4),3); S(ageitem,log1pf(e.day-g.early),31);
        S(first_review,e.day==g.early,3); S(fresh,e.day-g.early<30,3);
        S(meanr,g.rate/g.n,7); S(drate,e.rating-g.rate/g.n,7);
        S(pver,(g.v-e.ver+3.f)/(g.n+3),7); S(pstar,(g.stars-e.star+0.5)/(g.n+3),3);
        S(pwl,(g.wl-log1pf(e.words)+7)/(g.n+1),7);
        S(pc_d,(g.udays-h.logd+6)/(g.n+2),95); S(pc_n,(g.ucount-h.logn+7)/(g.n+2),7);
        S(pc_active,(g.uact-1+1.5)/(g.n+2),7); S(pc_batch,(g.nbatch+1.f)/(g.n+3),7);
        S(pc_new,(g.debut+1.f)/(g.n+4),7); S(pc_ret,(g.next+4.f)/(g.elig+8),31);
        S(pc_id,(g.ucode-i+1200000)/(g.n+1),7);
        S(au_d,(a.udays-h.logd+6)/(a.n+2),95); S(au_ret,(a.next+4.f)/(a.elig+8),31);
        S(au_active,(a.uact+1.5)/(a.n+3),7); S(au_pop,log1pf(a.n),7);
        S(au_batch,(a.nbatch+1.f)/(a.n+3),3); S(au_ver,(a.v+3.f)/(a.n+4),3);
        S(maxuser,g.maxu,31); S(maxdist,log1pf(g.maxu-i),7);
        S(reluser,float(g.maxu-i)/g.n,10); S(rauser,float(g.maxu-i)/(1+g.maxu),9);
        S(global_n,log1pf(dy.n),7); S(global_vol,db.volume[(int)e.day],31);
        S(global_batch,float(dy.nbatch)/dy.n,3); S(global_ver,float(dy.v)/dy.n,3);
        S(global_star,float(dy.stars)/dy.n,3); S(global_debut,float(dy.debut)/dy.n,3);
        S(global_act,dy.udays/dy.n,3);
    }
    A(nver,vnum); A(nunver,n-vnum); A(nstar,star); A(nnonstar,n-star); A(lastver,vlast); A(lastunver,uvlast);
    A(nunique,nearly); A(closest,min_dist); A(closest_author,min_author);
    const auto &an=r[anchor]; const auto &ag=db.item[int(an.pid)];
    A(closest_item,an.pid); A(closest_age,t-an.day); A(closest_pop,ag.n); A(closest_ver,an.ver);
    A(closest_old,an.day-ag.early); A(closest_rate,an.rating); A(closest_idgap,an.pid-h.minpid);
    A(closest_per,min_dist/sqrtf(ag.n)); A(closest_scaled,float(min_dist)/(i+5000));
    A(lastgenre,p[int(r[n-1].pid)].cat);
    A(firstgenre,p[int(r[0].pid)].cat);
#undef S
#undef A
}

extern "C" int process(const Product* p,const Customer* u,const Review* r,int np,int nu,int nr,int t,const int* offsets,
                       const int* ids,int count,float* dest,int limit,char* cols) {
    Snapshot db(p,u,r,np,nu,nr,t,offsets);
    vector<string> columns;
    Row<true> row={&columns,nullptr};
    build(db,ids[0],row);
    int width=columns.size();
    if(width>limit) return -width;
    for(auto &name:columns) {cols+=sprintf(cols,"%s\n",name.c_str());}
#pragma omp parallel for schedule(dynamic,512) num_threads(12)
    for(int k=0;k<count;k++) {
        Row<false> row={nullptr,dest+(size_t)k*width};
        build(db,ids[k],row);
        assert(row.k==width);
    }
    return width;
}
