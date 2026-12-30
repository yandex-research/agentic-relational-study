// Rolling features, evaluated on the frozen DB at D. Built as a shared library.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>
#include <string>
#include <cassert>
#include <omp.h>
using namespace std;
using F=float;
struct User { F len,space,book,anon,num,punct,freq; };
struct Product {
    F cat,sub,author,price,catprice,books,visit,title_len,series,novel;
    F romance,child,lit,genre,religion,hobby;
};
// Ordered per customer by day, then product.
struct Review {
    F user,p,d,rating,v,len,slen,stars,arc,blog,series,kindle,gift,fiction,read,excl,para,caps,words,txt;
};
static_assert(sizeof(User)==7*sizeof(F));
static_assert(sizeof(Product)==16*sizeof(F));
static_assert(sizeof(Review)==20*sizeof(F));
struct Add {
    int n=0, prefix=0;
    F *out;
    FILE *file;
    inline void operator()(const char *name,F value) {
        if(file) {
            if(prefix==0) fprintf(file,"%s\n",name);
            else fprintf(file,"%s_%d\n",name,prefix);
        }
        if(out) out[n]=value;
        n++;
    }
};
inline F sq(F f) {return f*f;}
inline F clipped(F f) {return min(40.f,max(f,2.f));}
struct Stat {
    F x=0,x2=0;
    int n=0;
    F mn=1e9,mx=-1e9;
    void push(F t) {x+=t; x2+=t*t; n++;mn=min(mn,t);mx=max(mx,t);}
    F mean(F def=0)const{return n?x/n:def;}
    F sd()const{return n>1?sqrtf(max(0.f,x2/n-sq(mean()))):0;}
    F maximum()const{return n?mx:0;}
    F minimum()const{return n?mn:0;}
};
struct History {
    int end=0, n=0, dates=0, n91=0, d91=0, first=9999, last=9999;
    F logn=0,logdays=0,avgp=0,expensive=0,v=0,lglen=0,regular=0;
};
struct Support {
    int mid=0,lq=0,uq=0,upper=0,mx=0,cap=0;
    int mode=0,nlink=0,close=0,active=0;
};
struct Audience {
    int n=0,n91=0,old=0,young=99999, unv=0,n7=0,n30=0,n180=0;
    F logn=0,logdays=0,avgp=0,expensive=0,v=0,lglen=0,regular=0,rating=0,lgrlen=0;
};
struct Match { F adj=0,local=0,wide=0,co_aff=0,co_rec=0; int left=3000000,right=3000000,l_lag=10000,r_lag=10000; };
struct Link {
    int p=-1,d=0;
    F score=1e14,second=1e14,weight=0;
};
struct Data {
    int D,nu,np,ne;
    const User *usr;
    const Product *prd;
    const Review *rev;
    const int *upos, *ppos, *pidx;
    vector<History> h;
    vector<Audience> aud;
    vector<Match> prox;
    vector<Link> link;
    vector<Support> support;
    vector<F> email;
    // Aggregate through D even for the rows at earlier, synthetic dates.
    void init() {
        h.resize(nu); aud.resize(np);prox.resize(ne);
        vector<int> freq(D+1,0),alls(D+1,0);
        #pragma omp parallel
        {
            vector<int> fr(D+1,0),al(D+1,0);
            #pragma omp for schedule(dynamic,4096)
            for(int u=0;u<nu;u++) {
                auto &a=h[u]; int i=upos[u];
                int prev=-1;
                for(;i<upos[u+1] && rev[i].d<=D;i++) {
                    const auto &r=rev[i];
                    const auto &p=prd[int(r.p)];
                    int d=D-int(r.d);
                    if(!a.n) a.first=d;
                    a.last=d; a.v+=r.v; a.avgp+=clipped(p.price);a.expensive+=p.price>20;
                    a.lglen+=log1pf(r.len);
                    a.n++;a.n91+=(d<91);
                    a.dates+=(prev!=d);a.d91+=(d<91 && prev!=d);
                    prev=d;
                    fr[d]+=(r.v && r.len<=60); al[d]+= !r.v;
                }
                a.end=i;
                if(a.n) {
                    a.logn=log1pf(a.n);a.logdays=log1pf(a.dates);
                    a.avgp/=a.n; a.expensive/=a.n; a.v/=a.n; a.lglen/=a.n;
                    a.regular=a.d91>=4;
                }
            }
            #pragma omp critical
            {for(int j=0;j<=D;j++){freq[j]+=fr[j];alls[j]+=al[j];}}
        }
        // How much activity is coming from short verified reviews, by day?
        email.resize(D+1);
        for(int i=0;i<=D;i++) email[i]=logf((freq[i]+10.f)/(alls[i]+40.f));
        #pragma omp parallel for schedule(dynamic,1024)
        for(int p=0;p<np;p++) {
            auto &a=aud[p];
            // pidx groups records by product, ties by customer key.
            int prev=-1;
            for(int t=ppos[p];t<ppos[p+1];t++) {
                int i=pidx[t];
                const Review &r=rev[i];
                if(r.d>D) continue;
                int u=r.user;
                const History &b=h[u];
                int d=D-int(r.d);
                a.n++;a.n91+=d<91;a.old=max(a.old,d);a.young=min(a.young,d);
                a.logn+=b.logn; a.logdays+=b.logdays; a.avgp+=b.avgp;
                a.expensive+=b.expensive;a.v+=b.v;a.lglen+=b.lglen;a.regular+=b.regular;
                a.n7+=d<7; a.n30+=d<30; a.n180+=d<180;
                a.unv+=1-r.v; a.rating+=r.rating;a.lgrlen+=log1pf(r.len);
                if(prev>=0 && rev[prev].user!=u) {
                    int di=u-int(rev[prev].user);
                    int lag=abs(int(rev[prev].d)-int(r.d));
                    prox[i].left=di;prox[i].l_lag=lag;
                    prox[prev].right=di;prox[prev].r_lag=lag;
                }
                prev=i;
            }
        }
    }
    void proximity_init();
    void proximity(Add &f,int u) const;
    void community_init();
    void community(Add &f,int u) const;
    void extra_init();
    void extra(Add &f,int u) const;
    void more_time(Add &f,int u) const;
    void cohort(Add &f,int u) const;
    void detail(Add &f,int u,int window) const;
    void activity(Add &f,int u) const;
    void row(Add &f,int u) const {
        const auto &c=usr[u];
        f("cust",u);f("name_len",c.len);f("n_space",c.space);f("book_name",c.book);f("anon",c.anon);
        f("numb",c.num);f("punct",c.punct);f("name_pop",c.freq);
        activity(f,u);
        detail(f,u,91);
        detail(f,u,0);
        cohort(f,u);
        proximity(f,u);
        community(f,u);
        extra(f,u);
        more_time(f,u);
    }
};

// Distribution of recent activity at different scales. d = lag in days.
struct Period {
    int n=0,batches=0,weeks=0,months=0,maxbatch=0,first=0,last=0,multi=0;
    F price=0,pricec=0,v=0,adjusted=0,singles=0,sum_lag=0;
    Stat dayn,dayp,gaps;
    void push(int d,int count,F pr,F clippr,F verified) {
        if(!n) last=d;
        else gaps.push(d-first);
        weeks+=(!n || d/7!=first/7);
        months+=(!n || d/30!=first/30);
        n+=count;price+=pr;pricec+=clippr;v+=verified;
        first=d;
        batches++; maxbatch=max(maxbatch,count); multi+=(count>1);singles+=(count==1);
        adjusted+=sqrtf(count); sum_lag+=d;
        dayn.push(count);dayp.push(clippr);
    }
};
struct ExpStat {
    F n=0,price=0,batches=0,adj=0,v=0,ss=0,sx=0;
    void push(F w,int cnt,F pc,F ver,int d) {
        n+=w*cnt;price+=w*pc;batches+=w;adj+=w*sqrtf(cnt);v+=w*ver; ss+=w*d; sx+=w*cnt*d;
    }
};
void Data::activity(Add &f,int u) const {
    const History &a=h[u];
    const int rec=a.last;
    f("rec",rec); f("age",a.first); f("span",a.first-rec);
    constexpr int win[]={7,14,30,60,91,182,365,730,9999};
    constexpr int len=sizeof(win)/sizeof(int);
    constexpr int scales[]={15,45,95,210,540};
    Period ps[len],qp[12];ExpStat ex[5];
    vector<int> lags, gaps,counts,rev_lags;
    Stat g, g2, glog, g30, g180, grev;
    int last_above7=9999,last_above21=9999,last_above60=9999;
    int n7=0,n21=0,n60=0;
    F nmass=0,vmass=0;
    for(int i=a.end-1;i>=upos[u];) {
        int d=D-int(rev[i].d),n=0;
        F pr=0,cp=0,v=0;
        while(i>=upos[u] && D-rev[i].d==d) {
            auto &r=rev[i--];F p=prd[int(r.p)].price;
            pr+=p;cp+=clipped(p);v+=r.v;n++;
            if(!rev_lags.empty()) grev.push(d-rev_lags.back());
            rev_lags.push_back(d);
        }
        if(!lags.empty()) {
            int gap=d-lags.back();
            if(gap>7){n7++;last_above7=min(last_above7,lags.back());}
            if(gap>21){n21++;last_above21=min(last_above21,lags.back());}
            if(gap>60){n60++;last_above60=min(last_above60,lags.back());}
            if(d<=rec+365)g2.push(gap);
            if(gaps.size()<3)g30.push(gap);
            if(gaps.size()<12)g180.push(gap);
            gaps.push_back(gap);g.push(gap);glog.push(logf(gap));
        }
        for(int j=len-1;j>=0 && d<win[j];j--)ps[j].push(d,n,pr,cp,v);
        if(d/91<12)qp[d/91].push(d,n,pr,cp,v);
        for(int j=0;j<5;j++) ex[j].push(expf(-F(d)/scales[j]),n,cp,v,d);
        lags.push_back(d);counts.push_back(n);
        nmass+=expf(-d/85.f)*n;
        vmass+=expf(-d/85.f)*v;
    }
    for(int j=0;j<len;j++) {
        const Period &s=ps[j];
        int w=win[j]; f.prefix=w;
        f("n",s.n);f("days",s.batches);f("ltv",s.price);
        if(w>=30) {f("vnum",s.v);f("unvnum",s.n-s.v);f("weeks",s.weeks);f("clip",s.pricec);}
        if(w==30 || w==91 || w==182 || w==365 || w==9999) {
            f("adjust",s.adjusted);
            f("batch",s.dayn.mean());f("batchmax",s.maxbatch);f("batchstd",s.dayn.sd());
            f("moneyday",s.dayp.mean());
            f("avg_lag",s.sum_lag/max(1,s.batches));
            f("first",s.first);f("gapmean",s.gaps.mean());f("gapmax",s.gaps.maximum());
            f("gapstd",s.gaps.sd());
            f("singles",s.singles); f("multis",s.multi);
        }
        if(w>=91) {f("months",s.months);f("d_per_week",s.batches/(0.1f+s.weeks));}
    }
    f.prefix=0;
    for(unsigned j:{1,2,3,4,6,9,13,19,29,49,89}){
        f.prefix=j+1;
        f("dayAgo",lags.size()>j?lags[j]:3600);
        f("revAgo",rev_lags.size()>j?rev_lags[j]:3600);
        if(j<5) f("lastGap",gaps.size()>=j?gaps[j-1]:3600);
    }
    f.prefix=0;
    for(int j=0;j<5;j++) {
        const auto &b=ex[j];int z=scales[j]; f.prefix=z;
        f("en",b.n);f("eday",b.batches);f("eltv",b.price);f("eadj",b.adj);
        if(j>0 && j<4){
            f("ebatch",b.n/b.batches);f("elag",b.ss/b.batches);f("erlag",b.sx/b.n);
            f("ev",b.v/b.n);
            f("etime",(rec+.5f)*b.batches/z);f("etrend",ex[j-1].n/b.n);
            f("dtrend",ex[j-1].batches/b.batches);
            F span=z*(1-expf(-(a.first+1.f)/z));
            f("e_rate",91*b.n/(span+14.f));f("e_drate",91*b.batches/(span+14.f));
        }
    }
    f.prefix=0;
    auto &s=ps[4];auto &m=ps[5];auto &b=ps[6];
    f("days_since_long7",last_above7);f("days_since_long21",last_above21);f("days_since_long60",last_above60);
    f("break7",n7);f("break21",n21);f("break60",n60);
    f("last_batch",counts[0]);f("last_batch2",counts.size()>1?counts[1]:0);
    f("last_frac",F(counts[0])/s.n);
    f("gap3",g30.mean());f("gap12",g180.mean());f("gap365",g2.mean());
    f("cv3",g30.sd()/(1+g30.mean()));f("cv12",g180.sd()/(1+g180.mean()));
    f("cvgap",g.sd()/(1+g.mean()));f("cvrev",grev.sd()/(1+grev.mean()));
    f("sdloggap",glog.sd()); f("meanloggap",glog.mean());
    f("gap12max",g180.maximum());f("gap12min",g180.minimum());
    sort(gaps.begin(),gaps.end());
    for(int q:{10,25,50,75,90}) {f.prefix=q; f("gapq",gaps.size()?gaps[int((gaps.size()-1)*q/100.f)]:0);}
    f.prefix=0;
    f("rec_vs_gap",(rec+1)/(1+g.mean())); f("rec_vs_gap12",(rec+1)/(1+g180.mean()));
    f("rec_vs_gap3",(rec+1)/(1+g30.mean())); f("rec_vs_max",(rec+1)/(1+g180.maximum()));
    f("days_trend",F(s.batches)/b.batches);f("num_trend",F(s.n)/b.n);
    f("yshare",F(b.n)/a.n);f("dshare",F(b.batches)/a.dates);
    f("v_ratio",vmass/nmass);
    f("d_rec",(rec+1)*s.batches/91.f);f("m_rec",(rec+1)*m.batches/182.f);f("b_rec",(rec+1)*b.batches/365.f);
    f("avg_gap_180",(min(182,a.first)+1.f)/m.batches);
    f("avg_gap_365",(min(365,a.first)+1.f)/b.batches);
    f("norm_avg",(a.dates)/(40.f+a.first)*91.f);
    // Non-overlapping past quarters; consistency and annual effects.
    Stat nm,dm,tm,nn,dd;
    F cnt0=0,exit=0;
    for(int j=0;j<12;j++) {
        auto &q=qp[j];
        if(j==1 || j==2 || j==3 || j==4 || j==7 || j==11) {
            f.prefix=j; f("qn",q.n); f("qd",q.batches);f("qltv",q.pricec);
        }
        if(j>0 && j<=4){nn.push(q.n);dd.push(q.batches);}
        if(j*91>a.first)continue;
        nm.push(q.n);dm.push(q.batches);tm.push(q.pricec);cnt0+=!q.n;
        if(q.n && j>0 && !qp[j-1].n)exit++;
    }
    f.prefix=0;
    f("qmean",nm.mean());f("qsd",nm.sd());f("qmax",nm.mx);f("qmin",nm.mn);
    f("qdaysmean",dm.mean());f("qdayssd",dm.sd());f("qdaysmin",dm.mn);f("qdaysmax",dm.mx);
    f("qcv",nm.sd()/(1+nm.mean()));f("qdcv",dm.sd()/(1+dm.mean()));
    f("qprice",tm.mean());f("qempty",cnt0);f("qexit",exit);
    f("pqmean",nn.mean());f("pqmind",dd.mn);f("pqmax",nn.mx);f("pqmnd",dd.mean());
    f("season",(qp[3].batches+.5f)/(dd.mean()+.5f));
}
// Category mix and dispersion of review and item characteristics.
struct Diversity {
    vector<int> v;
    int n=0,mode=0;
    F repeat=0;
    void push(int k){v.push_back(k);}
    void emit(Add &f,const char *name,const char *mx=nullptr,const char *rep=nullptr) {
        sort(v.begin(),v.end());
        int last=-1,run=0;
        for(int x:v) {
            if(x!=last) {n++;run=0;}
            last=x;repeat+=run++;mode=max(mode,run);
        }
        f(name,n); if(mx)f(mx,mode/F(v.size()));
        if(rep)f(rep,(v.size()-n)/F(v.size()));
    }
};
void Data::detail(Add &f,int u,int window) const {
    f.prefix=window;
    const auto &h0=h[u];
    Stat price,cp,lp,rt,ln,lg,summary,wordlen,mail;
    Stat pop,hot,old,prior,lowid,subprice,brands,co_pop,co_rating,co_unv,co_len;
    Stat co_days,co_price,co_v,co_style,co_reg,co_exp;
    Diversity author,cat,sub,prod,txt;
    vector<F> prices;
    F weekend=0, five=0, neg=0, four=0, verified=0, recent=0,early=0,newbook=0;
    F verycheap=0,cheap=0,high=0,huge=0,arc=0,blog=0,series=0,kindle=0,gift=0,fiction=0,read=0,excl=0,para=0,caps=0,stars=0;
    F titlelen=0,visit=0,series2=0,novel=0,child=0,romance=0,lit=0,genre=0,religion=0,hobby=0;
    F short1=0,long1=0,emailactivity=0;
    F rlv=0,rd=0;
    for(int i=h0.end-1;i>=upos[u];i--) {
        const Review &r=rev[i];
        const int d=D-int(r.d);
        if(window && d>=window) break;
        int id=r.p;
        const Product &p=prd[id];
        const Audience &a=aud[id];
        // Stats on the other reviews of these products, lightly shrunk towards a prior.
        int other=a.n-1;
        auto sm=[&](F s,F self,F base){return (s-self+3*base)/(other+3);};
        co_pop.push(sm(a.logn,h0.logn,2));
        co_days.push(sm(a.logdays,h0.logdays,1.7));
        co_reg.push(sm(a.regular,h0.regular,.1));
        co_v.push(sm(a.v,h0.v,.7));
        co_style.push(sm(a.lglen,h0.lglen,5));
        co_price.push(sm(a.avgp,h0.avgp,14));
        co_exp.push(sm(a.expensive,h0.expensive,.12));
        co_rating.push(sm(a.rating,r.rating,4.4));
        co_unv.push(sm(a.unv,1-r.v,.25));
        co_len.push(sm(a.lgrlen,log1pf(r.len),5));
        weekend+=(int(r.d)+1)%7>=5;
        rt.push(r.rating); five+=r.rating==5;four+=r.rating==4;neg+=r.rating<3;
        verified+=r.v;
        ln.push(r.len);lg.push(log1pf(r.len));summary.push(r.slen);wordlen.push(r.len/r.words);
        stars+=r.stars;arc+=r.arc;blog+=r.blog;series+=r.series;kindle+=r.kindle;gift+=r.gift;fiction+=r.fiction;
        read+=r.read;excl+=r.excl;para+=r.para;caps+=r.caps;short1+=r.len<40;long1+=r.len>=500;
        price.push(p.price);cp.push(clipped(p.price));lp.push(log1pf(p.price));prices.push_back(p.price);
        verycheap+=p.price<7;cheap+=p.price<=10;high+=p.price>17;huge+=p.price>26;
        pop.push(log1pf(a.n));hot.push(log1pf(a.n91));prior.push(log1pf(a.old-d));old.push(log1pf(a.old));
        lowid.push(r.p);early+=a.old-d<=7; newbook+=a.old<120; recent+=a.old-d<=90;
        author.push(int(p.author));cat.push(int(p.cat));sub.push(int(p.sub));prod.push(id);txt.push(int(r.txt));
        brands.push(log1pf(p.books));subprice.push(p.catprice);
        titlelen+=p.title_len;visit+=p.visit;series2+=p.series;novel+=p.novel;
        child+=p.child;romance+=p.romance;lit+=p.lit;genre+=p.genre;religion+=p.religion;hobby+=p.hobby;
        mail.push(email[d]);emailactivity+=email[d]>-.25;
        F w=expf(-d/85.f);rlv+=w*clipped(p.price);rd+=w;
    }
    F n=price.n;
    sort(prices.begin(),prices.end());
    f("pmean",price.mean());f("pstd",price.sd());f("pmin",price.mn);f("pmax",price.mx);
    f("pmid",(prices[prices.size()/2]+prices[(prices.size()-1)/2])/2);
    f("pq25",prices[(prices.size()-1)/4]);f("pq75",prices[(prices.size()-1)*3/4]);
    f("clprice",cp.mean());f("clsd",cp.sd());f("logprice",lp.mean());f("logprice_sd",lp.sd());
    f("cheap",cheap/n);f("verycheap",verycheap/n);f("high",high/n);f("huge",huge/n);
    f("discount",cp.mean()-subprice.mean());
    f("verified",verified/n);f("weekend",weekend/n);f("rating",rt.mean());f("rating_sd",rt.sd());
    f("five",five/n);f("four",four/n);f("neg",neg/n);
    f("len",ln.mean());f("len_sd",ln.sd());f("minlen",ln.mn);f("maxlen",ln.mx);f("loglen",lg.mean());f("loglen_sd",lg.sd());
    f("summary",summary.mean());f("summary_sd",summary.sd());f("wordlen",wordlen.mean());
    f("short",short1/n);f("long",long1/n);
    f("star",stars/n); f("arc",arc/n); f("blog",blog/n); f("series",series/n);f("kindle",kindle/n);f("gift",gift/n);
    f("fiction",fiction/n);f("read",read/n);f("excl",excl/n);f("paragraph",para/n);f("caps",caps/n);
    f("mail",mail.mean());f("mail_high",emailactivity/n);
    f("popular",pop.mean());f("pop_sd",pop.sd());f("popmin",pop.mn);f("popmax",pop.mx);
    f("hot",hot.mean());f("hot_sd",hot.sd());
    f("book_age",old.mean());f("age_when",prior.mean());f("first_week",early/n);f("new",newbook/n);f("recent",recent/n);
    f("idmean",lowid.mean());f("idmin",lowid.mn);f("idmax",lowid.mx);f("idsd",lowid.sd());
    f("numbks",brands.mean());f("sub_price",subprice.mean());
    author.emit(f,"author","maxauthor","rep_author");cat.emit(f,"cat","maxcat","rep_cat");sub.emit(f,"subcat","maxsub","rep_sub");
    prod.emit(f,"numprod",nullptr,"repeat");txt.emit(f,"textn","maxtxt","reptxt");
    f("title",titlelen/n);f("visit",visit/n);f("seriesbook",series2/n);f("novel",novel/n);
    f("child",child/n);f("romance",romance/n);f("literature",lit/n);f("genre",genre/n);f("religion",religion/n);f("hobby",hobby/n);
    f("other_unv",co_unv.mean());f("other_rate",co_rating.mean());f("other_len",co_len.mean());
    f("co_n",co_pop.mean());f("co_days",co_days.mean());f("co_reg",co_reg.mean());f("co_min",co_reg.mn);f("co_max",co_reg.mx);
    f("co_style",co_style.mean());f("co_v",co_v.mean());f("co_exp",co_exp.mean());f("co_price",co_price.mean());
    if(!window) {
        const auto &r=rev[h0.end-1];
        f("ema_price",rlv/rd);
        f("last_length",r.len);f("last_v",r.v);f("last_star",r.stars);f("last_rating",r.rating);f("last_mail",email[h0.last]);
        f("price_est",(rlv*2+cp.x+co_price.mean()*5+subprice.mean()*3)/(rd*2+n+8));
    }
    f.prefix=0;
}

// IDs in this DB have strong cohorts (concentration of activity and shared products).
// Relational proximity features using frozen product audiences & customer histories.
void Data::cohort(Add &f,int u) const {
    const auto &s=h[u];
    int ne=3000000,nl=ne,nr=ne,lag=10000;
    F rel=1e8,rel2=1e8,rel3=1e8;
    int closestage=9999,bestlag=9999,closestn=0; F bestp=0, bprice=0;
    for(int i=upos[u];i<s.end;i++) {
        auto &m=prox[i];auto &r=rev[i];auto &a=aud[int(r.p)];
        nl=min(nl,m.left);nr=min(nr,m.right);
        int dist=min(m.left,m.right);
        int dt=m.left<m.right?m.l_lag:m.r_lag;
        int d=D-int(r.d);
        if(dist<ne || (dist==ne && dt<lag)) {
            lag=dt; closestage=d; closestn=a.n; bestp=r.p;bprice=prd[int(r.p)].price;
        }
        ne=min(ne,dist);
        rel=min(rel,dist*sqrtf(a.n));
        rel2=min(rel2,(dist+.1f)*(1+log1pf(dt)));
        rel3=min(rel3,(dist+.1f)*a.n);
        if(dist<=10)bestlag=min(bestlag,dt);
    }
    f("nn_dist",ne);f("nn_left",nl);f("nn_right",nr);f("nn_dt",lag);f("nn_time",closestage);f("nn_n",closestn);
    f("nn_p",bestp);f("nn_price",bprice);f("nn_rel",rel);f("nn_dtime",rel2);f("nn_vol",rel3);f("nn_minlag",bestlag);
    for(int k:{3,16,75}) {
        f.prefix=k;
        F cnt=0,volume=0,recency=0,active=0,reg=0,young=0,old=0,low=0,up=0,one=0;
        for(int j=max(u-k,0);j<=min(u+k,nu-1);j++) if(j!=u) {
            const auto &a=h[j];
            if(a.n==0)continue;
            cnt++;volume+=a.logn;active+=a.last<91;young+=a.first<91;recency+=log1pf(a.last);
            reg+=a.regular;old+=a.last>365;
            low+=j<u && a.last<91;up+=j>u && a.last<91;one+=a.n==1;
        }
        f("nn_cnt",cnt);f("nn_volavg",volume/(cnt+1));f("nn_act",active);f("nn_new",young);f("nn_reg",reg);f("nn_lag",recency/(cnt+1));
        f("nn_old",old);f("nn_up",up);f("nn_low",low);f("nn_one",one);
    }
    f.prefix=0;
}

#include "proximity.h"
#include "community.h"
#include "extra.h"
#include "bands.h"

extern "C" int featurize(int D,int nu,int np,int ne,const User* users, const Product* products,const Review* events,
                const int* upos,const int* ppos,const int* pidx,int rows,const int* ids,F* out,int width,const char* names,F* profiles) {
    Data db{D,nu,np,ne,users,products,events,upos,ppos,pidx, {}, {}, {}, {}, {}, {}};
    db.init();
    db.proximity_init();
    db.community_init();
    db.extra_init();
    if(names) {
        auto file=fopen(names,"w");
        Add f{0,0,nullptr,file};db.row(f,ids[0]);fclose(file);
        if(!out) return f.n;
        assert(width>=f.n);
    }
    Bands b;
    if(profiles) b.init(db);
    int actual=0;
    #pragma omp parallel for schedule(dynamic,512)
    for(int i=0;i<rows;i++) {
        int u=ids[i];
        assert(u>=0 && u<nu && db.h[u].n91>0);
        Add f{0,0,out+(long long)i*width,nullptr};
        db.row(f,u);
        if(profiles)b.calc(u,profiles+(long long)i*WIDTH*24);
        if(i==0)actual=f.n;
    }
    return actual;
}
