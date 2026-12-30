// Relationship between numerical identifiers on the two sides of the graph.
// IDs form cohorts with similar reading histories. Pool activity of other
// customers in the cohort; no labels or query statistics are used here.
#include "tables.h"
#include <vector>
#include <cmath>
#include <array>
#include <algorithm>
#include <string>
#include <cstdio>
#include <cassert>
using namespace std;

struct Person {
    int n=0, days=0, rec=5000, age=-1, np=0, pid=1000000, latest=0, nd91=0;
    int pi=-1, pc=0, mn=10000000;
    float nn=0, unit=1e7f, base=0, normal=0, sim=0;
};
struct Book {
    int n=0, latest=0, maxuid=-1, second=-1, early=100000, yr=0;
    int co=0, coday=0;
};
struct StatC {
    float s=0; int n=0;
    void push(float f){ s+=f; n++; }
    float mean() const { return n?s/n:-1.f; }
};

struct Cohorts {
    int t,nu,np;
    vector<Person> u;
    vector<Book> p;
    vector<int> pstart;
    vector<int> ulist;
    const int *offset;
    const Review* r;
    vector<float> catalog;
    Cohorts(const Product* products,const Review* reviews,int nc,int nb,int td,const int* off):
        t(td),nu(nc),np(nb),u(nc),p(nb),pstart(nb+1),offset(off),r(reviews),catalog(nb) {
        for(int i=0;i<nu;i++) {
            auto &a=u[i];
            for(int j=off[i];j<off[i+1] && r[j].day<=t;j++) {
                int day=r[j].day, pid=r[j].pid;
                if(!a.n) a.age=t-day;
                if(a.rec!=t-day) {a.days++; a.nd91+=t-day<91;}
                a.n++;a.rec=t-day; a.pid=min(a.pid,pid);
                auto &b=p[pid];
                b.n++;
                if(b.maxuid!=i){b.second=b.maxuid; b.maxuid=i;}
                b.early=min(b.early,day); b.latest=max(b.latest,day); b.yr+=t-day<365;
            }
            a.nn=log1pf(a.days);
        }
        for(int j=0;j<np;j++) pstart[j+1]=pstart[j]+p[j].n;
        for(int j=0;j<np;j++) catalog[j]=(pstart[j]+p[j].n*0.5f)/pstart[np];
        ulist.resize(pstart[np]);
        auto curr=pstart;
        for(int i=0;i<nu;i++) {
            auto &a=u[i];
            for(int j=off[i];j<off[i]+a.n;j++) {
                int pid=r[j].pid;
                ulist[curr[pid]++]=i;
                auto &b=p[pid];
                float w=float(b.maxuid-i)/b.n;
                if(w<a.unit) {a.unit=w; a.pi=pid; a.base=t-r[j].day; a.pc=b.n;}
                a.mn=min(a.mn,b.maxuid-i);
            }
            if(a.unit<1.01f){
                auto &b=p[a.pi]; b.co++; b.coday+=a.base<91;
                a.normal=1;
            }
        }
    }
};

template<bool names>
static int features(const Cohorts& c,int i,float *row,char *title) {
    int w=0;
    auto add=[&](const char* key,float value,int sub=0) {
        if constexpr(names) title+=sprintf(title,"ch_%s%d\n",key,sub);
        else row[w]=value;
        w++;
    };
    auto &u=c.u[i]; auto &p=c.p[u.pi];
    add("percent",c.catalog[u.pid]);
    add("pctmix",u.n*c.catalog[u.pid]);
    add("pctusers",u.n*(1.-double(i)/c.nu));
    add("metro",(i+1.)/(c.catalog[u.pid]+.0001));
    add("minper",u.unit);
    add("p_base",u.base);
    add("p_horizon",c.t-p.early);
    add("p_yr",p.yr);
    add("p_lag",c.t-p.latest);
    add("p_co",p.co);
    add("p_share",float(p.co)/p.n);
    add("p_baseq",float(p.coday)/max(1,p.co));
    add("p_scaled",(p.maxuid-i)/(p.co+1.f));
    add("p_scaleu",float(p.maxuid-i)/(c.nu-i));
    add("p_d2",p.second-i);
    // Distances to similar customers in each observed item's audience
    int closest=c.nu, cm=0, maxnear=0, nmatch=0;
    float rclosest=c.nu; int mp=0; int qclosest=c.nu;
    float match=1e8, mclose=1e8; int maxbook=0;
    for(int k=c.offset[i];k<c.offset[i]+u.n;k++) {
        int pid=c.r[k].pid;
        const auto &b=c.p[pid];
        auto begin=c.ulist.begin()+c.pstart[pid], end=begin+b.n;
        auto l=lower_bound(begin,end,i), h=upper_bound(l,end,i);
        int d=c.nu;
        if (l!=begin) d=i-*(l-1);
        if (h!=end) d=min(d,*h-i);
        closest=min(closest,d);
        if(c.t-c.r[k].day<91) qclosest=min(qclosest,d);
        int near=upper_bound(h,end,i+b.n)-lower_bound(begin,l,i-b.n)-(h-l);
        maxnear=max(maxnear,near);
        nmatch+=d<=b.n;
        rclosest=min(rclosest,float(d)/b.n);
        if(pid==u.pi){cm=near;mp=d;}
        int count=end-h;
        int pos=count+(l-begin);
        match=min(match,float(count)/b.n);
        mclose=min(mclose,float(b.maxuid-i)/(count+1));
        if(b.n>maxbook)maxbook=b.n;
    }
    add("dist",closest);add("qdist",qclosest);add("match",nmatch);add("best",maxnear);
    add("rdist",rclosest);add("close",cm);add("md",mp);add("maxb",maxbook);
    add("others",match);add("scale",mclose);
    // Statistics in catalog neighbourhoods (nearby book ids)
    int prev=0,maxuid=0,nreviews=0,nitems=0,maxpid=0;
    for(int z:{8,64,512}) {
        for(int pid=max(0,u.pid-z);pid<=min(c.np-1,u.pid+z);pid++) {
            if(abs(pid-u.pid)<=prev) continue;
            auto &b=c.p[pid];
            if (maxuid<b.maxuid){maxuid=b.maxuid;maxpid=pid;}
            nreviews+=b.n; nitems+=b.n>0;
        }
        prev=z;
        add("pdist",maxuid-i,z);add("prel",(maxuid-i)/(nreviews+50.f),z);
        add("pothers",nreviews,z);add("pcat",nitems,z);
    }
    // Local kernel averages on the customer side of the graph
    float smin=0,sum=0,ls=0,ln=0;
    int nd=0,act=0,lo=0,ndq=0,asize=0,nrec=0,nrec7=0,nrec30=0;
    int same=0,strong=0,recent=0,old=0,na=0,young=0,reg=0,prev_z=0,rel=0;
    StatC popa, agea, meanpid, baserec, fdays;
    float mn=1e7,mx=0;
    for(int z:{4,16,64,256}) {
        for(int j=max(i-z,0);j<=min(c.nu-1,i+z);j++) {
            if(abs(j-i)<=prev_z) continue;
            auto &v=c.u[j]; asize++;
            if(!v.n) continue;
            nd++;
            act+=v.nd91>0;
            ndq+=min(4,v.nd91);
            ln+=v.nn; young+=v.age<91;
            reg+=v.days>=4;
            agea.push(v.age);
            fdays.push(v.rec);
            nrec7+=v.rec<7; nrec30+=v.rec<30;
            smin+=c.catalog[v.pid];
            mn=min(mn,float(v.pid));mx=max(mx,float(v.pid));
            rel+=v.pid>u.pid;
            if(v.unit<1.01f) {
                strong++;
                same+=v.pi==u.pi;
                recent+=v.base<91;
                old+=v.base>=365;
                na+=v.base<30;
                baserec.push(v.base);
                meanpid.push(v.pi);
                popa.push(log1pf(v.pc));
            }
        }
        prev_z=z;
        add("hist",float(nd)/asize,z);
        add("short",float(young)/asize,z);
        add("known",float(strong)/asize,z);
        add("active",float(act)/asize,z);
        add("active30",float(nrec30)/asize,z);
        add("past",float(old)/asize,z);
        add("current",float(recent)/asize,z);
        add("fresh",float(na)/asize,z);
        add("shared",same,z);
        add("ln",ln/asize,z);
        add("town",float(rel)/max(1,nd),z);
        add("age",agea.mean(),z);
        add("cage",baserec.mean(),z);
        add("dsim",u.pid-meanpid.mean(),z);
        add("csim",c.catalog[u.pid]-smin/max(1,nd),z);
        add("cdiff",u.pid-mn,z);
        add("pop",popa.mean(),z);
    }
    return w;
}
// Joint neighbourhoods on both sides of the graph. Use distances to
// *historical* co-reviewers and to pairs of similar customer / book IDs.
struct Affinity {
    struct Point {
        int p=-1, radius=10000000, d=10000000, horizon=0, activity=0;
        int degree=0, nmatch=0;
        float affinity=0, prim=0, second=0, weight=0;
    };
    const Cohorts& c;
    vector<Point> points;
    vector<float> joint;
    Affinity(const Cohorts& c):c(c),points(c.nu),joint(c.np){
#pragma omp parallel for schedule(dynamic,2048) num_threads(12)
        for(int i=0;i<c.nu;i++){
            auto &o=c.u[i]; auto &pt=points[i];
            if(!o.n)continue;
            for(int j=c.offset[i];j<c.offset[i]+o.n;j++) {
                int p=c.r[j].pid,d=c.t-c.r[j].day;
                const auto &b=c.p[p];
                auto v=c.ulist.begin()+c.pstart[p];
                int lo=lower_bound(v,v+b.n,i)-v,hi=upper_bound(v+lo,v+b.n,i)-v;
                int a=hi<b.n?v[hi]-i:c.nu, z=lo>0?i-v[lo-1]:c.nu;
                int mn=min(a,z);
                float proximity=1.f/(1+mn);
                if(b.n-hi>0) proximity+=1.f/(1+(v[min(b.n-1,hi+1)]-i));
                if(lo>0) proximity+=1.f/(1+(i-v[max(0,lo-2)]));
                if(b.maxuid==i)proximity+=.7f;
                pt.nmatch+=mn<=5;
                if(proximity>pt.affinity){
                    pt.p=p;pt.affinity=proximity;pt.radius=mn;pt.degree=b.n;pt.horizon=d;
                    pt.prim=(b.maxuid-i)/float(1+b.n-hi);pt.second=max(0,b.second-i)/float(max(1,b.n-hi));
                    pt.activity=b.n-hi;pt.d=b.maxuid-i;
                    pt.weight=clamp(2*proximity,.01f,1.f);
                }
            }
        }
        for(auto &pt:points)if(pt.p>=0) joint[pt.p]+=pt.weight;
    }
    template<bool names>
    int make(int i,float* row,char* title) const {
        int width=0;
        auto add=[&](const char* name,float x,int key=0){
            if constexpr(names)title+=sprintf(title,"h_%s_%d\n",name,key);
            else row[width]=x;
            width++;
        };
        const auto &a=points[i]; const auto &u=c.u[i];
        add("distance",a.radius);add("affinity",a.affinity);add("prim",a.prim);add("second",a.second);
        add("local",a.nmatch);add("p",a.p);add("when",a.horizon);add("n",a.degree);add("diff",a.d);
        add("code",a.p-u.pid);add("num",a.activity);add("freq",joint[a.p]);add("share",joint[a.p]/a.degree);
        add("norm",(a.d+1)/(joint[a.p]+1.f));add("pos",a.activity/(joint[a.p]+1.f));
        add("density",(a.activity+.2f)/(1+a.d));add("share_d",a.d/(1+c.nu-float(i)));
        // Local graph smoothness over the customer's numeric neighborhood
        float w=0.,wp=0.,freq=0.,meand=0.,supp=0.,dlev=0.,count=0.,sims=0.,diff=0.;
        int nknown=0,nactive=0,same=0,reg=0,low=0,hi=0,stable=0,mn=10000000,ln=10000000;
        int last=0;
        float density=0,nearp=0,nearq=0,prel=0,closest=1.e7f;
        for(int z:{4,24,128}) {
            for(int j=max(i-z,0);j<=min(c.nu-1,i+z);j++) {
                int r=abs(i-j);if(r<=last)continue;
                auto &b=points[j]; if(b.p<0)continue;
                auto &v=c.u[j];
                count+=1;
                nknown++;nactive+=v.nd91>0;
                same+=a.p==b.p;
                auto af=b.weight;
                w+=af;wp+=af*b.p;freq+=af*c.catalog[b.p];
                float pd=abs(b.p-a.p);
                float md=abs(b.p-u.pid);
                float pm=abs(v.pid-u.pid);
                float sim=64/(64+pd);
                float prox=af/(r+3);
                nearp+=prox;nearq+=prox*b.p;
                float mdensity=prox/(1+.02f*pd);
                density+=mdensity;
                if(af>.5f){
                    hi+=b.p>a.p;low+=b.p<u.pid;
                    stable++; reg+=b.p>u.pid;
                    mn=min(mn,(int)pd);ln=min(ln,(int)md);
                    closest=min(closest,md*(r+5));
                }
                supp+=af*sim;
                diff+=af*min(5000.f,pd);
                sims+=af*64/(64+md);
                dlev+=af*logf(1+pd);
                meand+=af*logf(1+pm);
                if(v.rec<91)prel+=af*sim;
            }
            last=z;
            add("af",w,z);add("dip",a.p-(wp+1)/(w+.001f),z);
            add("dipmin",u.pid-(wp+1)/(w+.001f),z);
            add("rank",c.catalog[u.pid]-freq/(w+.001f),z);
            add("high",float(hi)/(stable+.1f),z);add("low",float(low)/(stable+.1f),z);
            add("avg",dlev/(w+.001f),z);add("smooth",meand/(w+.001f),z);
            add("near",mn,z);add("pmn",ln,z);add("minprod",closest,z);add("qty",supp,z);
            add("pqty",sims,z);add("shares",same,z);add("maxden",density,z);
            add("agap",diff/(w+.001f),z);add("center",a.p-nearq/(nearp+.001f),z);
            add("aligned",prel,z);
        }
        // Compare the audience of each title with the audience of titles
        // having similar numerical keys, using kernel-weighted support.
        int l=c.nu,h=0,dbest=c.nu;double wt=0,mu=0,var=0;
        int degree=0,prev=0,over=0;
        for(int z:{8,64,256}){
            for(int pid=max(a.p-z,0);pid<=min(c.np-1,a.p+z);pid++){
                int dx=abs(pid-a.p); if(dx<=prev || joint[pid]<.8f)continue;
                auto &b=c.p[pid];
                int id=b.maxuid; if(id==i)continue;
                double f=min(10.f,joint[pid])/(10+dx);
                wt+=f;mu+=f*(id-i);var+=f*(id-i)*(double)(id-i);
                degree++;over+=id>=i;
                h=max(h,id);l=min(l,id);dbest=min(dbest,abs(id-i));
            }
            float m=mu/(wt+.001);
            add("closest",dbest,z);add("hi",h-i,z);add("lo",l-i,z);add("parts",(over+.5)/(degree+1),z);
            add("mu",m,z);add("scaled",m/sqrt(1+var/(.001+wt)),z);prev=z;
        }
        return width;
    }
};
// A multi-resolution context vector: historical reviewing behavior in
// disjoint rings of an ID-distance kernel around each customer's key.
struct Wave {
    enum Var {Present,Before,Visit7,Visit30,Visit91,Visit180,Visit365,Young,Debut,High,Aligned,F7,F30,F91,F180,F365,Old,OtherAct,Recent2,NewKey,Dense,Short,Fic,Visits,Low,Num};
    using Entry=array<int,Num>;
    static constexpr int Nbin=12;
    vector<Entry> sum;
    const Cohorts& c;
    Wave(const Affinity& a,const Product* prod):sum(a.c.nu+1),c(a.c){
        for(int i=0;i<c.nu;i++){
            auto &u=c.u[i]; auto &p=a.points[i];
            if(!u.n)continue;
            auto &e=sum[i+1];
            e[Present]=1;
            e[Before]=u.age>=365;
            e[Visit7]=u.rec<7;e[Visit30]=u.rec<30;e[Visit91]=u.rec<91;
            e[Visit180]=u.rec<180;e[Visit365]=u.rec<365;
            e[Debut]=u.age<91;e[Young]=u.age<30;
            e[High]=u.days>5;
            bool aff=p.weight>.5f;
            e[Aligned]=aff;
            e[F7]=aff&&p.horizon<7;e[F30]=aff&&p.horizon<30;
            e[F91]=aff&&p.horizon<91;e[F180]=aff&&p.horizon<180;
            e[F365]=aff&&p.horizon<365;e[Old]=aff&&p.horizon>=365;
            e[OtherAct]=!aff&&u.rec<91;
            e[Recent2]=u.nd91>=2;
            e[NewKey]=!aff&&u.rec<21;
            e[Dense]=aff&&a.joint[p.p]>10;
            e[Low]=aff&&p.degree<20;
            auto &r=c.r[c.offset[i]+u.n-1];
            e[Short]=r.words<20;e[Fic]=prod[int(r.pid)].fic;
            e[Visits]=min(10,u.days);
        }
        for(int i=0;i<c.nu;i++)for(int k=0;k<Num;k++)sum[i+1][k]+=sum[i][k];
    }

};
// A higher resolution time x distance view of the same historical graph.
struct Pattern {
    enum Var {Present,Aligned,Heavy,Ver,Fic,Brief,Prime,Regular,Many,Dense,Read,Kindle,Amazon,
              First,Last=First+9,Session=Last+9,Match=Session+9,Unnamed=Match+9,Old=Unnamed+9,Num=Old+9};
    using Entry=array<int,Num>;
    static constexpr int Nbin=14;
    vector<Entry> sum;
    const Cohorts& c;
    static inline int loc(int dt){
        if(dt<45)return dt<10?(dt<3?0:1):(dt<21?2:3);
        if(dt<365)return dt<91?4:(dt<180?5:6);
        return dt<730?7:8;
    }
    Pattern(const Affinity& a,const Product* prod,const Customer* users):sum(a.c.nu+1),c(a.c){
        for(int i=0;i<c.nu;i++){
            auto &u=c.u[i]; auto &p=a.points[i];
            auto &e=sum[i+1];
            e[Read]=users[i].nread;e[Kindle]=users[i].nkindle;e[Amazon]=users[i].namazon;
            if(!u.n)continue;
            bool aff=p.weight>.5f;
            e[Present]=1;
            e[Aligned]=aff;
            e[Heavy]=u.days>4;
            e[Dense]=aff&&a.joint[p.p]>10;
            e[Prime]=p.radius==1;
            e[Regular]=u.nd91>=2;
            e[Many]=min(7,u.days);
            auto &r=c.r[c.offset[i]+u.n-1];
            e[Brief]=r.words<20;e[Fic]=prod[int(r.pid)].fic;e[Ver]=r.ver;
            e[First+loc(u.age)]++;
            e[Last+loc(u.rec)]++;
            if(aff)e[Match+loc(p.horizon)]++;
            else e[Unnamed+loc(u.rec)]++;
            if(!aff)e[Old+loc(u.age)]++;
            int last=-1;
            for(int j=c.offset[i];j<c.offset[i]+u.n;j++)if(last!=c.r[j].day) {
                last=c.r[j].day;
                auto &v=e[Session+loc(c.t-last)]; v=min(4,v+1);
            }
        }
        for(int i=0;i<c.nu;i++)for(int k=0;k<Num;k++)sum[i+1][k]+=sum[i][k];
    }

};

#include <cstring>
// Two disjoint subregions of each kernel. We only use exchangeable
// functions of the two regions (shared weights, mean and dispersion).
template<class G>
static void region_pair(const G& g,int nu,int i,float* out,int initial) {
    int l=i,b=i+1;
    for(int z=0;z<G::Nbin;z++) {
        int x=max(0,i-(initial<<z)),y=min(nu,i+(initial<<z)+1);
        for(int j=0;j<G::Num;j++) {
            int p1=g.sum[l][j]-g.sum[x][j],p2=g.sum[y][j]-g.sum[b][j];
            out[z*G::Num+j]=p1/float(max(1,l-x));
            out[(G::Nbin+z)*G::Num+j]=p2/float(max(1,y-b));
        }
        l=x;b=y;
    }
}

// Compute all graph context views from the same historical snapshot.
extern "C" int process_cohort(const Product* p, const Customer* u, const Review* r,
                              int np, int nu, int nr, int t, const int* offsets,
                              const int* ids, int count, float* dest, int limit, char* cols,
                              float* pair, float* pair_time) {
    Cohorts db(p,r,nu,np,t,offsets);
    Affinity a(db);
    int n1=features<true>(db,ids[0],nullptr,cols);
    int n2=a.make<true>(ids[0],nullptr,cols+strlen(cols));
    int width=n1+n2;
    if(width>limit) return -width;
#pragma omp parallel for schedule(dynamic,1024) num_threads(12)
    for(int k=0;k<count;k++) {
        auto x=dest+(size_t)k*width;
        int nf=features<false>(db,ids[k],x,nullptr);
        int ng=a.make<false>(ids[k],x+n1,nullptr);
        assert(nf==n1 && ng==n2);
    }
    if(pair) {
        Wave g(a,p);
        constexpr int nw=Wave::Num*Wave::Nbin;
        static_assert(nw==300);
#pragma omp parallel for schedule(static) num_threads(12)
        for(int k=0;k<count;k++)region_pair(g,nu,ids[k],pair+(size_t)k*nw*2,2);
    }
    if(pair_time) {
        Pattern g(a,p,u);
        constexpr int nv=Pattern::Num*Pattern::Nbin;
        static_assert(nv==938);
#pragma omp parallel for schedule(static) num_threads(12)
        for(int k=0;k<count;k++)region_pair(g,nu,ids[k],pair_time+(size_t)k*nv*2,1);
    }
    return width;
}
