// Higher order book- and author-audience features. Smooth sparse titles
// towards authors, subcategories and genres. The same code runs at each date.
#include "tables.h"
#include <array>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdio>
#include <cassert>
using namespace std;
namespace audience {
constexpr int B=20;
enum Features {DAYS,SESSION,YEAR,BATCH,ACTIVE,UID,ORIGIN,FRESH,TENURE,SHORT,LONG,STAR,UNVER,FICT,OLD,ELIG,RETURN,AGAIN,SOON,PULSE,BIG,GROW,REPEAT,AUTHORS,EARLY,POP,NEW,PRICES,BIBLIO,AUTHORPOS,Q};
struct Profile {
    float val[Q]={};
    float bins[B]={};
    float codes[B]={};
    float n=0;
    void add(const Profile& b) {
        n+=b.n;
        for(int k=0;k<Q;k++) val[k]+=b.val[k];
        for(int k=0;k<B;k++) bins[k]+=b.bins[k];
        for(int k=0;k<B;k++) codes[k]+=b.codes[k];
    }
    float cdf(const float *tab,float x) const {
        int a=clamp(int(x*B),0,B-1);
        float c=tab[a]*clamp(x*B-a,0.f,1.f);
        for(int k=0;k<a;k++)c+=tab[k];
        return c;
    }
};
struct Item {int n=0,min_day=10000;float rank=0;};
struct Graph {
    int t,nu,np;
    const Product* p;
    const Customer* u;
    const Review* r;
    const int* offsets;
    vector<int> stop;
    vector<Item> meta;
    vector<Profile> level_p,level_a,level_c,level_g;
    vector<array<float,Q>> histories;
    vector<unsigned char> flags;
    Graph(int td,int nu_,int np_,int nr,const Product* p_,const Customer* u_,const Review* r_,const int* idx):
        t(td),nu(nu_),np(np_),p(p_),u(u_),r(r_),offsets(idx),stop(nu),meta(np),level_p(np),level_a(np),level_c(32768),level_g(64),histories(nu),flags(nr) {
        double sum=0;
        for(int i=0;i<nu;i++) {
            int j=idx[i];
            for(;j<idx[i+1] && r[j].day<=t;j++) {
                auto &q=meta[(int)r[j].pid];
                q.n++; q.min_day=min(q.min_day,(int)r[j].day);
            }
            stop[i]=j;sum+=j-idx[i];
        }
        double tot=0;
        for(auto &q:meta){q.rank=(tot+q.n*.5)/sum;tot+=q.n;}
        vector<int> seen(np,-1),since(np,-9999);
        for(int i=0;i<nu;i++) {
            int start=offsets[i],m=stop[i]-start;
            if(!m)continue;
            auto &h=histories[i];
            int days=0,year=0,auths=0;
            float mn=1;
            for(int j=start;j<stop[i];j++) {
                int pid=r[j].pid,b=p[pid].brand;
                if(j==start || r[j].day!=r[j-1].day){days++;year+=t-r[j].day<365;}
                if(seen[b]!=i){seen[b]=i;since[b]=-9999;auths++;}
                h[FICT]+=p[pid].fic;h[SHORT]+=r[j].words<20;h[LONG]+=r[j].words>60;h[STAR]+=r[j].star;
                h[UNVER]+=1-r[j].ver; h[BIBLIO]+=meta[pid].rank;
                h[EARLY]+=r[j].day-meta[pid].min_day<30;h[POP]+=log1pf(meta[pid].n);
                h[PRICES]+=log1pf(p[pid].price);
                mn=min(mn,meta[pid].rank);
            }
            h[UID]=float(i)/nu;
            h[ORIGIN]=mn;
            h[DAYS]=log1pf(days);h[SESSION]=log1pf(m);h[YEAR]=log1pf(year);
            h[ACTIVE]=t-r[stop[i]-1].day<91;
            h[TENURE]=log1pf(t-r[start].day);h[OLD]=r[start].day<1827;
            h[BATCH]=float(days)/m;
            h[AUTHORS]=float(auths)/m;
            for(int k:{SHORT,LONG,STAR,UNVER,FICT,EARLY,POP,PRICES,BIBLIO})h[k]/=m;
            // Contribution of a customer to views of the books they reviewed
            Profile base=profile(i);
            int last=100000;
            for(int j=stop[i]-1;j>=start;j--){
                const auto &ev=r[j];int pid=ev.pid,day=ev.day;
                const auto &q=p[pid];int b=q.brand;
                if(j<stop[i]-1 && r[j+1].day!=day)last=r[j+1].day;
                bool ret=last-day<=91,repeat=since[b]>=0 && since[b]-day<=91;
                bool shortlag=last-day<=21;
                int first=(day==r[start].day);
                since[b]=day;
                flags[j]=ret+2*repeat+4*shortlag+8*first;
                Profile a=adjust(base,j);
                level_p[pid].add(a);level_a[b].add(a);level_c[(int(q.cat)*512+int(q.subcat))%32768].add(a);level_g[(int)q.cat].add(a);
            }
        }
    }
    Profile profile(int i) const {
        Profile a;
        int m=stop[i]-offsets[i];
        for(int j=0;j<Q;j++)a.val[j]=histories[i][j];
        a.codes[i*B/nu]=1;
        for(int k=offsets[i];k<stop[i];k++)a.bins[min(B-1,int(B*meta[int(r[k].pid)].rank))]+=1.f/m;
        a.n=1;
        return a;
    }
    Profile adjust(Profile a,int j) const {
        int dt=t-r[j].day;
        auto &v=a.val;
        v[FRESH]=dt<91;
        v[NEW]=flags[j]&8?1:0;
        v[AUTHORPOS]=log1pf(dt);
        if(dt>=91) {
            float w=dt<730?1:.4f;
            v[ELIG]=w;
            v[RETURN]=flags[j]&1?w:0;
            v[AGAIN]=flags[j]&2?w:0;
            v[SOON]=flags[j]&4?w:0;
            v[PULSE]=v[NEW]*w;
            v[BIG]=(flags[j]&1?v[NEW]:0)*w;
            v[GROW]=(flags[j]&1 && dt<456)?w:0;
            v[REPEAT]=(dt<456)?w:0;
        }
        return a;
    }
};
struct Stat {
    float sum=0,mn=1e8,mx=-1e8, recent=0,last=0, n=0, wt=0,lw=0;
    void push(float f,float w,bool l) {
        sum+=f;mn=min(mn,f);mx=max(mx,f);recent+=f*w;wt+=w;last+=l?f:0;lw+=l;n++;
    }
};

template<bool names>
int row(const Graph& db,int i,float* data,char* head){
    int width=0;
    auto add=[&](const char* name,const char* suffix,float x){
        if constexpr(names) head+=sprintf(head,"g_%s_%s\n",name,suffix);
        else data[width]=x;
        ++width;
    };
    int a=db.offsets[i],z=db.stop[i];
    Profile u=db.profile(i);
    Stat stats[80];
    auto &ev=db.r;
    for(int j=a;j<z;j++) {
        int id=ev[j].pid;
        auto &book=db.p[id];
        auto &g=db.level_g[(int)book.cat];
        auto &c=db.level_c[(int(book.cat)*512+int(book.subcat))%32768];
        auto &au=db.level_a[(int)book.brand];
        auto &p=db.level_p[id];
        Profile s=db.adjust(u,j);
        int b=0;float weight=expf((ev[j].day-db.t)/180.f);
        bool l=ev[j].day==ev[z-1].day;
        auto addstat=[&](const char* name,float x,int flags){
            auto &m=stats[b++];m.push(x,weight,l);
            if(j+1==z){
                add(name,"avg",m.sum/m.n);
                if(flags&1)add(name,"last",m.last/m.lw);
                if(flags&2)add(name,"recent",m.recent/m.wt);
                if(flags&4)add(name,"min",m.mn);
                if(flags&8)add(name,"max",m.mx);
            }
        };
        // Reliability weighting by the size of the title / author audience.
        auto smooth=[&](int k){
            float cat=(c.val[k]+100*g.val[k]/g.n)/(c.n+100);
            float author=(au.val[k]-s.val[k]+60*cat)/(au.n+59);
            return (p.val[k]-s.val[k]+10*author)/(p.n+9);
        };
        auto ratio=[&](int k,int den){
            float cat=(c.val[k]+150*g.val[k]/max(1.f,g.val[den]))/(c.val[den]+150);
            float author=(au.val[k]-s.val[k]+100*cat)/(au.val[den]-s.val[den]+100);
            return (p.val[k]-s.val[k]+25*author)/(p.val[den]-s.val[den]+25);
        };
        addstat("potential",smooth(DAYS),15);addstat("year",smooth(YEAR),15);
        addstat("batch",smooth(BATCH),7);addstat("active",smooth(ACTIVE),15);
        addstat("size",smooth(SESSION),2);addstat("id",smooth(UID),15);
        addstat("origin",smooth(ORIGIN),3);addstat("start",smooth(TENURE),3);
        addstat("old",smooth(OLD),3);addstat("short",smooth(SHORT),3);
        addstat("long",smooth(LONG),3);addstat("star",smooth(STAR),3);
        addstat("ver",smooth(UNVER),3);addstat("fic",smooth(FICT),7);
        addstat("early",smooth(EARLY),3);addstat("sizebk",smooth(POP),3);
        addstat("new",smooth(NEW),3);addstat("prices",smooth(PRICES),3);
        addstat("catalog",smooth(BIBLIO),15); addstat("author",smooth(AUTHORS),3);
        addstat("stay",ratio(RETURN,ELIG),15);addstat("sequel",ratio(AGAIN,ELIG),11);
        addstat("earlyret",ratio(SOON,ELIG),3);addstat("newret",ratio(BIG,PULSE),3);
        addstat("thisyr",ratio(GROW,REPEAT),3);
        auto weighted=[&](auto accessor){
            float cat=accessor(c)/c.n;
            float author=(accessor(au)-accessor(s)+50*cat)/(au.n+49);
            return (accessor(p)-accessor(s)+10*author)/(p.n+9);
        };
        auto low=[&](float x){return weighted([&](const Profile& b){return b.cdf(b.bins,x);});};
        float rank=u.val[UID];
        float f=weighted([&](const Profile& b){return b.cdf(b.codes,rank);});
        float cat=low(u.val[ORIGIN]);
        addstat("low",cat,15); addstat("low5",low(.05),3);addstat("low25",low(.25),3);
        addstat("low50",low(.5),3);addstat("low75",low(.75),3);
        addstat("peerid",f,15);addstat("diff",f-rank,7);
        addstat("ldiff",cat-u.val[ORIGIN],3);
    }
    return width;
}
}
extern "C" int process_graph(const Product* p,const Customer* u,const Review* r,int np,int nu,int nr,int t,const int* offsets,
                              const int* ids,int count,float* dest,int limit,char* cols) {
    audience::Graph ctx(t,nu,np,nr,p,u,r,offsets);
    int width=audience::row<true>(ctx,ids[0],nullptr,cols);
    if(width>limit) return -width;
#pragma omp parallel for schedule(dynamic,1024) num_threads(12)
    for(int k=0;k<count;k++) {
        int n=audience::row<false>(ctx,ids[k],dest+(size_t)k*width,nullptr);
        assert(n==width);
    }
    return width;
}
