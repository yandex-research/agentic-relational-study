#include "stats.cpp"
// Customer co-review information, censored at T. Each product's covariates
// reflect which *other* books its past reviewers have interacted with.
constexpr int MORE=14;
struct ItemAttrs {
    float pop,recent,change,rate,launch,ever;
};
struct User {
    float cnt=0,rc=0,rt=0,ms=0,pop=0,change=0,rate=0,recent=0,launch=0,early=0,late=0,v=0,star=0,free=0;
};
constexpr int NGF=16;
struct Graph {
    float f[NGF]={};
    void add(const ItemAttrs &p, const User &u, const Event &r, const Extra &x, int T){
        int rec=(T-r.t<91),early=(r.t-p.ever<28),late=(r.t-p.ever>365);
        float m=u.cnt-1,rn=(u.rc-rec);
        float val[NGF]={log1pf(m),log1pf(rn),(u.pop-p.pop+4.0f)/(m+1.f),(u.recent-p.recent+2.f)/(m+1.f),
            (u.change-p.change)/(m+2.f),(u.rate-p.rate)/(m+2.f),(u.launch-p.launch+2.f)/(m+1.f),
            (u.early-early)/(m+1.f),(u.late-late)/(m+1.f),(u.star-r.star)/(m+1.f),
            (u.v-r.v+.75f)/(m+1.f),(u.free-(r.freecopy||r.arc))/(m+1.f),
            r.r-(u.rt-r.r+8.7f)/(m+2.f),float(u.cnt==1),log1pf(m)-x.past,(u.ms-log1pf(r.len)+5)/(m+1.f)};
        for(int i=0;i<NGF;i++)f[i]+=val[i];
    }
};
extern "C" void graph(int T,int np,int nu,int *offset,const Event *ee,const Extra *ex,const uint8_t *more,
    const int *cnt, int m, int *items, const float *prompt, float *out){
    vector<User> user(nu);vector<ItemAttrs> a(np);
    for(int p=0;p<np;p++){
        int lo=offset[p],hi=lo+cnt[p];if(lo==hi)continue;
        float n=cnt[p],age=T-ee[lo].t+1;
        int r=hi;while(r>lo&&T-ee[r-1].t<91)--r;
        int pr=r;while(pr>lo&&T-ee[pr-1].t<182)--pr;
        int init=lo;while(init<hi&&ee[init].t-ee[lo].t<91)++init;
        ItemAttrs b{log1pf(n),log1pf(hi-r),logf((hi-r+1.5f)/(r-pr+1.5f)),logf((hi-r+2.f)/(n+4.f)),log1pf(init-lo),float(ee[lo].t)};
        a[p]=b;
        for(int i=lo;i<hi;i++){
            auto &u=user[ee[i].u];auto &e=ee[i];u.cnt++;u.rc+=(T-e.t<91);u.rt+=e.r;u.ms+=log1pf(e.len);
            u.pop+=b.pop;u.change+=b.change;u.rate+=b.rate;u.recent+=b.recent;u.launch+=b.launch;
            u.early+=(e.t-b.ever<28);u.late+=(e.t-b.ever>365);u.v+=e.v;u.star+=e.star;u.free+=(e.freecopy||e.arc);
        }
    }
    #pragma omp parallel for num_threads(10) schedule(dynamic,128)
    for(int j=0;j<m;j++){
        int p=items[j];int lo=offset[p],hi=lo+cnt[p];int k=hi;
        Graph g;float w[MORE]={},imp=0,rushed=0;
        float *o=out+j*(2*(NGF+MORE+2));
        for(int d:{91,4096}){
            while(k>lo && T-ee[k-1].t<d){
                k--;auto &e=ee[k];
                g.add(a[p],user[e.u],e,ex[k],T);
                for(int l=0;l<MORE;l++)w[l]+=more[k*MORE+l];
                imp+=prompt[e.t];rushed+=prompt[e.t]>.175;
            }
            float den=max(hi-k,1);
            for(int i=0;i<NGF;i++)*(o++)=g.f[i]/den;
            for(int i=0;i<MORE;i++)*(o++)=w[i]/den;
            *(o++)=imp/den;*(o++)=rushed/den;
        }
    }
}
constexpr int CHANNELS=16;
extern "C" void trajectory(int T,int *offset,const Event *ee,const Extra *ex,const uint8_t *more,
    const int *cnt,int m,int *items,int nw,int *windows,float *out){
    #pragma omp parallel for num_threads(10) schedule(dynamic,128)
    for(int j=0;j<m;j++){
        int p=items[j],lo=offset[p],k=lo+cnt[p];
        for(int d=0;d<nw;d++){
            float *o=out+(j*nw+d)*CHANNELS;
            int last=-1,days=0,peak=0,c=0;
            float w[CHANNELS]={};
            while(k>lo && T-ee[k-1].t<windows[d]){
                --k;auto &e=ee[k];auto &x=ex[k];
                if(e.t==last)c++;
                else {last=e.t;days++;c=1;}
                peak=max(peak,c);
                w[0]++;w[1]+=e.v;w[2]+=e.star;
                w[3]+=e.r;w[4]+=log1pf(e.len);w[5]+=(e.arc||e.freecopy||more[k*MORE+3]);
                w[6]+=e.promo;w[7]+=x.past;w[8]+=x.batch;w[9]+=x.upop;
                w[10]+=x.sameauthor;w[11]+=x.ufree;
                w[12]+=x.uage;w[13]+=(e.len<=100);
            }
            w[14]=days;w[15]=peak;
            for(int l=0;l<CHANNELS;l++)o[l]=w[l];
        }
    }
}
