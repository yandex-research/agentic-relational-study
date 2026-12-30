// Time-window features. All intervals are integer days. Within each product,
// events are sorted chronologically and calculations stop at day T inclusive.
#include <vector>
#include <algorithm>
#include <cmath>
#include <string>
#include <cstdio>
#include <cstdint>
using namespace std;

struct Event {
    int t,u,r,v,len,slen,star,arc,freecopy,promo,kindle,gift,movie,series,author,wait,audio,school,quality,best,rec,hype,bang;
};
struct Extra {
    float past, batch, span, ugood, upop, uage, other, uv, ufree, sameauthor;
};
struct Customer {
    int count=0, batch=0, first=0, rating=0, v=0, free=0;
    float pop=0, age=0;
};
// Compute features of the reviewer as of the date they left the review.
extern "C" void enrich(int n,int np,int nu,int *pid,int *sameauth,Event *events,Extra *extra){
    vector<Customer> c(nu);vector<int> pc(np),first(np);
    for(int i=0;i<n;){
        int j=i,t=events[i].t;
        while(j<n && events[j].t==t){c[events[j].u].batch++;j++;}
        for(int k=i;k<j;k++){
            auto &a=c[events[k].u];auto &b=extra[k];
            b.past=log1pf(a.count);b.batch=logf(a.batch);
            b.span=a.count?log1pf(t-a.first):0;
            b.ugood=(a.rating-4.35*a.count)/(a.count+3.f);
            b.upop=(a.pop+9)/(a.count+3.f);b.uage=(a.age+14)/(a.count+3.f);
            b.other=a.count==0;b.uv=(a.v+.75f)/(a.count+1.f);b.ufree=(a.free+.1f)/(a.count+2.f);
            b.sameauthor=log1pf(sameauth[k]);
        }
        for(int k=i;k<j;k++){
            auto &e=events[k];auto &a=c[e.u];int p=pid[k];
            if(!pc[p])first[p]=t;
            if(!a.count)a.first=t;
            a.batch=0;a.count++;a.rating+=e.r;a.v+=e.v;a.free+=(e.freecopy||e.arc);
            a.pop+=log1pf(pc[p]++);a.age+=log1pf(t-first[p]);
        }
        i=j;
    }
}

static constexpr int NG=3;
static constexpr int W=4096;
struct Writer {
    char* header;
    float* out;
    int col=0;
    inline void add(const char *key,float value,int i=-1,int j=-1){
        if(out)out[col]=value;
        else if(i==-1)header+=sprintf(header,"%s ",key);
        else if(j==-1)header+=sprintf(header,"%s%d ",key,i);
        else header+=sprintf(header,"%s%d_%d ",key,i,j);
        ++col;
    }
};
struct Sum {
    float n=0,v=0,rt=0,low=0,hi=0,len=0,short_ =0,slen=0,star=0,arc=0,free=0,promo=0,kindle=0,gift=0,movie=0,series=0,author=0,wait=0,audio=0,school=0,quality=0,best=0,rec=0,hype=0,bang=0;
    float past=0,batch=0,span=0,ugood=0,upop=0,uage=0,other=0,uv=0,ufree=0,sameauth=0,adjr=0;
    inline void add(const Event &e,const Extra &x){
        n++;v+=e.v;rt+=e.r;low+=(e.r<=2);hi+=(e.r==5);len+=log1pf(e.len);short_+=(e.len<=100);slen+=log1pf(e.slen);star+=e.star;arc+=e.arc;free+=e.freecopy;
        promo+=e.promo;kindle+=e.kindle;gift+=e.gift;movie+=e.movie;series+=e.series;author+=e.author;wait+=e.wait;audio+=e.audio;school+=e.school;quality+=e.quality;best+=e.best;rec+=e.rec;hype+=e.hype;bang+=e.bang;
        past+=x.past;batch+=x.batch;span+=x.span;ugood+=x.ugood;upop+=x.upop;uage+=x.uage;other+=x.other;uv+=x.uv;ufree+=x.ufree;sameauth+=x.sameauthor;adjr+=e.r-x.ugood;
    }
    void finish(Writer &w,int d){
        float m=max(1.f,n);
        w.add("vr",v/m,d);w.add("rt",rt/m,d);w.add("adjr",adjr/m,d);
        w.add("hi",hi/m,d);w.add("low",low/m,d);w.add("len",len/m,d);w.add("short",short_/m,d);w.add("star",star/m,d);
        w.add("arc",arc/m,d);w.add("free",free/m,d);w.add("promo",promo/m,d);w.add("kindle",kindle/m,d);w.add("series",series/m,d);w.add("wait",wait/m,d);
        w.add("past",past/m,d);w.add("batch",batch/m,d);w.add("upop",upop/m,d);w.add("uage",uage/m,d);w.add("other",other/m,d);w.add("ufree",ufree/m,d);w.add("sameauth",sameauth/m,d);
        if(d>7){
            w.add("gift",gift/m,d);w.add("movie",movie/m,d);w.add("author",author/m,d);w.add("rec",rec/m,d);w.add("hype",hype/m,d);w.add("slen",slen/m,d);w.add("quality",quality/m,d);
            w.add("ugood",ugood/m,d);w.add("uv",uv/m,d);w.add("span",span/m,d);w.add("best",best/m,d);w.add("bang",bang/m,d);
        }
        if(d>=91){w.add("audio",audio/m,d);w.add("school",school/m,d);}
    }
};
constexpr int DW[]={1,2,3,5,7,10,14,21,28,35,42,56,70,91,112,140,182,273,365,455,545,730,1095};
constexpr int EW[]={5,12,25,48,90,175,350,730};
constexpr int NW=sizeof(EW)/sizeof(int);
struct Decay {float m[NW];};
struct Summary {
    int active=0, peak=0, peaklag=0, sum=0;
    double day=0, day2=0, sq=0;
    inline void add(int d,int cnt){
        active++;if(cnt>peak){peaklag=d;peak=cnt;}
        day+=d*cnt;day2+=d*d*cnt;sq+=cnt*cnt;sum+=cnt;
    }
    void finish(Writer &w,int k){
        int m=max(1,sum);w.add("days",active,k);w.add("peak",peak,k);w.add("peaklag",peaklag,k);
        w.add("peakpct",(float)peak/m,k);w.add("crowd",sq/m,k);w.add("dmean",day/m,k);
        w.add("dsd",sqrt(max(0.,day2/m-(day/m)*(day/m))),k);
    }
};

static int item(int T, const Event *ee,const Extra *ex,int n,const Decay *ew,Writer &w){
    int age=n?T-ee[0].t:-1;
    w.add("age",age);w.add("cnt",n);
    for(int i:{1,2,3,5,10,20,50,100}) w.add("r",n>=i?T-ee[n-i].t:-1,i);
    for(int i:{2,3,5,10,20,50}) w.add("a",n>=i?T-ee[i-1].t:-1,i);
    for(int a:{1,5,10,25,50,75,90,95,99}) w.add("qt",n?T-ee[int((n-1)*a/100)].t:-1,a);
    int firstv=-1,rv=-1,first3=-1,first10=-1,last7=-1,firststar=-1;
    int usergap=0,laggap=-1,launch=0;
    int idx=0;int q[16]={};int mon[13]={};int week[14]={};int a7=0,a30=0,a90=0;
    int lastcnt=0;
    for(int k: DW){
        while(idx<n && T-ee[n-idx-1].t<k)idx++;
        w.add("c",idx,k);
        if(k==91)lastcnt=idx;
    }
    Sum all,quarter,month,week0;
    Summary totals,qs,ms;
    float sums[NW]={},weightedv[NW]={};
    int max7=0,max28=0,p7=0,p28=0,max91=0,p91=0,m7recent=0,p7recent=0;
    int j7=0,j28=0,j91=0,previous=-1;
    int s91=0,s365=0,s15=0,t15=0,t91=0,coh=0;
    float earlyv=0;int pc=0;
    for(int i=0;i<n;){
        int t=ee[i].t,d=T-t, j=i, v=0;
        while(j<n&&ee[j].t==t){
            auto &e=ee[j];v+=e.v;
            if(firststar<0 && e.star)firststar=d;
            ++j;
        }
        int cnt=j-i;
        if(v){if(firstv<0)firstv=d;rv=d;}
        if(cnt>=3&&first3<0)first3=d;
        if(cnt>=10&&first10<0)first10=d;
        if(previous>=0 && t-previous>usergap){usergap=t-previous;laggap=d;}
        previous=t;
        while(t-ee[j7].t>=7)++j7;
        while(t-ee[j28].t>=28)++j28;
        while(t-ee[j91].t>=91)++j91;
        if(j-j7>max7){max7=j-j7;p7=d;}
        if(j-j28>max28){max28=j-j28;p28=d;}
        if(j-j91>max91){max91=j-j91;p91=d;}
        if(d<91 && j-j7>m7recent){m7recent=j-j7;p7recent=d;}
        if(j-j7>=5&&last7<0)last7=d;
        if(age-d<7){a7+=cnt;earlyv+=v;}
        if(age-d<30)a30+=cnt;
        if(age-d<91)a90+=cnt;
        if(d<16*91) q[d/91]+=cnt;
        if(d<13*30) mon[d/30]+=cnt;
        if(d<14*7) week[d/7]+=cnt;
        if(d%365>=365-91)s91+=cnt;
        if(d>=365)s365+=cnt;
        if(d%365>=365-42)s15+=cnt;
        if(d>=90&&d%365<91)t91+=cnt;
        if(d>=90&&d%365<42)t15+=cnt;
        for(int e=0;e<NW;e++){sums[e]+=cnt*ew[d].m[e];weightedv[e]+=v*ew[d].m[e];}
        totals.add(d,cnt);if(d<91)qs.add(d,cnt);if(d<28)ms.add(d,cnt);
        i=j;
    }
    // Accumulate recent windows walking back from T.
    int z=n;
    for(int d:{7,28,91,365,4096}){
        while(z>0&&T-ee[z-1].t<d){--z;all.add(ee[z],ex[z]);}
        if(d==7)week0=all;
        if(d==28)month=all;
        if(d==91)quarter=all;
        if(d!=365)all.finish(w,d);
        else {w.add("vr365",all.v/max(1.f,all.n));w.add("rt365",all.rt/max(1.f,all.n));w.add("upop365",all.upop/max(1.f,all.n));w.add("len365",all.len/max(1.f,all.n));}
        if(d<=91){w.add("v",all.v,d);w.add("u",all.n-all.v,d);w.add("nonfree",all.n-all.free,d);}
    }
    w.add("earlyv",earlyv/max(1,a7));w.add("init7",a7);w.add("init30",a30);w.add("init91",a90);
    w.add("firstv",firstv);w.add("rv",rv);w.add("first3",first3);w.add("first10",first10);
    w.add("firststar",firststar);w.add("firstweek5",last7);
    w.add("maxgap",usergap);w.add("gaplag",laggap);
    w.add("max7",max7);w.add("p7",p7);w.add("max28",max28);w.add("p28",p28);w.add("max91",max91);w.add("p91",p91);
    w.add("max7r",m7recent);w.add("p7r",p7recent);
    w.add("s91",s91);w.add("s42",s15);w.add("t91",t91);w.add("t42",t15);
    w.add("sratio",(s91+1.f)/(t91+1.f));w.add("spct",(s91+1.f)/(s365+4.f));
    for(int i=0;i<16;i++)w.add("q",q[i],i);
    for(int i=1;i<13;i++)w.add("m",mon[i],i);
    for(int i=1;i<14;i++)w.add("week",week[i],i);
    totals.finish(w,4096);qs.finish(w,91);ms.finish(w,28);
    int maxm=0,maxw=0,maxq=0;
    for(int i=0;i<12;i++){
        maxm=max(maxm,mon[i]); maxw=max(maxw,week[i]);maxq=max(maxq,q[i]);
    }
    int bw=0,bm=0,bq=0;
    float sqw=0,sqm=0,sqq=0;
    for(int i=0;i<12;i++){
        bw+=week[i]>0;bm+=mon[i]>0;bq+=q[i]>0;
        sqw+=week[i]*week[i];sqm+=mon[i]*mon[i];sqq+=q[i]*q[i];
    }
    w.add("busy_w",bw);w.add("busy_m",bm);w.add("busy_q",bq);
    w.add("hhi_w",sqw/float(1+lastcnt));w.add("hhi_m",sqm/(1.f+q[0]+q[1]+q[2]+q[3]));w.add("hhi_q",sqq/(1.f+n));
    for(int i=0;i<NW;i++){
        w.add("e",sums[i],EW[i]);
        w.add("ev",weightedv[i],EW[i]);
        if(i+1<NW)w.add("acc",(sums[i]+.7f)/(sums[i+1]+.7f),EW[i]);
        if(i>=2)w.add("vel",sums[i]/float(EW[i]*(1.-exp(-double(max(1,age+1))/EW[i]))+2.),EW[i]);
    }
    return w.col;
}
extern "C" int fill(int T,int np,int *offset,const Event *ee,const Extra *ex,float *out,int width,char* header){
    vector<Decay> ew(W);
    for(int j=0;j<W;j++)for(int k=0;k<NW;k++)ew[j].m[k]=exp(-j/float(EW[k]));
    if(!out){Writer w{header,nullptr};return item(T,ee,ex,0,ew.data(),w);}
    #pragma omp parallel for num_threads(10) schedule(dynamic,128)
    for(int i=0;i<np;i++){
        int lo=offset[i],n=offset[i+1]-lo;
        while(n>0&&ee[lo+n-1].t>T)n--;
        Writer w{nullptr,out+i*width};
        item(T,ee+lo,ex+lo,n,ew.data(),w);
    }
    return width;
}
