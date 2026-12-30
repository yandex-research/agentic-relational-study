// A multiscale community profile of past readers. The nodes of each
// neighborhood are pooled, not presented to the model as individuals.
// Statistics are differences of prefix sums over the static customer keys.
#include <array>
static constexpr int WIDTH=48;
using Moment=array<double,WIDTH>;
struct Bands {
    vector<Moment> acc;
    int size;
    void init(const Data &db) {
        size=db.nu;acc.resize(size+1);
        for(int u=0;u<size;u++) {
            auto &o=db.link[u];auto &h=db.h[u];
            acc[u+1]=acc[u];
            if(o.p<0)continue;
            const auto &s=db.support[o.p];
            const auto &a=db.aud[o.p];
            const auto &p=db.prd[o.p];
            auto &m=acc[u+1];
            double da=abs(s.mode-u)/(1.f+a.n);
            double w=(.2+.8*o.weight)/(1.+.4*da);
            double ca=w*(o.d<120);
            double pr=clipped(p.price);
            m[0]+=1;m[1]+=h.logn;m[2]+=h.last<91;m[3]+=h.n==1;m[4]+=h.first<91;
            m[5]+=h.logdays;m[6]+=h.regular;m[7]+=h.v;m[8]+=h.avgp;
            m[9]+=w;m[10]+=w>.6;m[11]+=w*log1pf(o.d);m[12]+=w*pr;
            m[13]+=w*log1pf(a.n);m[14]+=w*log1pf(a.n91);
            m[15]+=w*log1pf(s.nlink);m[16]+=w*(a.n91+.5)/(a.n+1.);
            m[17]+=w*log1pf(a.old);m[18]+=w*log1pf(a.young);
            m[19]+=ca;m[20]+=ca*pr;m[21]+=ca*log1pf(a.n);m[22]+=ca*log1pf(a.n91);
            m[23]+=log1pf(o.score);
            // Market activity on the group's books. Recent and long-term
            // review rates can be quite different, e.g. for a new release.
            double hot=(a.n30+.25)/(a.n180+2.);
            m[32]+=w*log1pf(a.n7);m[33]+=w*log1pf(a.n30);m[34]+=w*log1pf(a.n180);
            m[35]+=w*hot;m[36]+=w*(a.n7+.4)/(a.n91+4.);
            m[37]+=w*(s.active+.2)/(s.nlink+2.);
            m[38]+=w*(a.unv+.7)/(a.n+2.);
            m[39]+=w*a.logdays/a.n;
            m[40]+=ca*hot;
            m[41]+=ca*log1pf(a.young);
            m[42]+=ca*log1pf(a.old);
            m[43]+=o.weight;
            m[44]+=(o.d<91)*o.weight;
            m[45]+=h.last<30;
            m[46]+=w*(o.d<91)*(o.weight>.7f);
            m[47]+=w*w;
            int j=24;
            for(int d:{5,14,30,55,91,180,365,730}) m[j++]+=w*(o.d<d);
        }
    }
    void calc(int u,F *output) const {
        int a0=0;
        for(int k:{4,12,28,60,124,252,508,1020,2044,4092,8188,16380}) {
            for(int side=0;side<2;side++) {
                int start=side?min(size,u+1+a0):max(0,u-k);
                int end=side?min(size,u+1+k):max(0,u-a0);
                Moment z;
                for(int j=0;j<WIDTH;j++)z[j]=acc[end][j]-acc[start][j];
                double n=max(1,end-start);
                auto rate=[&](int i,int base,double prior,double lam=1.){return (z[i]+lam*prior)/(z[base]+lam);};
                output[0]=z[0]/n;
                output[1]=rate(1,0,1.8);output[2]=rate(2,0,.2);output[3]=rate(3,0,.2);
                output[4]=rate(4,0,.05);output[5]=rate(5,0,1.3);output[6]=rate(6,0,.02);
                output[7]=rate(7,0,.75);output[8]=rate(8,0,14);
                output[9]=z[9]/n;output[10]=rate(10,0,.5);
                output[11]=rate(11,9,5,.25);output[12]=rate(12,9,14,.25);
                output[13]=rate(13,9,4,.25);output[14]=rate(14,9,2,.25);output[15]=rate(15,9,3,.25);
                output[16]=rate(16,9,.12,.25);output[17]=rate(17,9,6,.25);output[18]=rate(18,9,3,.25);
                output[19]=z[19]/n;output[20]=rate(20,19,14,.3);output[21]=rate(21,19,5,.3);
                output[22]=rate(22,19,3,.3);output[23]=rate(23,0,7);
                for(int j=24;j<32;j++)output[j]=z[j]/n;
                output[32]=rate(32,9,.5,.25);output[33]=rate(33,9,1,.25);
                output[34]=rate(34,9,2,.25);output[35]=rate(35,9,.15,.25);
                output[36]=rate(36,9,.1,.25);output[37]=rate(37,9,.1,.25);
                output[38]=rate(38,9,.3,.25);output[39]=rate(39,9,2,.25);
                output[40]=rate(40,19,.2,.3);output[41]=rate(41,19,1,.3);
                output[42]=rate(42,19,6,.3);
                for(int j=43;j<WIDTH;j++)output[j]=z[j]/n;
                output+=WIDTH;
            }
            a0=k;
        }
    }
};
