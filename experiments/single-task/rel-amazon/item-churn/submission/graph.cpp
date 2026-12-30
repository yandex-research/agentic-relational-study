// Two-hop activity features on the product-customer graph of a single snapshot.
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
using namespace std;
constexpr int NF=15;
constexpr int NU=17;
constexpr int NP=15;
struct Link {int count=0; float mass=0;};
extern "C" void graph(int n, int un, int m, int t, const int* ptr, const int* p, const int* u, const int* d, const float* ver, const int* author, const int* cat, const float* vec, float* out) {
   // index the edges by customer
   vector<int> starts(un+1,0), rid(m,0);
   for(int i=0;i<m;i++) starts[u[i]]++;
   int s=0;
   for(int i=0;i<un;i++){s+=starts[i];starts[i]=s;}
   for(int i=m-1;i>=0;i--) rid[--starts[u[i]]]=i;
   starts[un]=m;
   #pragma omp parallel num_threads(6)
   {
    vector<Link> links(n); vector<int> neigh; neigh.reserve(50000);
    #pragma omp for schedule(dynamic,64)
    for(int a=0;a<n;a++) {
        const int beg=ptr[a],end=ptr[a+1], N=end-beg;
        if(!N)continue;
        float* z=out+a*(NU*2+NP+NF*4);
        float* totals=z+NU*2; float* grp=totals+NP;
        int recent=0; float wsum[4]={};
        neigh.clear();
        for(int i=beg;i<end;i++) {
           int customer=u[i];int lo=starts[customer],hi=starts[customer+1];
           int af=0,past=0,later=0,sameday=0,catn=0,cold=0,nnew=0,nold=0,mid=0,ct=0,active=0,ap=0,ar=0,sameweek=0; float popularity=0,newness=0,nd=0;
           bool isrecent=(d[i]>t-91);
           for(int j=lo;j<hi;j++) {
               int id=rid[j],b=p[id]; if(a==b)continue;
               int age=d[id]-d[ptr[b]], dif=d[id]-d[i];
               bool same=(author[b]==author[a]);
               if(same){af++; past+=dif<0; later+=dif>0; sameday+=dif==0;ar+=d[id]>t-91;}
               if(hi-lo>150) continue;  // very broad users make uninformative paths
               catn+=cat[b]==cat[a];cold+=age>730;nnew+=age<=30;nold+=age>=1500;ct++;
               mid+=d[id]>t-365; active+=d[id]>t-91;ap+=dif>0;sameweek+=abs(dif)<7;
               popularity+=vec[b*NF];newness+=age;nd+=ver[id];
               auto &x=links[b]; if(!x.count++)neigh.push_back(b);
               x.mass+=1.f/sqrtf(hi-lo-1.f);
               if(!same && d[i]<=t-91 && d[id]<=t-91){
                   float w=1.f/(hi-lo-1);
                   wsum[0]+=w;
                   for(int q=0;q<NF;q++)grp[q]+=w*vec[b*NF+q];
               }
           }
           float f=1.f/max(ct,1);
           float u_stat[NU]={float(af>0),float(past>0),float(later>0),float(sameday>0),log1pf(af),float(ar>0),catn*f, cold*f, nnew*f,nold*f,mid*f,active*f,ap*f,sameweek*f,popularity*f,newness*f,nd*f};
           for(int k=0;k<NU;k++) {z[k]+=u_stat[k]; if(isrecent)z[NU+k]+=u_stat[k];}
           if(isrecent) recent++;
        }
        for(int k=0;k<NU;k++) {z[k]/=N;z[NU+k]/=max(1,recent);}
        totals[0]=neigh.size();totals[1]=neigh.size()/float(N);
        for(int b:neigh) {
            auto &x=links[b];
            float co=x.count, frac=min(co/N,1.f), cov=min(co/max(1.f,float(ptr[b+1]-ptr[b])),1.f);
            float sim=sqrtf(frac*cov), mass=x.mass;
            totals[2]+=co;totals[3]+=mass;totals[4]+=(co>=2);totals[5]+=(co>=4);totals[6]+=sim;
            totals[7]=max(totals[7],frac);totals[8]=max(totals[8],cov);totals[9]=max(totals[9],sim);
            totals[10]=max(totals[10],co);totals[11]=max(totals[11],mass);totals[12]+=co*co;
            if(author[b]!=author[a]) totals[13]=max(totals[13],sim);
            if(co>=2) totals[14]+=co;
            float weights[3]={mass, (co>=2)*mass*sim,author[b]==author[a]?mass:0.f};
            for(int j=1;j<=3;j++)if(weights[j-1]>0){
                float w=weights[j-1];wsum[j]+=w;
                for(int q=0;q<NF;q++)grp[j*NF+q]+=w*vec[b*NF+q];
            }
            x={};
        }
        totals[12]/=max(1.f,totals[2]); totals[14]/=max(1.f,totals[2]);
        for(int j=0;j<4;j++)for(int q=0;q<NF;q++)grp[j*NF+q]=wsum[j]>0?grp[j*NF+q]/wsum[j]:-1;
    }
   }
}
