// Density of cohorts on the product-customer graph. Kernel estimates of
// shared readership at multiple scales and statistics of the most common
// interests of nearby customers, all computed on edges observed through D.
struct Density {
    F adj=0,local=0,wide=0,affinity=0,rec=0;
    int last=-3000000;
    void smooth(int pos){
        int diff=pos-last;
        F decay=expf(-.025f*diff);
        adj*=sq(sq(sq(decay)));local*=decay;wide*=expf(-.0025f*diff);
        affinity*=decay;rec*=decay;
        last=pos;
    }
    void push(F mass, int d){
        adj++;local++;wide++;affinity+=mass;rec+=d<91;
    }
};
void Data::community_init() {
    #pragma omp parallel for schedule(dynamic,1024)
    for(int p=0;p<np;p++){
        int i0=ppos[p],i1=ppos[p+1];
        for(int revdir=0;revdir<=1;revdir++){
            Density s;
            int prevu=-1,previ=-1;
            for(int j=i0;j<i1;j++){
                int i=pidx[revdir?i0+i1-1-j:j];
                const auto &r=rev[i];if(r.d>D)continue;
                int u=r.user;
                if(u==prevu){
                    prox[i].adj=prox[previ].adj;prox[i].local=prox[previ].local;
                    prox[i].wide=prox[previ].wide;prox[i].co_aff=prox[previ].co_aff;
                    prox[i].co_rec=prox[previ].co_rec;
                    continue;
                }
                prevu=u;previ=i;
                s.smooth(revdir?-u:u);
                auto &m=prox[i];
                m.adj+=s.adj;m.local+=s.local;m.wide+=s.wide;m.co_aff+=s.affinity;m.co_rec+=s.rec;
                s.push(link[u].p==p?link[u].weight:0,D-r.d);
            }
        }
    }
}
struct Community {
    struct Group {
        int key=-1,closest=9999,mn=9999,mx=0;
        F mass=0,recent=0,very=0,age=0,ret=0;
    };
    // Open-addressed sparse histogram over books
    Group group[1024];
    Group best;
    F weight=0,sumsq=0,active=0,very=0,count=0,vol=0,rec_mass=0,near_age=0;
    int n=0,veryclose=9999,young=9999;
    void push(const Link &v,int distance){
        if(v.p<0)return;
        int i=(unsigned(v.p)*2654435761u)>>22;
        while(group[i].key!=-1 && group[i].key!=v.p)i=(i+1)&1023;
        auto &g=group[i];if(g.key==-1){g.key=v.p;n++;}
        F w=v.weight;
        weight+=w;
        sumsq+=w*(w+2*g.mass);
        count++;
        g.mass+=w;
        g.closest=min(g.closest,distance);
        g.recent+=w*(v.d<91);g.very+=w*(v.d<28);
        g.age+=w*v.d;
        g.mn=min(g.mn,v.d);g.mx=max(g.mx,v.d);
        if(g.mass>best.mass)best=g;
        if(w>.5f) {
            active+=v.d<91;very+=v.d<28;
            if(v.d<28)veryclose=min(veryclose,distance);
            young=min(young,v.d+distance/2);
        }
    }
};
void Data::community(Add &f,int u) const {
    int best=upos[u];
    F mx=0,adj=0,wide=0,aff=0,loc=0,fw=0,nrel=0;
    for(int i=upos[u];i<h[u].end;i++) {
        auto &r=rev[i];auto &m=prox[i];auto &a=aud[int(r.p)];
        adj=max(adj,m.adj);loc=max(loc,m.local);wide=max(wide,m.wide);aff=max(aff,m.co_aff);
        fw=max(fw,(m.wide+.1f)/(a.n+1.f));
        nrel=max(nrel,(m.local+.01f)/sqrtf(a.n+1.f));
        F s=(m.adj*2+.02f)*(m.co_aff+.01f)*(.1f+m.wide)/(a.n+3.f);
        if(s>mx){best=i;mx=s;}
    }
    f("grp_adj",adj);f("grp_loc",loc);f("grp_wide",wide);f("grp_aff",aff);f("grp_fract",fw);
    f("grp_rel",nrel);f("grp_match",mx);
    const auto &r0=rev[best];const auto &m0=prox[best];
    f("grp_same",r0.p==link[u].p);f("grp_p",r0.p);f("grp_d",D-r0.d);f("grp_n",aud[int(r0.p)].n);
    f("grp_seen",m0.co_rec);f("grp_near",m0.local);f("grp_pt",m0.co_aff);
    Community lr[2];
    int j=1;
    for(int k:{24,104,448}) {
        f.prefix=k;
        for(;j<=k;j++) {
            if(u>=j)lr[0].push(link[u-j],j);
            if(u+j<nu)lr[1].push(link[u+j],j);
        }
        const auto &l=lr[0],&r=lr[1];
        f("grp_interest",r.best.key==l.best.key);f("grp_ncat",r.n+l.n);
        f("grp_agree",r.best.key==r0.p || l.best.key==r0.p);
        f("grp_overlap",r.best.key==link[u].p || l.best.key==link[u].p);
        f("grp_dense_l",l.sumsq/(1+sq(l.weight)));f("grp_dense_r",r.sumsq/(1+sq(r.weight)));
        f("grp_recent_r",r.active);f("grp_rec_r",r.very);f("grp_recent_l",l.active);f("grp_rec_l",l.very);
        f("grp_dominant_l",l.best.mass);f("grp_dominant_r",r.best.mass);
        auto &b=r.best;auto &c=l.best;
        int p=max(0,b.key);auto &a=aud[p];
        f("grp_link",b.key);f("grp_first",b.closest);f("grp_earliest",b.mx);f("grp_latest",b.mn);
        f("grp_age",b.age/(b.mass+.01f));f("grp_current",b.recent);f("grp_fresh",b.very);
        f("grp_past",c.age/(c.mass+.01f));f("grp_past_current",c.recent);
        f("grp_people",a.n);f("grp_hot",a.n91);f("grp_share",(a.n91+.5f)/(a.n+1.f));
        f("grp_price",prd[p].price);f("grp_pr_l",prd[max(0,c.key)].price);
        f("grp_catmatch",prd[p].cat==prd[int(r0.p)].cat);
        f("grp_reg",a.regular/(a.n+1.f));f("grp_age0",a.old);f("grp_engage",a.logn/(a.n+1.f));
        f("grp_localvol",(b.recent+.05f)/(a.n91+1.f));
    }
    f.prefix=0;
    f("grp_active_r",lr[1].veryclose);f("grp_active_l",lr[0].veryclose);
    f("grp_recency_l",lr[0].young);f("grp_recency_r",lr[1].young);
}
