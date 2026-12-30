// Graph features: repeated interactions within customer cohorts.
// IDs are attributes of the historical graph, not positions in any query table.
void Data::proximity_init() {
    link.resize(nu);
    #pragma omp parallel for schedule(dynamic,2048)
    for(int u=0;u<nu;u++) {
        auto &b=link[u];
        for(int i=upos[u];i<h[u].end;i++) {
            auto &m=prox[i];auto &r=rev[i];auto &a=aud[int(r.p)];
            // Look for both similar reviewing times and proximity in the customer key.
            F s1=m.left*sqrtf(2+m.l_lag);
            F s2=m.right*sqrtf(2+m.r_lag);
            F cost=min(s1,s2)*sqrtf(a.n);
            if(cost<b.score){
                b.second=b.score;b.score=cost;b.p=r.p;b.d=D-int(r.d);
            } else b.second=min(b.second,cost);
        }
        b.weight=1.f/(1.f+b.score/750.f);
    }
}
struct Center {
    Stat dist,score,pop;
    F mass=0,new_mass=0,age=0,age2=0,lprice=0,same=0,similar=0,engagement=0;
    int n=0,near=9999,mn=9999,mx=0,near_recent=9999;
    void push(const Link &v,const Link &own,int x,const Audience &a,const Product &p){
        F w=v.weight;
        n++;mass+=w;age+=w*v.d;age2+=w*v.d*v.d;
        same+=v.p==own.p;
        score.push(log1pf(v.score));
        similar+=w*(abs(own.d-v.d)<=7);
        lprice+=w*clipped(p.price);
        engagement+=w*(a.n91+.5f)/(a.n+1.f);
        if(v.d<91)new_mass+=w;
        if(w>=.65f){
            near=min(near,x);
            mn=min(mn,v.d);mx=max(mx,v.d);
            dist.push(v.d);
            pop.push(log1pf(a.n));
            if(v.d<91)near_recent=min(near_recent,x);
        }
    }
};
void Data::proximity(Add &f,int u) const {
    auto &own=link[u];
    const auto &a=aud[own.p];
    const auto &item=prd[own.p];
    f("cx_cost",own.score); f("cx_alt",own.second);f("cx_share",own.score/own.second);
    f("cx_key",own.p);f("cx_price",item.price);f("cx_cat",item.catprice);
    f("cx_rec",own.d);f("cx_first",a.old-own.d);f("cx_latest",own.d-a.young);
    f("cx_n",a.n);f("cx_n91",a.n91);f("cx_hot",(a.n91+.5f)/(a.n+1.f));f("cx_last",a.young);
    // Sizes and activity of neighborhoods in the co-review graph
    Center l,r;
    int j=1;
    for(int k:{6,24,96,384}) {
        f.prefix=k;
        for(;j<=k;j++) {
            if(u>=j){
                const auto &v=link[u-j];if(v.p>=0)l.push(v,own,j,aud[v.p],prd[v.p]);
            }
            if(u+j<nu){
                const auto &v=link[u+j];if(v.p>=0)r.push(v,own,j,aud[v.p],prd[v.p]);
            }
        }
        f("cx_count",l.n+r.n);
        f("cx_mass",l.mass+r.mass); f("cx_mass_r",r.mass);
        f("cx_match",l.same+r.same);f("cx_close",l.similar+r.similar);
        f("cx_young",l.new_mass+r.new_mass);f("cx_young_r",r.new_mass);
        f("cx_ratio",(l.mass+r.mass)/(l.n+r.n+.2f));
        f("cx_age_l",l.age/(l.mass+.01f));f("cx_age_r",r.age/(r.mass+.01f));
        f("cx_min_l",l.mn);f("cx_min_r",r.mn);
        f("cx_max_l",l.mx);f("cx_max_r",r.mx);
        f("cx_pop_r",r.pop.mean());f("cx_pop_l",l.pop.mean());
        f("cx_dsd_l",l.dist.sd());f("cx_dsd_r",r.dist.sd());
        f("cx_hot_l",l.engagement/(l.mass+.01f));f("cx_hot_r",r.engagement/(r.mass+.01f));
        f("cx_pr_l",l.lprice/(l.mass+.01f));f("cx_pr_r",r.lprice/(r.mass+.01f));
        f("cx_avg_l",l.score.mean());f("cx_avg_r",r.score.mean());
    }
    f.prefix=0;
    f("cx_near_l",l.near);f("cx_near_r",r.near);f("cx_recent_l",l.near_recent);f("cx_recent_r",r.near_recent);
}
