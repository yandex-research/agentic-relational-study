// How typical is this customer's key for the audiences of the books they review?
// The ID space is nonuniform, with both very tight and very diffuse audiences.
void Data::extra_init() {
    support.resize(np);
    #pragma omp parallel for schedule(dynamic,2048)
    for(int p=0;p<np;p++){
        auto &s=support[p];
        int n=aud[p].n,j=0;
        F density=-1;
        for(int t=ppos[p];t<ppos[p+1];t++) {
            int i=pidx[t]; auto &r=rev[i]; if(r.d>D)continue;
            const auto &m=prox[i];int u=r.user;
            if(j==(n-1)/2)s.mid=u;
            if(j==n/4)s.lq=u;
            if(j==n*3/4)s.uq=u;
            if(j==n*9/10)s.upper=u;
            if(m.wide>density){s.mode=u;density=m.wide;}
            if(link[u].p==p){
                s.nlink++;s.cap=u;
                s.close+=link[u].weight>.65f;
                s.active+=D-r.d<91;
            }
            s.mx=u;
            j++;
        }
    }
}
void Data::extra(Add &f,int u) const {
    F md=1e9,qd=1e9,ud=1e9,up=1e9,mx=1e9,bn=1e9,cap=1e9,sz=1e9,gap=1e9,ts=1e9;
    F rel=0,fr=0,proportion=0,ntop=0,top=0,top1=0;
    int id=-1,amount=0;
    for(int i=upos[u];i<h[u].end;i++) {
        const auto &r=rev[i];auto &m=prox[i];int p=r.p;
        const auto &s=support[p];const auto &a=aud[p];
        md=min(md,F(abs(s.mid-u)));qd=min(qd,F(abs(s.uq-u)));ud=min(ud,F(abs(s.upper-u)));
        mx=min(mx,F(s.mx-u));bn=min(bn,F(abs(s.mode-u)));
        cap=min(cap,F(abs(s.cap-u)));
        ntop+=u==s.mx;
        amount+=s.uq<=u;
        F diff=abs(s.mode-u)/(a.n+.5f);sz=min(sz,diff);
        fr=max(fr,m.wide/(a.n+1.f));rel=max(rel,m.local/(s.nlink+1.f));
        F sim=m.local/(s.nlink+.5f)+m.wide/(a.n+1.f)+1.f/(1+diff);
        sim*=min(1.f,.4f+.025f*a.n);
        if(sim>top){top1=top;top=sim;id=p;}else top1=max(top1,sim);
        proportion=max(proportion,m.co_aff/(s.nlink+.25f));
        // density relative to the width of the product's audience
        up=min(up,(s.mx-u)/(1.f+a.n));
        gap=min(gap,F(abs(s.uq-u))/(1+a.n));
        ts=min(ts,F(abs(s.upper-u))/(1+s.nlink));
    }
    f("pat_md",md);f("pat_qd",qd);f("pat_ud",ud);f("pat_gap",gap);f("pat_ts",ts);
    f("pat_mode",bn);f("pat_max",mx);f("pat_cap",cap);f("pat_sz",sz);f("pat_rel",rel);f("pat_norm",up);
    f("pat_fr",fr);f("pat_prop",proportion);f("pat_top",ntop);f("pat_above",amount);
    f("pat_a",top);f("pat_b",top1);f("pat_score",top-top1);
    for(int j:{1,2}){
        f.prefix=j;
        int p=j==1?link[u].p:id;
        auto &s=support[p];auto &a=aud[p];
        f("pat_is",s.mx==u);f("pat_dist",abs(s.mode-u));f("pat_delta",s.mode-u);f("pat_p75",s.uq-u);
        f("pat_width",s.uq-s.lq);f("pat_up",s.mx-u);f("pat_n",s.nlink);f("pat_cnt",s.close);
        f("pat_pct",s.nlink/(1.f+a.n));f("pat_new",s.active);f("pat_fresh",s.active/(1.f+s.nlink));
    }
    f.prefix=0;
    // Multi-resolution features for readership interests, turnover,
    // recency and activity of a cohort (ID bands, not query batches).
    F sumw=0,bw=0,cur=0,cur2=0,nact=0,act=0,reg=0,frq=0;
    F c60=0,c30=0,c7=0,age0=0,age1=0,sales=0,cp=0,base=0;
    int j=1;
    for(int k:{12,48,192,768,2400}){
        f.prefix=k;
        for(;j<=k && u+j<nu;j++) {
            auto &o=link[u+j];if(o.p<0)continue;
            auto &a=aud[o.p];auto &s=support[o.p];auto &user=h[u+j];
            // Weight by how locally concentrated these reading interests are.
            F da=abs(s.mode-(u+j))/(1.f+a.n);
            F w=min(1.f,(o.weight+.1f)/(da*.4f+1.f));
            sumw+=w;bw+=1;cur+=w*(o.d<91);cur2+=(1-w)*(o.d<91);
            nact+=user.n91>0;act+=user.logn; reg+=user.regular;frq+=user.n==1;
            c7+=w*(o.d<8);c30+=w*(o.d<30);c60+=w*(o.d<60);
            age0+=w*o.d;age1+=w*log1pf(o.d);sales+=w*clipped(prd[o.p].price);
            cp+=w*sqrtf(s.nlink);base+=w*a.n91/(a.n+1.f);
        }
        if(k!=2400){
            f("pat_sum",sumw);f("pat_ctr",cur);f("pat_w7",c7);f("pat_w30",c30);f("pat_w60",c60);
            f("pat_age",age0/(sumw+.02f));f("pat_agel",age1/(sumw+.02f));
            f("pat_price",sales/(sumw+.02f));f("pat_strength",cp/(sumw+.02f));
        }
        f("pat_w",sumw/(bw+.01f));f("pat_f",cur/(sumw+.25f));f("pat_w2",cur2/(bw-sumw+.25f));
        f("pat_active",nact/(bw+1));f("pat_vol",bw);f("pat_spend",act/(bw+1));f("pat_one",frq/(bw+1));
        f("pat_reg",reg/(bw+1));f("pat_base",base/(sumw+.02f));
    }
    f.prefix=0;
}

// Frequency change, seasonality and activity regularity for high-rate users.
void Data::more_time(Add &f,int u) const {
    auto &a=h[u];int rec=a.last;
    F weeks[105]={},months[26]={},mprice[26]={},mdays[26]={};
    constexpr int scales[]={18,60,130,320};
    struct Smooth {
        F w=0,cp=0,rate=0,newp=0,style=0,ver=0,n=0,b=0,w2=0,adj=0,ld=0,ld2=0;
    };
    Smooth sm[4];
    int session=0,prev=-1,last7=-1;
    F DOW[7]={};
    int y1=0,y2=0,dy1=0,dy2=0;
    for(int i=a.end-1;i>=upos[u];){
        int d=D-rev[i].d;
        int count=0;
        F pc=0,ll=0,rr=0,v=0,newp=0;
        while(i>=upos[u] && rev[i].d==D-d){
            const auto &r=rev[i--];auto &p=prd[int(r.p)];
            pc+=clipped(p.price);ll+=log1pf(r.len);rr+=r.rating;v+=r.v;newp+=aud[int(r.p)].old-d<45;count++;
        }
        if(d>730)continue;
        weeks[d/7]+=count;months[d/30]+=count;mprice[d/30]+=pc;mdays[d/30]++;
        DOW[d%7]++;
        if(d<91 && prev>=0 && d-prev<=2)session++;
        if(d<91 && count>1)last7=d;
        if(d>=274 && d<366){y1+=count;dy1++;}
        if(d>=639 && d<=730){y2+=count;dy2++;}
        prev=d;
        for(int k=0;k<4;k++){
            auto &s=sm[k];
            F w=expf(-F(d-rec)/scales[k]);
            s.w+=w;s.w2+=w*w;s.n+=w*count;s.b+=w*min(3,count);s.adj+=w*log1pf(count);
            s.cp+=w*pc;s.rate+=w*rr;s.style+=w*ll;s.ver+=w*v;s.newp+=w*newp;
            s.ld+=w*d;s.ld2+=w*d*d;
        }
    }
    f("rx_1y",y1);f("rx_2y",y2);f("rx_d1y",dy1);f("rx_d2y",dy2);f("rx_sess",session);f("rx_multi",last7);
    for(int k=0;k<4;k++) {
        f.prefix=scales[k];
        auto &s=sm[k]; auto &base=sm[3];
        f("rx_cost",s.cp/s.n);f("rx_rating",s.rate/s.n);f("rx_len",s.style/s.n);f("rx_new",s.newp/s.n);
        f("rx_freq",s.n/s.w);f("rx_verified",s.ver/s.n);
        f("rx_eff",sq(s.w)/s.w2);f("rx_logbatch",s.adj/s.w);
        f("rx_batch",s.b/s.w);f("rx_delta",s.n/s.w-base.n/base.w);
        f("rx_day",s.w);f("rx_mu",s.n);f("rx_elapse",s.ld/s.w);
        f("rx_lag_sd",sqrtf(max(0.f,s.ld2/s.w-sq(s.ld/s.w))));
        f("rx_diffs",s.style/s.n-base.style/base.n);
        f("rx_diffp",s.cp/s.n-base.cp/base.n);
        f("rx_est",91*(s.n-.7f*s.n/s.w)/(scales[k]*(1-expf(-(a.first+2.f)/scales[k]))+10));
    }
    f.prefix=0;F mk=0,mass=0;
    for(auto x:DOW){mk=max(mk,x);mass+=x;}
    f("rx_mostdow",mk/mass);
    for(int k:{3,6,12}) {
        f.prefix=k;
        Stat w,m,md,mp;
        F maxwin=0,win=0,totalw=0,emp=0;
        for(int i=0;i<k;i++){m.push(months[i]);md.push(mdays[i]);mp.push(mprice[i]);emp+=months[i]<1;}
        for(int i=0;i<k*4;i++){
            w.push(weeks[i]);win+=weeks[i];if(i>=4)win-=weeks[i-4];maxwin=max(maxwin,win);totalw+=weeks[i];
        }
        f("rx_wmax",w.mx);f("rx_wsd",w.sd());f("rx_peak",maxwin);f("rx_peakshare",maxwin/(totalw+.1f));
        f("rx_max",m.mx);f("rx_min",m.mn);f("rx_cv",m.sd()/(m.mean()+.1f));
        f("rx_dmax",md.mx);f("rx_dmin",md.mn);f("rx_dcv",md.sd()/(md.mean()+.1f));
        f("rx_ltv_cv",mp.sd()/(mp.mean()+1.f));f("rx_empty",emp);
    }
    f.prefix=0;
}
