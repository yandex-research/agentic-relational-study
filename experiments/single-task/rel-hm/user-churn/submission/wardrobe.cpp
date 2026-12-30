// Compare the mix of categories in recent sales with each user's past
// purchases. An example signal is that departments frequently purchased by
// the customer are now disproportionately popular. All the lookup tables
// are indexed by day; entries depend only on data through that day.
#include <cassert>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <omp.h>
using namespace std;
struct Tr {int day, cid, aid, pr, web;};
struct E {int cid, day, beg, qty;};
struct Art {int prod, ptype, group, patt, color, value, cc, dept, idx, ig, sect, gg, code, desc;};
struct I {float disc, daydisc, age, age_ch, popd, week, repeat, dup;};
struct Basket {float qty, web, disc, price, age, odd, rep;};
static constexpr int NG = 7;
static constexpr int S = 960;
struct Groups {int f[NG];};
struct Trend {float shortterm, longterm, speed;};
struct Day {Trend x[2][S];};
static const string group[] = {"sect","type","dept","code","pg","band","offer"};
static string names;
static int stride;
static inline Groups groups(Art a, Tr t, I v) {
    int band = t.pr<699?0:t.pr<999?1:t.pr<1299?2:t.pr<1699?3:t.pr<1999?4:t.pr<2499?5:t.pr<3499?6:7;
    int clearance = v.disc>=.3f?3:v.disc>=.15f?2:v.disc>.005f?1:0;
    int age = v.age<10?0:v.age<36?1:v.age<100?2:3;
    return {{a.sect, 70+a.ptype, 220+a.dept, 550+a.idx, 570+a.group, 610+band, 630+4*clearance+age}};
}

static constexpr int maxd = 400;
struct Summary {float ids[2][S];};
// trend computed from transactions no later than day d
static void build(Day* out, int n, const Tr* tr, const Art* art, const I* item) {
    vector<Summary> count(maxd+1);
    for (int p = 0;p<n;p++) {
        auto &t = tr[p];auto &u = count[t.day+1].ids[t.web];
        u[0]++;
        for (int k:groups(art[t.aid], t, item[p]).f) {assert(k<S);u[k]++;}
    }
    for (int d = 1;d<=maxd;d++)for (int c = 0;c<2;c++) {
        auto &a = count[d].ids[c];
        for (int i = 0;i<S;i++)a[i] += count[d-1].ids[c][i];
        auto &b = count[max(0, d-10)].ids[c], &l = count[max(0, d-80)].ids[c], &v = count[max(0, d-32)].ids[c];
        for (int i = 1;i<S;i++) {
            float rate10 = (a[i]-b[i]+10)/(a[0]-b[0]+3000);
            float rate80 = (a[i]-l[i]+65)/(a[0]-l[0]+19500);
            float liferate = (a[i]+60)/(a[0]+18000);
            float rateLast = (b[i]-v[i]+22)/(b[0]-v[0]+6600);
            out[d-1].x[c][i] = {logf(rate10/rate80), logf(rate10/liferate), logf(rate10/rateLast)};
        }
    }
}

static void aggregate(int start, int i, const E* ev, const Tr* tr, const Art* art, const I* item, const Basket* os, const Day* trend, float* row) {
    int k = 0;
    auto put = [&](const char* name, double x) {
        if (row)row[k] = float(x);else names += string(name)+" ";k++;
    };
    auto &ev0 = ev[i];int d = ev0.day;
    int n = i-start;
    float wt = 0;
    float now[NG] = {}, old[NG] = {}, nowl[NG] = {}, oldl[NG] = {}, speed[NG] = {}, recent[NG] = {};
    float cold = 0, hot = 0, reg = 0, fp = 0, fp100 = 0, low = 0, high = 0, low100 = 0, high100 = 0, ds = 0;
    float pop = 0, young = 0, old_p = 0, fresh = 0, week = 0;
    float counts[S] = {}, counts_recent[S] = {}, qprev = 0, qrecent = 0;
    float same[NG] = {}, sim[NG] = {}, srec[NG] = {};
    float cdisc = 0, cpr = 0, oq = 0, on = 0, tsale = 0, wt30 = 0, c0 = 0, c1 = 0, rstore = 0, rweb = 0;
    for (int j = start;j<=i;j++) {
        auto &e = ev[j];auto &o = os[j];int delta = d-e.day;
        float pw = expf(-delta/72.f);
        float q = e.qty;
        if (j!=i) {
            wt += pw; qprev += q; qrecent += q*pw;
            cdisc += o.disc*pw;cpr += o.price*pw;oq += q*pw;on += o.web*pw;
            float a = expf(-delta/21.f);tsale += o.disc*a;wt30 += a;
            if (o.web>.5f) {rweb += o.disc;c1++;}else{rstore += o.disc;c0++;}
        }
        for (int p = e.beg;p<e.beg+e.qty;p++) {
            auto &t = tr[p];auto &v = item[p];auto &a = art[t.aid];
            Groups g = groups(a, t, v);float u = 1/q;
            for (int m = 0;m<NG;m++) {
                int f = g.f[m];auto &stat = trend[d].x[t.web][f];
                if (j==i) {
                    now[m] += stat.shortterm*u;nowl[m] += stat.longterm*u;
                    same[m] += (counts[f]>0)*u;
                    sim[m] += counts[f]*u;
                    srec[m] += counts_recent[f]*u;
                }else{
                    counts[f]++;counts_recent[f] += pw;
                    old[m] += stat.shortterm*u;oldl[m] += stat.longterm*u;
                    speed[m] += stat.speed*u;recent[m] += stat.shortterm*pw*u;
                }
            }
            if (j==i)continue;
            // summer and winter-oriented wardrobe
            auto winter = trend[d].x[t.web][70+a.ptype].longterm;
            cold += u*(winter<-.6f);hot += u*(winter>.4f);
            fp += u*(v.disc<=.005f);fp100 += u*(v.disc<=.005f)*pw;
            low += u*(t.pr<850);low100 += u*(t.pr<850)*pw;
            high += u*(t.pr>=2400);high100 += u*(t.pr>=2400)*pw;
            ds += u*(v.disc>=.30f);reg += u*(v.disc<.30f);
            young += u*(v.age<20);old_p += u*(v.age>=120);
            fresh += u*(v.age<=30&&v.disc<=.005f);
            pop += u*logf(v.popd);week += u*logf(v.week);
        }
    }
    float z = max(n, 1);wt = max(wt, .0001f);
    for (int m = 0;m<NG;m++) {
        if (!row) {
            auto x = group[m];
             names += "w_now_"+x+" w_hist_"+x+" w_nowlong_"+x+" w_histlong_"+x+" w_speed_"+x+" w_recent_"+x+" w_recSim_"+x+" ";
            k += 7;
        }else{
            row[k++] = now[m];
            row[k++] = old[m]/z;
            row[k++] = nowl[m];
            row[k++] = oldl[m]/z;
            row[k++] = speed[m]/z;
            row[k++] = recent[m]/wt;
            row[k++] = srec[m]/max(qrecent, .0001f);
        }
    }
    put("w_cold", cold/z);
    put("w_hot", hot/z);
    put("w_full", fp/z);
    put("w_full_recent", fp100/wt);
    put("w_low", low/z);
    put("w_high", high/z);
    put("w_low_recent", low100/wt);
    put("w_high_recent", high100/wt);
    put("w_sales", ds/z);
    put("w_sales_n", ds);
    put("w_regular_n", reg);
    put("w_young", young/z);
    put("w_old", old_p/z);
    put("w_fresh", fresh/z);
    put("w_recent_pr", cpr/wt);
    put("w_recent_disc", cdisc/wt);
    put("w_recent_qty", oq/wt);
    put("w_recent_web", on/wt);
    put("w_disc21", tsale/max(wt30, .01f));
    put("w_storedisc", rstore/max(c0, 1.f));
    put("w_webdisc", rweb/max(c1, 1.f));
    if (row)assert(k==stride);else stride = k;
}

extern "C" const char* wardrobe(int ne, const E* e, const Tr* tr, const Art* a, const I* item, const Basket* os, float* out) {
    vector<Day> trend(maxd);
    if (!ne) {names.clear();aggregate(0, 0, e, tr, a, item, os, trend.data(), nullptr);return names.c_str();}
    build(trend.data(), e[ne-1].beg+e[ne-1].qty, tr, a, item);
    #pragma omp parallel for schedule(static)
    for (int i = 0;i<ne;i++) {
        if (i>0&&e[i-1].cid==e[i].cid)continue;
        for (int j = i;j<ne&&e[j].cid==e[i].cid;j++)aggregate(i, j, e, tr, a, item, os, trend.data(), out+size_t(j)*stride);
    }
    return names.c_str();
}
