// Prefix-based market and calendar summaries. The arrays follow the schemas
// assembled in data.dynamic(). A Repeat corresponds to one transaction and
// Daily to one customer-day. 'style' pools colors with the same product code.
// Sales channels in all kernels are zero-based: store=0, web=1.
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
struct Order {float gap, web, daydisc, disc, spent, amt_day, odd, dups, days, active, age, member, last_sku, off10, off20, off25;};
struct I {float disc, daydisc, weekdisc, dup, repeat, agep, popweek;};
struct Market {int n = 0, dup = 0, repeat = 0, ret = 0, again = 0; double age = 0, qty = 0, freq = 0;};
struct Repeat {float sku, style, dept, type, cat, risk, dup, dupch, again, qty, frequency, prev;};

// Track how often other shoppers came back for the article or similar items.
// A contribution is made once its 7-day window is fully observed, not before.
extern "C" void markets(int ne, const int* perm, const E* ev, const Art* art, const Tr* tr, const I* item, const Order* os, Repeat* out) {
    const int sizes[] = {106000, 55000, 400, 200, 70};
    vector<Market> tab[5];for (int i = 0;i<5;i++)tab[i].resize(sizes[i]*2);
    int train = 0;
    for (int q = 0;q<ne;q++) {
        int target = perm[q];
        int today = ev[target].day;
        while (train<ne&&ev[perm[train]].day+7<=today) {
            int j = perm[train++];auto &e = ev[j];auto &o = os[j];
            bool again = j+1<ne&&ev[j+1].cid==e.cid&&ev[j+1].day<=e.day+7;
            for (int i = e.beg;i<e.beg+e.qty;i++) {
                auto &r = tr[i];auto &a = art[r.aid];auto &v = item[i];
                // each article, even if bought in multiple sizes, is one example
                bool dupe = false;
                if (v.dup>1)for (int p = e.beg;p<i;p++)dupe|=(tr[p].aid==r.aid);
                if (dupe)continue;
                bool rep = false;
                if (again)for (int p = ev[j+1].beg;p<ev[j+1].beg+ev[j+1].qty;p++)rep|=(tr[p].aid==r.aid);
                int f[5] = {r.aid, a.prod, a.dept, a.ptype, a.sect};
                for (int l = 0;l<5;l++) {
                    assert(f[l]<sizes[l]);
                    Market &m = tab[l][2*f[l]+r.web];
                    m.n++;
                    m.dup += v.dup>1;
                    m.repeat += v.repeat>0;
                    m.ret += rep;
                    m.again += again;
                    m.age += o.age;m.qty += logf(e.qty);m.freq += log1pf(o.days);
                }
            }
        }
        auto &e = ev[target];
        for (int p = e.beg;p<e.beg+e.qty;p++) {
            auto &r = tr[p];auto &a = art[r.aid];auto &v = out[p];
            int f[5] = {r.aid, a.prod, a.dept, a.ptype, a.sect};
            float baseline = r.web?.022f:.011f;
            float rr[5], dup[5], sm[5];
            // Beta smoothing from coarse to fine: use the average of
            // department/type as the prior for a product, then that as
            // prior for its specific colorway.
            int weights[] = {120, 150, 300, 300, 300};
            for (int l = 4;l>=0;l--) {
                auto &m = tab[l][2*f[l]+r.web];
                float w = weights[l];
                float prior = l==0?sm[1]:l==1?(sm[2]+sm[3])*.5f:baseline;
                float dp = l==0?dup[1]:l==1?(dup[2]+dup[3])*.5f:r.web?.1f:.04f;
                rr[l] = (m.ret+baseline*50)/(m.n+50);
                sm[l] = (m.ret+prior*w)/(m.n+w);
                dup[l] = (m.dup+dp*20)/(m.n+20);
                if (l==1) {
                    v.again = (m.again+22.)/(m.n+100.);v.qty = (m.qty+16.)/(m.n+10.);
                    v.frequency = (m.freq+10.)/(m.n+10.);
                    v.prev = (m.repeat+1.)/(m.n+20.);
                }
            }
            v.sku = rr[0];
            v.style = rr[1];
            v.dept = sm[2];
            v.type = sm[3];
            v.cat = sm[4];
            v.risk = sm[0];
            v.dup = dup[0];
            v.dupch = dup[1];
        }
    }
}

static string names;
static int stride;
struct Calendar {float tot[2], vol[2], discount[2], pr[2], qty[2], base[2];};
struct Daily {
    float risk = 0, qty = 0, nsku = 0, dup = 0, style = 0, coup = 0, vouch = 0, irregular = 0, price = 0, off10 = 0, off20 = 0, off25 = 0, off15 = 0, atlist = 0;
    float popular = 0, prev = 0, volume = 0, bargain = 0, relqty = 0;
};
// Look for the repeated 400-cent increment in discount totals.
static inline int vp(int x) {return x>=398&&(x+2)%400<=4;}

void aggregate(int i, int start, const E* ev, const Tr* tr, const I* item, const Order* os, const Repeat* rep, const Calendar* cal, Daily* all, float* row) {
    int k = 0;
    auto put = [&](const char* name, double x) {
        if (row)row[k] = float(x);else names += string(name)+" ";k++;
    };
    const auto &e = ev[i];int d = e.day;
    const auto &o = os[i];
    Daily &s = all[i];
    int ch = o.web>=.5f;
    float q = e.qty;
    float minr = 1, maxr = 0, sku = 0, style = 0, dept = 0, type = 0, cat = 0, dupmx = 0, dups = 0, again = 0, freq = 0, prm = 0, riskfresh = 0, dupfresh = 0, atyp = 0;
    float tag = 0, tag2 = 0, doffmx = 0, doffmn = 1, d10 = 0, d15 = 0, d20 = 0, d25 = 0, d30 = 0, clearance = 0, cost = 0, vch = 0;
    int odd = 0;
    for (int j = e.beg;j<e.beg+e.qty;j++) {
        const auto &v = item[j];const auto &r = rep[j];const auto &t = tr[j];
        float w = 1.f/v.dup;
        minr = min(minr, r.risk);maxr = max(maxr, r.risk);
        sku += r.sku*w;style += r.style*w;dept += r.dept*w;type += r.type*w;cat += r.cat*w;
        dupmx = max(dupmx, r.dup);dups += r.dupch*w;
        s.dup += r.dup*w;s.risk += r.risk*w;s.nsku += w;
        again += r.again*w;freq += r.frequency*w;prm += r.qty*w;s.prev += r.prev*w;
        if (!v.repeat) {riskfresh += r.risk*w;dupfresh += r.dup*w;}
        atyp += r.risk*(v.dup==1)*(v.repeat==0);
        int price = t.pr;
        int orig = roundf(t.pr/(1-v.disc));int today = roundf(t.pr/(1-v.daydisc));
        auto posted = [](int x) {return (x%100==99||(x>=9900&&x%100==0));};
        bool list = posted(price);
        tag += posted(orig)/q;tag2 += posted(today)/q;
        doffmx = max(doffmx, v.daydisc);doffmn = min(doffmn, v.daydisc);
        d10 += (abs(v.daydisc-.10f)<.002f)/q;d15 += (abs(v.daydisc-.15f)<.002f)/q;
        d20 += (abs(v.daydisc-.20f)<.002f)/q;
        d25 += (abs(v.daydisc-.25f)<.002f)/q;
        d30 += (abs(v.daydisc-.30f)<.002f)/q;
        clearance += (today<.93*orig)/q;cost += today;
        if (!list)odd++;
        // Fingerprint percentage discounts even on markdowns
        if ((price+1)%90==0&&price>=89)s.off10 += 1/q;
        if ((price+1)%85==0&&price>=84)s.off15 += 1/q;
        if ((price+1)%80==0&&price>=79)s.off20 += 1/q;
        if ((price+1)%75==0&&price>=74)s.off25 += 1/q;
        if (!list&&(price+1)%5!=0)s.irregular += 1/q;
        if (list)s.atlist += 1/q;
        if (abs(v.daydisc-.1f)<.002f||abs(v.daydisc-.15f)<.002f||abs(v.daydisc-.2f)<.002f||abs(v.daydisc-.25f)<.002f)s.coup += 1/q;
        if (!list)vch += today-price;
        s.popular += logf(v.popweek)/q;
    }
    float n = max(1.f, s.nsku), r = s.risk/n;
    put("r_min", minr);
    put("r_max", maxr);
    put("r_sku", sku/n);
    put("r_style", style/n);
    put("r_type", type/n);
    put("r_dept", dept/n);
    put("r_section", cat/n);
    put("r_base", r);
    put("r_sum", s.risk);
    put("r_fresh", riskfresh);
    put("r_single", atyp);
    put("r_dup", s.dup/n);
    put("r_dupmax", dupmx);
    put("r_dupsty", dups/n);
    put("r_freshdup", dupfresh);
    put("r_dup_delta", o.dups-s.dup);
    put("r_again", again/n);
    put("r_freq", freq/n);
    put("r_qty", prm/n);
    put("r_repeat", s.prev/n);
    put("d_range", doffmx-doffmn);
    put("d_min", doffmn);
    put("d_max", doffmx);
    put("d_10", d10);
    put("d_15", d15);
    put("d_20", d20);
    put("d_25", d25);
    put("d_30", d30);
    put("clearance", clearance);
    put("d_tag", tag);
    put("d_tag2", tag2);
    put("d_list", s.atlist);
    put("d_coupon", s.coup);
    put("d_90", s.off10);
    put("d_85", s.off15);
    put("d_80", s.off20);
    put("d_75", s.off25);
    put("d_misc", s.irregular);
    s.vouch = vp(o.amt_day)||vp(vch);s.price = o.spent/q;
    put("d_voucher", s.vouch);
    put("d_vamt", s.vouch?o.amt_day:0);
    put("d_est", cost);
    put("d_odd_sum", vch);
    s.volume = cal[d].vol[ch];
    s.bargain = cal[d].discount[ch];
    s.relqty = q/cal[d].qty[ch];
    put("cal_volume", s.volume);
    put("cal_promo", s.bargain);
    put("cal_qty_rel", s.relqty);
    put("cal_pr_rel", s.price/cal[d].pr[ch]);
    int cnt = i-start;
    // frequency conditional on opportunity to buy in each channel. Time advances
    // in units of shopping demand, stopping while physical stores were closed.
    float dec28[2] = {}, dec90[2] = {}, dec180[2] = {}, spent[2] = {}, qty[2] = {}, num[2] = {}, dt[2] = {500, 500}, first[2] = {};
    float cvol = 0, cpromo = 0, chot = 0, cprice = 0, crisk = 0, cdup = 0, cdup2 = 0, uniq = 0, ccoup = 0, cvch = 0, cirr = 0, coff10 = 0, coff25 = 0, coff20 = 0, coff15 = 0, afreq = 0;
    float vtime = 500, vsum = 0, vdays = 0, lastdisc = 500, dsum = 0, tiny = 0, big = 0, act90 = 0;
    int nrep = 0, nrep7 = 0, nrep30 = 0, nret7 = 0, nret30 = 0, nret12 = 0, nfast = 0, nshort = 0, nsame = 0, nchange = 0, nbatch = 0, nfrom[2] = {};
    float gaps[400];float totalday = 0, life7 = 0, life14 = 0;
    for (int j = i-1;j>=start;j--) {
        auto &a = ev[j];auto &b = os[j];auto &m = all[j];
        int c = b.web>=.5f;int prevd = a.day;
        int g = ev[j+1].day-a.day;int delta = d-prevd;
        gaps[i-j-1] = g;totalday += g;
        float opportunity = max(.1f, cal[d].tot[c]-cal[prevd].tot[c]);
        dt[c] = min(dt[c], opportunity);first[c] = max(first[c], opportunity);
        dec28[c] += expf(-opportunity/28);
        dec90[c] += expf(-opportunity/90);
        dec180[c] += expf(-opportunity/180);
        num[c]++;spent[c] += b.spent;qty[c] += a.qty;
        cvol += m.volume;
        cpromo += m.bargain;
        chot += m.popular;
        cprice += m.price;
        crisk += m.risk;
        cdup += m.dup;
        uniq += m.nsku;cdup2 += b.dups;ccoup += m.coup;cvch += m.vouch;cirr += m.irregular;
        coff10 += m.off10;coff15 += m.off15;coff20 += m.off20;coff25 += m.off25;
        tiny += a.qty==1;big += a.qty>6;
        if (m.vouch&&vtime>400) {vtime = delta;vsum = o.spent+spent[0]+spent[1]-b.spent;vdays = i-j;}
        if (m.coup>.5f&&lastdisc>400)lastdisc = delta;
        dsum += b.amt_day;
        bool repurchase = os[j+1].last_sku>0;
        nfrom[c]++;
        nrep += repurchase;
        nrep7 += repurchase&&g<=7;
        nrep30 += repurchase&&g<=30;
        nret7 += g<=7;nret30 += g<=30;nret12 += g<=12;
        nfast += g<=3;nshort += g<=2&&repurchase;
        nsame += g<=14&&c==(os[j+1].web>=.5f);nchange += g<=14&&c!=(os[j+1].web>=.5f);
        nbatch += g>=15;
        act90 += delta<=90&&g>7;
        life7 += min(g, 7);life14 += min(g, 14);
        afreq += m.relqty;
    }
    auto &c = cal[d];
    put("a_freq28", dec28[0]+dec28[1]);
    put("a_freq90", dec90[0]+dec90[1]);
    put("a_freq180", dec180[0]+dec180[1]);
    put("a_web90", dec90[1]);
    put("a_store90", dec90[0]);
    put("a_web28", dec28[1]);
    put("a_store28", dec28[0]);
    put("a_webgap", dt[1]);
    put("a_storegap", dt[0]);
    put("a_lastchgap", dt[ch]);
    put("a_rate_store",(num[0]+.25f)/(c.tot[0]+30));
    put("a_rate_web",(num[1]+.25f)/(c.tot[1]+30));
    put("a_rate",(num[0]+.25f)/(c.tot[0]+30)+(num[1]+.25f)/(c.tot[1]+30));
    put("a_storeqty", qty[0]/max(1.f, num[0]));
    put("a_webqty", qty[1]/max(1.f, num[1]));
    put("a_storespent", spent[0]/max(1.f, num[0]));
    put("a_webspent", spent[1]/max(1.f, num[1]));
    float z = max(1, cnt);
    put("a_vol", cvol/z);
    put("a_promo", cpromo/z);
    put("a_qrel", afreq/z);
    put("a_hot", chot/z);
    put("a_relgap", o.gap/(1+totalday/z));
    put("a_risk", crisk/z);
    put("a_risk_item", crisk/max(1.f, uniq));
    put("a_dup", cdup/z);
    put("a_dup_delta",(cdup2-cdup)/z);
    put("a_tiny", tiny/z);
    put("a_big", big/z);
    put("a_coup", ccoup/z);
    put("a_vouch", cvch/z);
    put("a_vouchers", cvch);
    put("a_vtime", vtime);
    put("a_vsum", vsum);
    put("a_vdays", vdays);
    put("a_coupon_gap", lastdisc);
    put("a_dsum", dsum);
    put("a_irr", cirr/z);
    put("a_d10", coff10/z);
    put("a_d15", coff15/z);
    put("a_d20", coff20/z);
    put("a_d25", coff25/z);
    put("a_rep", nrep/z);
    put("a_rep7", nrep7/z);
    put("a_rep30", nrep30/z);
    put("a_reptot", nrep);
    put("a_rep_rate",(nrep7+.2f)/(nret7+1.f));
    put("a_nonrep", nret7-nrep7);
    put("a_nonrep_rate",(nret7-nrep7+.5f)/(cnt+3.f));
    put("a_short", nshort);
    put("a_nfast", nfast);
    put("a_same", nsame);
    put("a_change", nchange);
    put("a_nchange", nchange/z);
    put("a_nbatch", nbatch);
    put("a_nret12", nret12);
    put("a_act90", act90);
    put("a_life7", life7/z);
    put("a_life14", life14/z);
    put("a_rep_risk",(nrep7+.5f)/(crisk+.5f));
    sort(gaps, gaps+cnt);
    put("gap25", cnt?gaps[cnt/4]:500);
    put("gap50", cnt?gaps[cnt/2]:500);
    put("gap75", cnt?gaps[cnt*3/4]:500);
    put("gap_exmax", cnt>1?(totalday-gaps[cnt-1])/(cnt-1):500);
    if (row)assert(k==stride);else stride = k;
}

extern "C" const char* dynamics(int ne, const E* e, const Tr* tr, const I* item, const Order* os, const Repeat* rep, const Calendar* cal, float* out) {
    if (!ne) {Daily s;names.clear();aggregate(0, 0, e, tr, item, os, rep, cal,&s, nullptr);return names.c_str();}
    vector<Daily> seq(ne);
    #pragma omp parallel for schedule(static)
    for (int i = 0;i<ne;i++) {
        if (i>0&&e[i-1].cid==e[i].cid)continue;
        for (int j = i;j<ne&&e[j].cid==e[i].cid;j++)aggregate(j, i, e, tr, item, os, rep, cal, seq.data(), out+size_t(j)*stride);
    }
    return names.c_str();
}
