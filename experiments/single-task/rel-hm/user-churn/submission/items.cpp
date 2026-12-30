// Each row of Tr is one item purchased; each E is a range of Tr rows
// comprising the same customer's purchases on a day. Item is assembled by
// two chronological passes grouped by article and product code, followed
// by a scan of the customer's own purchases. Age is in days. Discounts are
// estimated as fractional reductions from various observed reference prices.
#include <vector>
#include <string>
#include <unordered_map>
#include <algorithm>
#include <cmath>
#include <cassert>
#include <omp.h>
using namespace std;

struct Tr {int day, cid, aid, pr, web;};
struct E {int cid, day, beg, qty;};
struct Art {int prod, ptype, group, patt, color, value, cc, dept, idx, ig, sect, gg, code, desc;};
struct Cust {int fn, act, member, news, age, count, pc;};
struct Prev {float days, rec90, gap, pr, duplicates, nart, web, freq100, p_web;};
// item attributes (as of the day of the purchase)
#define IFIELDS "agep age_ch age_style since_sale sameprice disc daydisc weekdisc modedisc relpr pop popd popweek popmonth popch popchw popstyle p_web aud_age aud_fn aud_new aud_freq aud_rate aud_nitem aud_dup aud_prev aud_again trend trend_d repeat repeat_style repeat_gap repeats dup"
struct Item {
    float agep, age_ch, age_style, since_sale, sameprice, disc, daydisc, weekdisc, modedisc, relpr, pop, popd, popweek, popmonth, popch, popchw, popstyle, p_web, aud_age, aud_fn, aud_new, aud_freq, aud_rate, aud_nitem, aud_dup, aud_prev, aud_again, trend, trend_d, repeat, repeat_style, repeat_gap, repeats, dup;
};
static_assert(sizeof(Item)==34*sizeof(float));
static inline float ratio(float numer, float denom) {return numer/max(1.f, denom);}

// Updating statistics for a product's or SKU's audience
struct Audience {
    int n = 0, web = 0, newc = 0, act = 0;
    double age = 0, freq = 0, rate = 0, qty = 0, dup = 0, prev = 0, again = 0;
    int mature = 0;
    void add(const E& ev, const Prev& u, const Cust& c, int online) {
        n++;web += online;
        age += c.age>0?c.age:35;
        newc += u.days==0;act += c.act;
        freq += log1pf(u.days);rate += log1pf(u.freq100);
        qty += logf(ev.qty);dup += u.duplicates>0;prev += u.gap<=7;
    }
};

extern "C" const char* itemnames() {return IFIELDS;}

extern "C" void by_item(int sty, int ng, const int* starts, const int* perm, const Tr* tr, const int* ei, const E* e, const Prev* prev, const Cust* cust, Item* out) {
    // perm is sorted by group then day. Calculate each day's features using data <= day only.
    #pragma omp parallel for schedule(dynamic,32)
    for (int group = 0;group<ng;group++) {
        int a = starts[group], end = starts[group+1];
        int firstd = tr[perm[a]].day, firstc[2] = {999, 999}, lastd = -500;
        int mx = 0, cmx[2] = {}, cnt[2] = {}, cnt7[2] = {}, mode[2] = {}, nmode[2] = {}, p7 = a, p28 = a, past = a;
        double sumpr[2] = {};
        unordered_map<int, int> prices[2], dayprices[2];
        int dailymax[2][400] = {{},{}};
        Audience aud;
        for (int i = a, j;i<end;i = j) {
            int d = tr[perm[i]].day;
            assert(d>=0&&d<400);
            dayprices[0].clear();dayprices[1].clear();
            for (j = i;j<end&&tr[perm[j]].day==d;j++) {
                int p = perm[j];
                const Tr &r = tr[p];
                if (sty)continue;
                int c = r.web;
                firstc[c] = min(firstc[c], d);
                cnt[c]++;cnt7[c]++;sumpr[c] += r.pr;
                mx = max(mx, r.pr);cmx[c] = max(cmx[c], r.pr);
                dailymax[c][d] = max(dailymax[c][d], r.pr);
                dayprices[c][r.pr]++;
                int n = ++prices[c][r.pr];
                if (n>nmode[c]||(n==nmode[c]&&mode[c]<r.pr)) {nmode[c] = n;mode[c] = r.pr;}
                aud.add(e[ei[p]], prev[ei[p]], cust[r.cid], c);
            }
            if (sty) {
                for (int l = i;l<j;l++) {
                    Item &v = out[perm[l]];
                    v.age_style = d-firstd;v.popstyle = j-a;
                }
                continue;
            }
            // Return propensity from buyers whose 7-day window is in the past
            while (past<i&&tr[perm[past]].day+7<=d) {
                int ip = ei[perm[past]];int dd = e[ip].day;
                aud.mature++;
                aud.again += (e[ip+1].cid==e[ip].cid&&e[ip+1].day<=dd+7);
                past++;
            }
            while (tr[perm[p7]].day<=d-7) {cnt7[tr[perm[p7]].web]--;p7++;}
            while (tr[perm[p28]].day<=d-28)p28++;
            int wm[2] = {};
            for (int c = 0;c<=1;c++)for (int k = max(d-6, firstd);k<=d;k++)wm[c] = max(wm[c], dailymax[c][k]);
            for (int l = i;l<j;l++) {
                int p = perm[l];
                const Tr &r = tr[p];
                int c = r.web;
                Item &v = out[p];
                v.agep = d-firstd;v.age_ch = d-firstc[c];v.since_sale = d-lastd;
                v.disc = 1-ratio(r.pr, mx);
                v.daydisc = 1-ratio(r.pr, dailymax[c][d]);
                v.weekdisc = 1-ratio(r.pr, wm[c]);
                v.modedisc = 1-ratio(r.pr, mode[c]);
                v.relpr = r.pr*double(cnt[c])/sumpr[c];
                v.sameprice = ratio(dayprices[c][r.pr], j-i);
                v.pop = j-a;
                v.popd = j-i;
                v.popweek = j-p7;
                v.popmonth = j-p28;
                v.popch = cnt[c];
                v.popchw = cnt7[c];
                v.p_web = (aud.web+2.8f)/(aud.n+4.f);
                v.aud_age = (aud.age+35*6)/(aud.n+6);
                v.aud_fn = (aud.act+4.4f)/(aud.n+10.f);
                v.aud_new = (aud.newc+2.f)/(aud.n+10.f);
                v.aud_freq = aud.freq/aud.n;v.aud_rate = aud.rate/aud.n;
                v.aud_nitem = aud.qty/aud.n;
                v.aud_dup = (aud.dup+1.5f)/(aud.n+10.f);
                v.aud_prev = (aud.prev+2.2f)/(aud.n+10.f);
                v.aud_again = (aud.again+12.f)/(aud.mature+50.f);
                v.trend = (j-p7+3.f)/(j-p28+12.f);v.trend_d = (j-i+1.f)/(j-p7+7.f);
            }
            lastd = d;
        }
    }
}

static string names;
static int stride;
static inline bool near(float x, float y) {return abs(x-y)<0.002f;}

// Summarize a customer's interactions with a category
struct Visits {
    int last = -500, n = 0, days = 0, within = 0;
    void add(int d) {
        n++;
        if (last!=d) {days++;within = 0;last = d;}within++;
    }
};
struct History {
    unordered_map<int, Visits> sku, style, ptype, dept, section, grp, idx, color;
    int num = 0, uniq = 0, uqprod = 0, uqtyp = 0, uqidx = 0;
    double psq = 0, tsq = 0, isq = 0;
};

struct Summary {
    float age = 0, age_min = 500, age_max = 0, ch_age = 0, agep = 0, new7 = 0, gap = 0, old = 0;
    float disc = 0, disc_max = -1, disc_min = 2, daydisc = 0, weekdisc = 0, modedisc = 0, relpr = 0, pr = 0, sale = 0, dayoff = 0, only = 0, amt = 0, amt_day = 0;
    float off10 = 0, off15 = 0, off20 = 0, off25 = 0, off30 = 0, off50 = 0, other = 0, alloff = 0;
    float pop = 0, popmin = 1e7, popmax = 0, popd = 0, pop7 = 0, pop28 = 0, popch = 0, popchw = 0, popstyle = 0, trend = 0, trendd = 0, sp = 0, web = 0;
    float audage = 0, audfn = 0, audnew = 0, audfreq = 0, audrate = 0, audqty = 0, auddup = 0, audprev = 0, audagain = 0;
    float asim = 0, psim = 0, tsim = 0, dsim = 0, ssim = 0, isim = 0, tscore = 0, dscore = 0, sscore = 0, iscore = 0, csim = 0;
    float agap = 500, pgap = 500, tgap = 500, dgap = 500, sgap = 500, igap = 500, alast = 0, plast = 0, an = 0, pn = 0;
    float apparel = 0, dress = 0, lower = 0, upper = 0, foot = 0, under = 0, acc = 0, swim = 0, black = 0, plain = 0;
    float pdups = 0, tdups = 0, adups = 0, dups2 = 0;
    float code = 0, desc = 0;
};

void aggregate(int i, int start, const Tr* tr, const E* e, const Art* art, Item* item, Summary* seq, History& hist, float* row) {
    int k = 0;
    auto put = [&](const char* name, double x) {
        if (row)row[k] = float(x);else names += string(name)+" ";k++;
    };
    const E &ev = e[i];int d = ev.day;
    int prevd = i>start?e[i-1].day:-999;
    float q = ev.qty;
    Summary &s = seq[i];
    float histqty = max(1, hist.num);
    for (int p = ev.beg;p<ev.beg+ev.qty;p++) {
        const Tr &r = tr[p];
        const Art &a = art[r.aid];
        Item &v = item[p];
        s.age += log1pf(v.agep)/q;
        s.ch_age += log1pf(v.age_ch)/q;
        s.agep += log1pf(v.age_style)/q;
        s.age_min = min(s.age_min, v.agep);s.age_max = max(s.age_max, v.agep);
        s.new7 += (v.agep<7)/q;s.gap += log1pf(v.since_sale)/q;s.old += (v.agep>=60)/q;
        s.disc += v.disc/q;
        s.disc_max = max(s.disc_max, v.disc);
        s.disc_min = min(s.disc_min, v.disc);
        s.daydisc += v.daydisc/q;
        s.weekdisc += v.weekdisc/q;
        s.modedisc += v.modedisc/q;
        s.relpr += v.relpr/q;
        s.pr += r.pr/q;
        s.sale += (v.disc>.005f)/q;s.dayoff += (v.daydisc>.005f)/q;
        int amt = roundf(r.pr*v.disc/(1.f-v.disc));
        int amt_day = roundf(r.pr*v.daydisc/(1.f-v.daydisc));
        s.amt += amt;s.amt_day += amt_day;
        s.only += (v.popd==1)/q;
        if (v.disc>.005f) {
            s.alloff += 1/q;
            if (near(v.disc, .1f))s.off10 += 1/q;
            else if (near(v.disc, .15f))s.off15 += 1/q;
            else if (near(v.disc, .2f))s.off20 += 1/q;
            else if (near(v.disc, .25f))s.off25 += 1/q;
            else if (near(v.disc, .3f))s.off30 += 1/q;
            else if (near(v.disc, .5f))s.off50 += 1/q;
            else s.other += 1/q;
        }
        s.pop += logf(v.pop)/q;
        s.popmin = min(s.popmin, v.pop);
        s.popmax = max(s.popmax, v.pop);
        s.popd += logf(v.popd)/q;
        s.pop7 += logf(v.popweek)/q;
        s.pop28 += logf(v.popmonth)/q;
        s.popch += logf(v.popch)/q;
        s.popchw += logf(v.popchw)/q;
        s.popstyle += logf(v.popstyle)/q;
        s.web += v.p_web/q;
        s.sp += v.sameprice/q;
        s.trend += v.trend/q;
        s.trendd += v.trend_d/q;
        s.audage += v.aud_age/q;
        s.audfn += v.aud_fn/q;
        s.audnew += v.aud_new/q;
        s.audfreq += v.aud_freq/q;
        s.audrate += v.aud_rate/q;
        s.audqty += v.aud_nitem/q;
        s.auddup += v.aud_dup/q;
        s.audprev += v.aud_prev/q;
        s.audagain += v.aud_again/q;
        Visits &x = hist.sku[r.aid], &y = hist.style[a.prod], &z = hist.ptype[a.ptype], &b = hist.dept[a.dept], &w = hist.section[a.sect], &m = hist.idx[a.idx],&col = hist.color[a.color];
        v.repeat = x.n>0;
        v.repeat_style = y.n>0;
        v.repeat_gap = x.n?d-x.last:500;
        v.repeats = x.n;
        s.asim += v.repeat/q;
        s.psim += v.repeat_style/q;
        s.tsim += (z.n>0)/q;
        s.dsim += (b.n>0)/q;
        s.ssim += (w.n>0)/q;
        s.isim += (m.n>0)/q;
        s.csim += (col.n>0)/q;
        s.tscore += z.n/histqty/q;
        s.dscore += b.n/histqty/q;
        s.sscore += w.n/histqty/q;
        s.iscore += m.n/histqty/q;
        s.agap = min(s.agap, float(d-x.last));
        s.pgap = min(s.pgap, float(d-y.last));
        s.tgap = min(s.tgap, float(d-z.last));
        s.dgap = min(s.dgap, float(d-b.last));
        s.sgap = min(s.sgap, float(d-w.last));s.igap = min(s.igap, float(d-m.last));
        s.alast += (prevd==x.last)/q;
        s.plast += (prevd==y.last)/q;
        s.an += x.n/q;
        s.pn += y.n/q;
        s.dress += (a.group==6)/q;
        s.lower += (a.group==7)/q;
        s.upper += (a.group==8)/q;
        s.foot += (a.group==13)/q;
        s.under += (a.group==17||a.group==14)/q;
        s.acc += (a.group<=2)/q;s.swim += (a.group==16)/q;
        s.code += a.code/q;s.desc += a.desc/q;
    }
    auto simpson = [](double ss, double tot) {return (ss-tot)/max(1., tot*(tot-1));};
    put("prev_nart", hist.uniq);
    put("prev_nstyle", hist.uqprod);
    put("prev_ntypes", hist.uqtyp);
    put("prev_nidx", hist.uqidx);
    put("uniq_pct", hist.uniq/histqty);
    put("uniq_style_pct", hist.uqprod/histqty);
    put("uniq_type_pct", hist.uqtyp/histqty);
    put("hhi_types", simpson(hist.tsq, hist.num));
    put("hhi_style", simpson(hist.psq, hist.num));
    put("hhi_idx", simpson(hist.isq, hist.num));
    for (int p = ev.beg;p<ev.beg+ev.qty;p++) {
        const Tr &r = tr[p];const Art &a = art[r.aid];
        Visits &x = hist.sku[r.aid],&y = hist.style[a.prod],&z = hist.ptype[a.ptype],&m = hist.idx[a.idx];
        hist.uniq += !x.n;hist.uqprod += !y.n;hist.uqtyp += !z.n;hist.uqidx += !m.n;
        hist.psq += 2*y.n+1;hist.tsq += 2*z.n+1;hist.isq += 2*m.n+1;
        x.add(d);
        y.add(d);
        z.add(d);
        m.add(d);
        hist.dept[a.dept].add(d);
        hist.section[a.sect].add(d);
        hist.color[a.color].add(d);
        hist.num++;
    }
    for (int p = ev.beg;p<ev.beg+ev.qty;p++) {
        const Tr &r = tr[p];const Art &a = art[r.aid];
        int n = hist.sku[r.aid].within;
        item[p].dup = n;
        s.dups2 += (n==2)/q;
        s.adups += (n>1)/q;
        s.pdups += (hist.style[a.prod].within>1)/q;
        s.tdups += (hist.ptype[a.ptype].within>1)/q;
    }
    put("life_nart", hist.uniq);
    put("life_nstyle", hist.uqprod);
    put("life_ntypes", hist.uqtyp);
    put("life_nidx", hist.uqidx);
    put("life_style_pct", float(hist.uqprod)/hist.num);
    put("life_type_pct", float(hist.uqtyp)/hist.num);
    put("sku_age", s.age);
    put("sku_age_min", s.age_min);
    put("sku_age_max", s.age_max);
    put("ch_age", s.ch_age);
    put("style_age", s.agep);
    put("sku_new", s.new7);
    put("sku_old", s.old);
    put("sku_last", s.gap);
    put("disc", s.disc);
    put("disc_max", s.disc_max);
    put("disc_min", s.disc_min);
    put("disc_range", s.disc_max-s.disc_min);
    put("daydisc", s.daydisc);
    put("weekdisc", s.weekdisc);
    put("modedisc", s.modedisc);
    put("relpr", s.relpr);
    put("off10", s.off10);
    put("off15", s.off15);
    put("off20", s.off20);
    put("off25", s.off25);
    put("off30", s.off30);
    put("off50", s.off50);
    put("off_other", s.other);
    put("sale", s.sale);
    put("dayoff", s.dayoff);
    put("amt", s.amt);
    put("amt_day", s.amt_day);
    put("vouch", int(s.amt)%500==0&&s.amt>0);
    put("vouchday", int(s.amt_day)%500==0&&s.amt_day>0);
    put("pop", s.pop);
    put("popmin", s.popmin);
    put("popmax", s.popmax);
    put("popd", s.popd);
    put("pop7", s.pop7);
    put("pop28", s.pop28);
    put("popch", s.popch);
    put("popchw", s.popchw);
    put("popstyle", s.popstyle);
    put("only", s.only);
    put("sku_web", s.web);
    put("same_price", s.sp);
    put("trend7", s.trend);
    put("trendd", s.trendd);
    put("aud_age", s.audage);
    put("aud_fn", s.audfn);
    put("aud_new", s.audnew);
    put("aud_freq", s.audfreq);
    put("aud_rate", s.audrate);
    put("aud_qty", s.audqty);
    put("aud_dup", s.auddup);
    put("aud_prev", s.audprev);
    put("aud_again", s.audagain);
    put("rep_sku", s.asim);
    put("rep_style", s.psim);
    put("rep_type", s.tsim);
    put("rep_dep", s.dsim);
    put("rep_sect", s.ssim);
    put("rep_idx", s.isim);
    put("rep_color", s.csim);
    put("sim_type", s.tscore);
    put("sim_dep", s.dscore);
    put("sim_sect", s.sscore);
    put("sim_idx", s.iscore);
    put("gap_sku", s.agap);
    put("gap_style", s.pgap);
    put("gap_type", s.tgap);
    put("gap_dep", s.dgap);
    put("gap_sect", s.sgap);
    put("gap_idx", s.igap);
    put("last_sku", s.alast);
    put("last_style", s.plast);
    put("nrep_sku", s.an);
    put("nrep_style", s.pn);
    put("dress", s.dress);
    put("lower", s.lower);
    put("upper", s.upper);
    put("shoes", s.foot);
    put("under", s.under);
    put("acc", s.acc);
    put("swim", s.swim);
    put("pair", s.dups2);
    put("dupart", s.adups);
    put("dupstyle", s.pdups);
    put("duptype", s.tdups);
    put("desc", s.desc);
    // features of order history
    Summary av;
    float m = max(1, i-start), md = 0, discgap = 500;
    for (int j = start;j<i;j++) {
        Summary &u = seq[j];
        av.age += u.age/m;av.agep += u.agep/m;av.new7 += u.new7/m;av.gap += u.gap/m;
        av.disc += u.disc/m;av.daydisc += u.daydisc/m;av.sale += u.sale/m;av.amt += u.amt;
        av.off10 += u.off10/m;
        av.off15 += u.off15/m;
        av.off20 += u.off20/m;
        av.off25 += u.off25/m;
        av.other += u.other/m;
        if (u.dayoff>0) {discgap = d-e[j].day;md++;}
        av.pop += u.pop/m;av.popd += u.popd/m;av.web += u.web/m;av.sp += u.sp/m;
        av.audage += u.audage/m;
        av.audfn += u.audfn/m;
        av.audrate += u.audrate/m;
        av.audprev += u.audprev/m;
        av.audagain += u.audagain/m;
        av.dress += u.dress/m;
        av.upper += u.upper/m;
        av.lower += u.lower/m;
        av.foot += u.foot/m;
        av.under += u.under/m;
        av.acc += u.acc/m;
        av.asim += u.asim/m;av.psim += u.psim/m;av.adups += u.adups/m;
    }
    put("h_sku_age", av.age);
    put("h_new7", av.new7);
    put("h_gap", av.gap);
    put("h_disc", av.disc);
    put("h_daydisc", av.daydisc);
    put("h_amt", av.amt);
    put("h_sale", av.sale);
    put("h_off10", av.off10);
    put("h_off15", av.off15);
    put("h_off20", av.off20);
    put("h_off25", av.off25);
    put("h_other", av.other);
    put("h_discgap", discgap);
    put("h_days_off", md);
    put("h_rate_off", md/m);
    put("h_pop", av.pop);
    put("h_popd", av.popd);
    put("h_web", av.web);
    put("h_sp", av.sp);
    put("h_age", av.audage);
    put("h_fn", av.audfn);
    put("h_rate", av.audrate);
    put("h_prev", av.audprev);
    put("h_again", av.audagain);
    put("h_rep", av.asim);
    put("h_repprod", av.psim);
    put("h_dup", av.adups);
    put("h_dress", av.dress);
    put("h_upper", av.upper);
    put("h_lower", av.lower);
    put("h_foot", av.foot);
    put("h_under", av.under);
    put("h_acc", av.acc);
    if (row)assert(k==stride);else stride = k;
}

extern "C" const char* by_cust(int nc, const int* starts, const Tr* tr, const E* e, const Art* art, Item* item, float* out) {
    if (!nc) {
        History h;Summary s;names.clear();
        aggregate(0, 0, tr, e, art, item,&s, h, nullptr);
        return names.c_str();
    }
    vector<Summary> seq(starts[nc]);
    #pragma omp parallel for schedule(static)
    for (int l = 0;l<nc;l++) {
        History h;
        for (int j = starts[l];j<starts[l+1];j++)aggregate(j, starts[l], tr, e, art, item, seq.data(), h, out+size_t(j)*stride);
    }
    return names.c_str();
}
