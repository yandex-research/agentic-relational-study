// One output vector per customer x shopping day. The input is in ascending
// customer/date order. start..i-1 is history; i is the current event. We
// deliberately distinguish counts of line items (qty) from counts of visits.
// Missing interarrival times / time since last visit are encoded as 500,
// longer than the entire snapshot. Time units are days.
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <cassert>
#include <omp.h>
using namespace std;

struct ID { int c, d; };
struct Order {
    float qty, web, spent, pr, odd, expensive, cheap, dups, nprod, narticle, variety, kids, mens, ladies, divided, lingerie, access, sport, types, colors;
};
static_assert(sizeof(Order)==20*sizeof(float));
static string names;
static int stride;
static const float EPS = 1.e-6;

// stats on visits before this shopping day
void calc(int i, int start, const ID* id, const Order* os, float* row) {
    int n = 0;
    auto put = [&](const char* name, double v) {
        if (row)row[n] = float(v);
        else names += string(name)+" ";
        n++;
    };
    const int d = id[i].d;
    const Order &o = os[i];
    const int count = i-start;
    const int tenure = d-id[start].d;
    int gap = count?d-id[i-1].d:500;
    put("days", count);
    put("tenure", tenure);
    put("first_day", d-tenure);
    put("gap", gap);
    put("prev_gap", count>=2?id[i-1].d-id[i-2].d:500);
    put("firstgap", count?id[start+1].d-id[start].d:500);
    put("since3", count>=2?d-id[i-2].d:500);
    put("since5", count>=4?d-id[i-4].d:500);
    put("since10", count>=9?d-id[i-9].d:500);
    put("avggap", count?float(tenure)/count:500);
    put("shrunkgap",(tenure+50.f)/(count+1));
    put("priorrate",(count+.5f)/(d+26.f));
    int nch1 = 0, nch2 = 0, rc1 = 500, rc2 = 500;
    int win[7] = {3, 7, 14, 30, 60, 90, 180}, wn[7] = {};
    double dec[6] = {}, decq[3] = {}, decs[3] = {}, webdec[3] = {};
    int groups = 0, groups30 = 0, prslow = 0, prfast = 0, prmid = 0, p1 = 0, streak = 0, streakdays = 0;
    int switches = 0, g2 = 500; float lg = 0, lg2 = 0;
    int wd[7] = {}, daytype = 0;
    int bigg = 0, smallg = 500;
    float qty = 0, spent = 0, qty7 = 0, spent7 = 0, qty30 = 0, spent30 = 0;
    float qtymx = 0, qtymn = 500, spentmx = 0, pr = 0, odd = 0, discount = 0, dups = 0, nart = 0, np = 0, vr = 0, kids = 0, mens = 0, ladies = 0, divided = 0, ling = 0, acc = 0, sport = 0, types = 0, colors = 0;
    float web = 0, webqty = 0, web7 = 0, web30 = 0, qt2 = 0, sumpr2 = 0;
    for (int j = i-1;j>=start;j--) {
        int a = d-id[j].d, g = id[j+1].d-id[j].d;
        bigg = max(bigg, g);smallg = min(smallg, g);
        float logg = log(float(g));lg += logg;lg2 += logg*logg;
        prfast += g<=7;prmid += g<=14;prslow += g>30;p1 += g<=2;
        if (g<=8&&streak==i-1-j) {streak++;streakdays = a;}
        groups += g>7;groups30 += g>30;
        if (a>=7)g2 = min(g2, a);
        wd[id[j].d%7]++;
        daytype += (id[j].d%7<2)==(d%7<2);
        auto &v = os[j];
        if (v.web>0) {nch2++;rc2 = min(rc2, a);}
        if (v.web<1) {nch1++;rc1 = min(rc1, a);}
        switches += (v.web!=os[j+1].web);
        for (int k = 0;k<7;k++)wn[k] += a<=win[k];
        float w = expf(-a/30.f), w3 = expf(-a/7.f), w2 = expf(-a/100.f), pw = 1.f/sqrtf(a+2.f);
        dec[0] += w3;dec[1] += w;dec[2] += w2;dec[3] += pw;dec[4] += pw*pw;dec[5] += w*w;
        int k = 0;
        for (float weight:{w3, w, w2}) {
            decq[k] += weight*v.qty;
            decs[k] += weight*v.spent;
            webdec[k] += weight*v.web;
            k++;
        }
        if (a<=7) {qty7 += v.qty;spent7 += v.spent;web7 += v.web;}
        if (a<=30) {qty30 += v.qty;spent30 += v.spent;web30 += v.web;}
        qty += v.qty;
        spent += v.spent;
        qtymx = max(qtymx, v.qty);
        qtymn = min(qtymn, v.qty);
        spentmx = max(spentmx, v.spent);
        web += v.web;webqty += v.web*v.qty;qt2 += v.qty*v.qty;sumpr2 += v.pr*v.pr;
        pr += v.pr;
        odd += v.odd;
        discount += (v.odd>0);
        dups += v.dups;
        nart += v.narticle;
        np += v.nprod;
        vr += v.variety;
        kids += v.kids;
        mens += v.mens;
        ladies += v.ladies;
        divided += v.divided;
        ling += v.lingerie;
        acc += v.access;
        sport += v.sport;
        types += v.types;
        colors += v.colors;
    }
    float m = max(count, 1);
    put("recent3", wn[0]);
    put("recent7", wn[1]);
    put("recent14", wn[2]);
    put("recent30", wn[3]);
    put("recent60", wn[4]);
    put("recent90", wn[5]);
    put("recent180", wn[6]);
    put("freq7", dec[0]);
    put("freq30", dec[1]);
    put("freq100", dec[2]);
    put("power", dec[3]);
    put("power1", dec[4]);
    put("freq15", dec[5]);
    put("freq100adj", dec[2]/(1.15-exp(-d/100.)));
    put("freq30adj", dec[1]/(1.2-exp(-d/30.)));
    put("freq30trend",(dec[1]+.3)/(dec[2]+1));
    put("freq7trend",(dec[0]+.2)/(dec[1]+.75));
    put("loggap", lg/m);
    put("stdgap", sqrtf(max(0.f, lg2/m-lg*lg/m/m)));
    put("maxgap", bigg);
    put("mingap", smallg);
    put("since_before", g2);
    put("burst", streak);
    put("burst_age", streakdays);
    put("groups", groups);
    put("groups30", groups30);
    put("prev_retentions", prfast);
    put("retention", prfast/m);
    put("retention14", prmid/m);
    put("retention2", p1/m);
    put("ret_adj",(prfast+.6f)/(count+3));
    put("ret14_adj",(prmid+1.f)/(count+3));
    put("same_dow", wd[d%7]);
    put("same_dow_pct", wd[d%7]/m);
    put("wd_max",*max_element(wd, wd+7)/m);
    put("we_pct",(wd[0]+wd[1])/m);
    put("same_type", daytype/m);
    put("online_days", nch2);
    put("store_days", nch1);
    put("online_gap", rc2);
    put("store_gap", rc1);
    put("same_gap", o.web>=.5f?rc2:rc1);
    put("switch_pct", switches/m);
    put("switches", switches);
    put("p_web", web/m);
    put("p_web_qty", webqty/max(qty, 1.f));
    put("p_web7", web7/max(1, wn[1]));
    put("p_web30", web30/max(1, wn[3]));
    put("p_qty", qty);
    put("p_spent", spent);
    put("p_qty7", qty7);
    put("p_spent7", spent7);
    put("p_qty30", qty30);
    put("p_spent30", spent30);
    put("avg_qty", qty/m);
    put("avg_spent", spent/m);
    put("avg_price", spent/max(1.f, qty));
    put("avg_pr", pr/m);
    put("max_qty", qtymx);
    put("min_qty", qtymn);
    put("max_spent", spentmx);
    put("sd_qty", sqrtf(max(0.f, qt2/m-qty*qty/m/m)));
    put("sd_pr", sqrtf(max(0.f, sumpr2/m-pr*pr/m/m)));
    put("avg_odd", odd/m);
    put("pct_odd", discount/m);
    put("odd_count", discount);
    put("avg_dup", dups/max(qty, 1.f));
    put("avg_nprod", np/m);
    put("avg_variety", vr/m);
    put("p_kids", kids/m);
    put("p_mens", mens/m);
    put("p_ladies", ladies/m);
    put("p_divided", divided/m);
    put("p_ling", ling/m);
    put("p_acc", acc/m);
    put("p_sport", sport/m);
    put("p_types", types/m);
    put("p_colors", colors/m);
    put("qty_rel", o.qty*m/(qty+EPS));
    put("spend_rel", o.spent*m/(spent+EPS));
    put("pr_rel", o.pr*m/(pr+EPS));
    put("qty_dec30", decq[1]);
    put("qty_dec100", decq[2]);
    put("spent_dec30", decs[1]);
    put("spent_dec100", decs[2]);
    put("web_dec30", webdec[1]);
    put("store_dec30", dec[1]-webdec[1]);
    put("web_dec100", webdec[2]);
    put("store_dec100", dec[2]-webdec[2]);
    put("qty_dec7", decq[0]);
    put("spent_dec7", decs[0]);
    put("qty_life", qty+o.qty);
    put("spent_life", spent+o.spent);
    put("avg_qty_life",(qty+o.qty)/(count+1));
    put("avg_pr_life",(spent+o.spent)/(qty+o.qty));
    put("spent_rate",(spent+o.spent)/(d+30.f));
    put("qty_rate",(qty+o.qty)/(d+30.f));
    Order prev = count?os[i-1]:Order{};
    put("last_qty", prev.qty);
    put("last_spent", prev.spent);
    put("last_web", prev.web);
    put("last_pr", prev.pr);
    put("last_odd", prev.odd);
    put("last_dups", prev.dups);
    put("last_diff_qty", o.qty-prev.qty);
    put("last_diff_spent", o.spent-prev.spent);
    if (row)assert(n==stride);else stride = n;
}

extern "C" const char* history(int N, const ID* id, const Order* os, float* out) {
    if (!N) {names.clear();calc(0, 0, id, os, nullptr);return names.c_str();}
    #pragma omp parallel for schedule(static)
    for (int i = 0;i<N;i++) {
        int start = i;
        while (start>0&&id[start-1].c==id[i].c)start--;
        calc(i, start, id, os, out+(size_t)i*stride);
    }
    return names.c_str();
}
