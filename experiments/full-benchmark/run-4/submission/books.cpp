// C++ kernels for dated multi-hop aggregations. The group indexes are CSR,
// with one adjacency sorted on date and a second sorted on customer ID.
#include <cmath>
#include <string>
#include <algorithm>
#include <vector>
#include <unordered_set>
#include <numeric>
#include <cstring>
using namespace std;
using I = int;
using F = float;
static constexpr F missing = __builtin_nanf("");
struct Row {
    I u, p, d;
};
struct Basic {
    I count, n91, n365, age, lag, active;
    F star, ver, len, price;
};
struct Edge {
    int prev, age, gap, window;
};
struct Nearby {
    int before, after, dtb, dta;
};
// Annotate an edge with the previous history of the entity, excluding
// other actions on the same day. No per-day ordering assumption.
extern "C" void annotate(I n, const I *ptr, const I *ord, const Row *r, Edge *edge) {
#pragma omp parallel for schedule(dynamic, 2048)
    for (int i = 0; i < n; ++i) {
        int a = ptr[i], b = ptr[i + 1];
        int old = a, v = a;
        for (int j = a; j < b; ++j) {
            int k = ord[j], d = r[k].d;
            if (j == a || d != r[ord[j - 1]].d)
                v = j;
            while (r[ord[old]].d <= d - 91)
                ++old;
            edge[k] = {v - a, d - r[ord[a]].d, v > a ? d - r[ord[v - 1]].d : 0, v - old};
        }
    }
}
extern "C" void summarize(I n, I t, const I *ptr, const I *ord, const Row *r, const F *tx, int width,
                          const F *price, Basic *out) {
#pragma omp parallel for schedule(dynamic, 2048)
    for (int i = 0; i < n; ++i) {
        int a = ptr[i], b = ptr[i + 1];
        Basic s = {};
        int old = -1;
        for (int j = a; j < b; ++j) {
            int k = ord[j], d = r[k].d;
            if (d > t)
                break;
            s.count++;
            s.n91 += t - d < 91;
            s.n365 += t - d < 365;
            if (j == a)
                s.age = t - d;
            s.lag = t - d;
            s.active += d != old;
            old = d;
            s.star += tx[k * width];
            s.ver += tx[k * width + 1];
            s.len += tx[k * width + 3];
            s.price += price[r[k].p];
        }
        if (s.count) {
            s.star /= s.count;
            s.ver /= s.count;
            s.len /= s.count;
            s.price /= s.count;
        }
        out[i] = s;
    }
}
// Nearness to other readers of the same book in the customer key space.
extern "C" void nearest(I n, I t, const I *ptr, const I *ord, const Row *r, Nearby *out) {
#pragma omp parallel for schedule(dynamic, 1024)
    for (int i = 0; i < n; ++i) {
        int a = ptr[i], b = ptr[i + 1], last = -1;
        for (int j = a; j < b; ++j) {
            int k = ord[j], d = r[k].d;
            if (d > t)
                continue;
            out[k] = {2000000, 2000000, 0, 0};
            if (last >= 0 && r[k].u != r[last].u) {
                out[last].after = out[k].before = r[k].u - r[last].u;
                out[last].dta = out[k].dtb = d - r[last].d;
            }
            last = k;
        }
    }
}
struct A {
    double sum = 0, sq = 0;
    F lo = 1e30f, hi = -1e30f, last = missing;
    int n = 0;
    inline void add(F a) {
        sum += a;
        sq += double(a) * a;
        lo = min(lo, a);
        hi = max(hi, a);
        last = a;
        ++n;
    }
    F mean() const { return n ? sum / n : missing; }
    F sd() const { return n ? sqrt(max(0., (sq - sum * sum / n) / n)) : missing; }
    F minv() const { return n ? lo : missing; }
    F maxv() const { return n ? hi : missing; }
};
static F med(vector<F> &v) {
    int n = v.size();
    if (!n)
        return missing;
    auto it = v.begin() + n / 2;
    nth_element(v.begin(), it, v.end());
    return n % 2 ? *it : (*it + *max_element(v.begin(), it)) * .5f;
}
static int windows[] = {3, 7, 14, 21, 30, 45, 60, 75, 91, 120, 150, 182, 273, 365, 545, 730, 1095};
static int hl[] = {5, 17, 40, 90, 180, 360};
struct Out {
    F *o;
    int j = 0;
    string *cols = nullptr;
    void put(F a) {
        if (o)
            o[j] = a;
        ++j;
    }
    void name(const string &s) {
        if (cols)
            *cols += s + " ";
    }
};
#define emit(s, x)                                                                                           \
    do {                                                                                                     \
        if (v.cols)                                                                                          \
            v.name(s);                                                                                       \
        v.put(x);                                                                                            \
    } while (0)
#define stat(n, x)                                                                                           \
    do {                                                                                                     \
        emit(n + string("_avg"), (x).mean());                                                                \
        emit(n + string("_sd"), (x).sd());                                                                   \
        emit(n + string("_min"), (x).minv());                                                                \
        emit(n + string("_max"), (x).maxv());                                                                \
    } while (0)

// A single feature writer for both sides of the graph. Every quantity in
// this routine is based on dated records at or before t or static metadata.
extern "C" int make(int isU, int t, int ne, const I *entities, const I *ptr, const I *ord, const Row *rows,
                    const F *tx, int width, const F *prod, int pw, const F *users, int uw, const Basic *ss,
                    const Basic *nbrs, const Edge *neigh, const Nearby *near, F *out, int nf, char *names) {
    string cols;
    int total = 0;
#pragma omp parallel for schedule(dynamic, 256) reduction(max : total)
    for (int z = 0; z < ne; ++z) {
        Out v = {out ? out + size_t(z) * nf : nullptr, 0, names && z == 0 ? &cols : nullptr};
        int id = entities[z];
        Basic s = ss[id];
        int m = s.count, a = ptr[id], b = a + m;
        emit("count", m);
        emit("lag", m ? s.lag : missing);
        emit("age", m ? s.age : missing);
        emit("span", s.age - s.lag);
        emit("days", s.active);
        emit("avgStar", s.star);
        emit("ver", s.ver);
        emit("len", s.len);
        emit("avgPrice", s.price);
        emit("timeRate", m / (s.age + 30.f));
        emit("spanRate", m / (s.age - s.lag + 30.f));
        emit("batch", m / max(1.f, F(s.active)));
        emit("dayRate", s.active / (s.age + 30.f));
        emit("gapFrac", s.lag / (s.age + 10.f));
        emit("activity", s.active / (s.age - s.lag + 20.f));
        emit("lagBurst", s.lag * s.active / (s.age + 1.f));
        emit("gapLong", s.lag * m / (s.age + 10.f));
        A rev[17], amount[17], decay[6], decayamt[6];
        int uq[17] = {};
        int prev = -1;
        int nd = 0;
        F lastprice = missing;
        int periods[4] = {}, cur[4] = {}, peak[4] = {}, periodseen[4] = {};
        int bins[] = {7, 30, 91, 365};
        A eventlag, gaps, rgaps, prevlag, actgap, daysz, rdaysz, weekend, onday, weekdays, season[4];
        int burst = 0, evday = 0;
        F act[12], am[12];
        fill(act, act + 12, missing);
        fill(am, am + 12, missing);
        double qsum[13] = {}, yrsum[5] = {}, cs = 0;
        int qactive = 0;
        F tim = 0, spend = 0, money = 0;
        A all[64], rec[64], kv[64], kr[64], nei[64], ner[64];
        vector<F> gapvec, prices, stars, lagvec, prlen;
        vector<int> authors, categories, products;
        int nmeta = 0, nn = 0;
        F firstPrice = missing, firstStar = missing;
        int lastage = 0;
        F lowid = 1e10f, highid = -1.f;
        int minlag = 0, maxlag = 0, initialid = 0;
        int closest = 3000000, clag = 0, cid = 0;
        double scoreid = 0, scoreid2 = 0;
        for (int j = a; j < b; ++j) {
            int k = ord[j];
            const Row &row = rows[k];
            int day = row.d;
            int lag = t - day;
            bool recent = lag < 91;
            const F *r = tx + size_t(k) * width;
            const F *p = prod + size_t(row.p) * pw;
            const F *u = users + size_t(row.u) * uw;
            F price = p[0];
            int nid = isU ? row.p : row.u;
            const Basic &s2 = nbrs[nid];
            const Edge &e = neigh[k];
            const Nearby &nb = near[k];
            if (j == a) {
                firstPrice = price;
                firstStar = r[0];
                initialid = nid;
            }
            if (nid < lowid) {
                lowid = nid;
                minlag = lag;
            }
            if (nid > highid) {
                highid = nid;
                maxlag = lag;
            }
            scoreid += nid;
            scoreid2 += double(nid) * nid;
            lastprice = price;
            eventlag.add(lag);
            lagvec.push_back(lag);
            tim += 1.f / sqrt(lag + .5f);
            spend += price;
            money += price / sqrt(lag + .5f);
            prices.push_back(price);
            stars.push_back(r[0]);
            prlen.push_back(r[2]);
            bool distinct = prev != day;
            if (distinct) {
                if (prev >= 0) {
                    int g = day - prev;
                    gaps.add(g);
                    gapvec.push_back(g);
                    if (recent)
                        rgaps.add(g);
                    if (g <= 91)
                        actgap.add(g);
                    daysz.add(burst);
                    if (t - prev < 91)
                        rdaysz.add(burst);
                }
                burst = 0;
                prev = day;
                nd++;
                if (nd <= 12)
                    act[nd - 1] = lag;
                for (int h = 0; h < 4; ++h) {
                    int per = lag / bins[h];
                    if (!periods[h] || per != periodseen[h]) {
                        periodseen[h] = per;
                        periods[h]++;
                        cur[h] = 0;
                    }
                    cur[h]++;
                    peak[h] = max(peak[h], cur[h]);
                }
            }
            if (j > a)
                prevlag.add(day - rows[ord[j - 1]].d);
            burst++;
            evday += distinct && recent;
            for (int w = 0; w < 17; ++w)
                if (lag < windows[w]) {
                    rev[w].add(lag);
                    amount[w].add(price);
                    uq[w] += distinct;
                }
            for (int h = 0; h < 6; ++h) {
                F z = expf(-F(lag) / hl[h]);
                decay[h].add(z);
                decayamt[h].add(price * z);
            }
            F ag = lag % 365;
            int yr = lag / 365;
            if (ag >= 274) {
                season[0].add(lag);
                if (yr == 0)
                    season[1].add(lag);
            }
            if (ag >= 244 && ag < 335)
                season[2].add(lag);
            if (ag < 91)
                season[3].add(lag);
            if (lag < 13 * 91)
                qsum[lag / 91]++;
            if (yr < 5)
                yrsum[yr]++;
            if (lag < 365)
                cs += cos((double)lag * 6.28318530718 / 365);
            weekend.add((day + 1) % 7 >= 5);
            onday.add(day % 7 == t % 7);
            if (b - j <= 12) {
                am[b - j - 1] = lag;
            }
            if (isU) {
                categories.push_back(p[1]);
                authors.push_back(p[3]);
                products.push_back(row.p);
            }
            int cp = min(nb.before, nb.after);
            if (cp < closest) {
                closest = cp;
                clag = lag;
                cid = nid;
            }
            F feats[] = {F(nid),
                         F(s2.count),
                         log1pf(s2.count),
                         F(s2.n91),
                         F(s2.n365),
                         F(s2.active),
                         F(s2.age),
                         F(s2.lag),
                         s2.star,
                         s2.ver,
                         s2.len,
                         s2.price,
                         F(e.prev),
                         log1pf(e.prev),
                         F(e.age),
                         F(e.gap),
                         F(e.window),
                         F(s2.count - e.prev - 1),
                         F(s2.age - lag),
                         F(lag - s2.lag),
                         s2.count / (s2.age + 91.f),
                         s2.n91 / (s2.n365 + 2.f),
                         F(s2.count <= 5),
                         F(s2.n91 == 1),
                         F(e.prev == 0),
                         F(e.age < 30),
                         F(e.window > 0),
                         F(s2.count > 20),
                         F(s2.age < 365),
                         F(s2.age < 91),
                         F(nb.before),
                         F(nb.after),
                         F(cp),
                         log1pf(cp),
                         F(cp <= 1),
                         F(cp <= 4),
                         F(cp <= 16),
                         F(cp < 100),
                         F(cp < 1000),
                         F(nb.dtb),
                         F(nb.dta),
                         F(nb.dtb <= 0 && nb.before <= 4),
                         F(nb.dta <= 0 && nb.after <= 4),
                         F(nb.before <= 1),
                         F(nb.after <= 1)};
            nn = sizeof(feats) / sizeof(F);
            for (int f = 0; f < nn; ++f) {
                nei[f].add(feats[f]);
                if (recent)
                    ner[f].add(feats[f]);
            }
            nmeta = isU ? pw : uw;
            for (int f = 0; f < nmeta; ++f) {
                F y = isU ? p[f] : u[f];
                if (!isfinite(y))
                    continue;
                kv[f].add(y);
                if (recent)
                    kr[f].add(y);
            }
            for (int f = 0; f < width; ++f) {
                all[f].add(r[f]);
                if (recent)
                    rec[f].add(r[f]);
            }
            int more = width;
            for (F y : {F(r[0] == 5), F(r[0] <= 2), F(r[0] < 4), price, log1pf(price), F(price > 25),
                        F(price < 9), F(r[1] * r[0]), F(r[0] - s2.star)}) {
                all[more].add(y);
                if (recent)
                    rec[more].add(y);
                ++more;
            }
        }
        if (m) {
            daysz.add(burst);
            if (s.lag < 91)
                rdaysz.add(burst);
        }
        emit("spent", spend);
        emit("recDays", evday);
        emit("burst", burst);
        emit("medPrice", med(prices));
        emit("medStar", med(stars));
        emit("medLength", med(prlen));
        emit("medDays", med(lagvec));
        emit("medGap", med(gapvec));
        emit("tim", tim);
        emit("money", money);
        emit("spanRatio", s.lag / (gaps.mean() + 1));
        emit("weekend", weekend.mean());
        emit("sameDay", onday.mean());
        emit("acFrac", actgap.n / max(1.f, F(nd - 1)));
        emit("stdFraction", gaps.sd() / (gaps.mean() + 1));
        stat("gap", gaps);
        stat("inter", prevlag);
        stat("rgap", rgaps);
        stat("rday", rdaysz);
        stat("day", daysz);
        stat("eventLag", eventlag);
        int lastd = -1, jj = 0;
        F dates[12];
        fill(dates, dates + 12, missing);
        for (int j = b - 1; j >= a && jj < 12; --j)
            if (rows[ord[j]].d != lastd) {
                lastd = rows[ord[j]].d;
                dates[jj++] = t - lastd;
            }
        for (int i = 0; i < 12; ++i) {
            emit("a" + to_string(i), am[i]);
            emit("d" + to_string(i), dates[i]);
            if (i > 0) {
                emit("g" + to_string(i), dates[i] - dates[i - 1]);
                emit("rr" + to_string(i), dates[0] / (dates[i] + 1));
            }
        }
        for (int i = 0; i < 4; ++i) {
            emit("period" + to_string(bins[i]), periods[i]);
            emit("peak" + to_string(i), peak[i]);
            emit("sea" + to_string(i), season[i].n);
        }
        emit("annratio", (season[0].n + .4) / (season[3].n + .8));
        emit("anprob", (season[1].n + .5) / (s.n365 + 2));
        emit("cs", cs / (s.n365 + 1));
        for (int i = 0; i < 13; ++i) {
            qactive += qsum[i] > 0;
            emit("q" + to_string(i), qsum[i]);
        }
        emit("qactive", qactive);
        for (int i = 0; i < 5; ++i) {
            emit("yr" + to_string(i), yrsum[i]);
        }
        for (int i = 0; i < 17; ++i) {
            emit("n" + to_string(windows[i]), rev[i].n);
            emit("days" + to_string(windows[i]), uq[i]);
            emit("amt" + to_string(windows[i]), amount[i].sum);
            if (i == 4 || i == 8 || i == 11 || i == 13) {
                emit("ct" + to_string(i), rev[i].mean());
                emit("v" + to_string(i), rev[i].sd());
                emit("ratio" + to_string(i), rev[i].n / (1.f + s.count));
                emit("rate" + to_string(i), rev[i].n / (1.f + rev[i].maxv()));
            }
        }
        for (int i = 0; i < 6; ++i) {
            emit("dec" + to_string(hl[i]), decay[i].sum);
            emit("decv" + to_string(hl[i]), decayamt[i].sum);
        }
        emit("gr30", (rev[4].n + .5) / (s.n91 + 1.5));
        emit("gr91", (s.n91 + .5) / (s.n365 + 2));
        emit("gr182", (s.n91 + .5) / (rev[11].n + 1));
        emit("grExp", (decay[2].sum + .25) / (decay[4].sum + 1));
        emit("dgr", (evday + .5) / (uq[13] + 2));
        emit("act", (s.n91 + .5) / (season[1].n + .5));
        emit("censor", (s.n91 + 1.f) / (s.age < 91 ? s.age + 10.f : 100.f));
        emit("initialId", initialid);
        emit("lowId", lowid);
        emit("highId", highid);
        emit("idSpread", highid - lowid);
        emit("lagMinId", minlag);
        emit("lagMaxId", maxlag);
        emit("closest", closest);
        emit("nearAge", clag);
        emit("nearId", cid);
        emit("idAvg", scoreid / (1 + m));
        emit("idSd", sqrt(max(0., scoreid2 / max(1, m) - pow(scoreid / max(1, m), 2))));
        if (isU) {
            for (vector<int> *vec : {&authors, &categories, &products}) {
                sort(vec->begin(), vec->end());
                int top = 0, nu = 0;
                double sum = 0;
                for (int i = 0, j; i < m; i = j) {
                    for (j = i + 1; j < m && (*vec)[j] == (*vec)[i]; ++j)
                        ;
                    int cnt = j - i;
                    nu++;
                    top = max(top, cnt);
                    sum += cnt * cnt;
                }
                emit("unique", nu);
                emit("freq", top);
                emit("rept", m - nu);
                emit("concentrate", sum / (double(m) * m + .01));
                emit("different", nu / (m + .1));
            }
            emit("price0", firstPrice);
            emit("priceN", lastprice);
            emit("relativePrice", lastprice / (1 + s.price));
            emit("rating0", firstStar);
        }
        for (int f = 0; f < width + 9; ++f) {
            if (!isU && (f >= width + 3 && f <= width + 6))
                continue;
            emit("r" + to_string(f), all[f].mean());
            emit("rec" + to_string(f), rec[f].mean());
            if (isU || f < 5) {
                emit("last" + to_string(f), all[f].last);
            }
            if (f <= 5 || f == width + 3 || f == width + 4 || f == width + 8) {
                emit("std" + to_string(f), all[f].sd());
                emit("min" + to_string(f), all[f].minv());
                emit("max" + to_string(f), all[f].maxv());
                emit("rstd" + to_string(f), rec[f].sd());
                emit("rhi" + to_string(f), rec[f].maxv());
                emit("rlo" + to_string(f), rec[f].minv());
            }
        }
        for (int f = 0; f < (isU ? pw : uw); ++f) {
            emit("nb" + to_string(f), kv[f].mean());
            emit("nbr" + to_string(f), kr[f].mean());
            if (isU && f < 10)
                emit("nblast" + to_string(f), kv[f].last);
        }
        for (int f = 0; f < 45; ++f) {
            emit("other" + to_string(f), nei[f].mean());
            emit("otherRec" + to_string(f), ner[f].mean());
            if (f < 21 || f == 32 || f == 33) {
                emit("otherLo" + to_string(f), nei[f].minv());
                emit("otherHi" + to_string(f), nei[f].maxv());
                emit("otherLast" + to_string(f), nei[f].last);
            }
        }
        total = max(total, v.j);
    }
    if (names)
        strcpy(names, cols.c_str());
    return total;
}
