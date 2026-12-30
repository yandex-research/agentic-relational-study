// A small CPU feature engine for time series of purchases/reviews. No state
// is shared between examples. Both indexes use ascending event time.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
using namespace std;
using I = int32_t;
const float missing = -1;
struct Stat {
    int n = 0;
    double s = 0, s2 = 0;
    float mn = 1e20, mx = -1e20;
    inline void add(float a) {
        ++n;
        s += a;
        s2 += double(a) * a;
        mn = min(mn, a);
        mx = max(mx, a);
    }
    float avg() const { return n ? s / n : missing; }
    float sd() const { return n ? sqrt(max(0., (s2 - s * s / n) / n)) : missing; }
    float lo() const { return n ? mn : missing; }
    float hi() const { return n ? mx : missing; }
};
struct Write {
    float* b;
    int n = 0;
    void add(float x) { b[n++] = x; }
    template <typename... Ts>
    void add(float x, Ts... xs) {
        b[n++] = x;
        add(xs...);
    }
    void stats(const Stat& st) { add(st.avg(), st.sd(), st.lo(), st.hi()); }
};
// Features of the user/item at the other end of the edge, frozen at t.
// Event rows: opposite id, day, price, verified/channel, stars, text and summary lengths, ...
struct Events {
    const I* ptr;
    const float* data;
    int w;
    const float* get(int j) const { return data + int64_t(j) * w; }
    int end(int id, int t) const {
        int a = ptr[id], b = ptr[id + 1];
        while (a < b) {
            int k = (a + b) / 2;
            if (get(k)[1] <= t)
                a = k + 1;
            else
                b = k;
        }
        return a;
    }
};
extern "C" void opposite(int amz, int t, int count, const I* ptr, const float* events, int w, float* feat) {
    const int H = amz ? 91 : 7;
    Events ev{ptr, events, w};
#pragma omp parallel for schedule(dynamic, 2048) num_threads(10)
    for (int id = 0; id < count; id++) {
        int a = ptr[id], b = ev.end(id, t), n = b - a;
        if (!n) continue;
        auto o = feat + id * 16;
        Stat price, flag, rating, rev;
        int last = -1, days = 0, now = 0, prev = 0, window = 0;
        float spend = 0, prior_max = 0;
        for (int i = a; i < b; i++) {
            auto v = ev.get(i);
            int d = v[1];
            if (last != d) days++;
            last = d;
            price.add(v[2]);
            flag.add(v[3]);
            rating.add(v[4]);
            rev.add(v[5]);
            if (t - d < H) {
                now++;
                spend += v[2];
            } else {
                prior_max = max(prior_max, v[2]);
                if (t - d < 2 * H) prev++;
            }
            if (t - d < 4 * H) window++;
        }
        Write wr{o};
        wr.add(n, days, t - ev.get(a)[1], t - last, now, prev, window, price.avg(), price.hi(), flag.avg(),
               rating.avg(), rev.avg(), spend, prior_max, price.sd(), rating.sd());
    }
}
struct Period {
    int n = 0, days = 0, last = -1, peak = 0, cnt = 0;
    double amt = 0, agency = 0;
    Stat flag, price, rating;
    void put(const float* e, int r) {
        if (last != r) {
            days++;
            last = r;
            cnt = 0;
        }
        n++;
        cnt++;
        peak = max(peak, cnt);
        amt += e[2];
        agency += r;
        price.add(e[2]);
        flag.add(e[3]);
        rating.add(e[4]);
    }
    float center() const { return n ? agency / n : -1; }
};
// Concentration and diversity. Collect a small sorted bag of group ids.
struct Bag {
    vector<int> keys;
    void put(int k) { keys.push_back(k); }
    void emit(Write& wr) {
        int n = (int)keys.size(), cnt = 0, prev = 0, mx = 0, distinct = 0;
        double sum = 0;
        sort(keys.begin(), keys.end());
        for (int x : keys) {
            if (!cnt || x != prev) {
                distinct++;
                cnt = 0;
                prev = x;
            }
            cnt++;
            mx = max(mx, cnt);
            sum += 2 * cnt - 1;
        }
        wr.add(distinct, mx, mx / float(max(n, 1)), sum / max(1, n) / max(1, n), distinct / float(max(n, 1)));
    }
};
void user_features(Write& wr, bool amz, int t, int a, int b, const Events& ev, const float* opp,
                   const float* prod, int pw) {
    const int H = amz ? 91 : 7;
    auto lag = [&](int i) { return int(t - ev.get(i)[1]); };
    int n = b - a, age = n ? lag(a) : -1, rec = n ? lag(b - 1) : -1;
    wr.add(n, age, rec, age - rec);
    const int aw[] = {1, 3, 7, 14, 30, 45, 60, 91, 120, 182, 273, 365, 547, 730, 99999};
    const int hw[] = {1, 2, 3, 4, 5, 6, 7, 14, 21, 28, 42, 63, 91, 182, 99999};
    const int* win = amz ? aw : hw;
    Period all[15], by[6], basket, first;
    Stat daily_n, daily_amt, gaps, gsmall, block_n, block_amt;
    Stat past[16], cur[16], last[16], linked[16];
    Bag group[5], grpnow[4];
    int last_r = -1, day_n = 0, prev = -1, act = 0, streak = 0, weekblock = 0, stype = 0, wdmatch = 0,
        wknd = 0;
    double day_s = 0, weekamt = 0, ema[4] = {}, ewp[4] = {};
    int lgap[8] = {}, lagday[8] = {}, daycnt[8] = {};
    double dayamt[8] = {};
    int active_days = 0;
    for (int i = b - 1; i >= a; i--) {
        auto e = ev.get(i);
        int r = lag(i), id = e[0];
        auto ag = opp + id * 16;
        auto p = prod + int64_t(id) * pw;
        if (r != last_r) {
            if (last_r >= 0) {
                daily_n.add(day_n);
                daily_amt.add(day_s);
                int gap = r - last_r;
                gaps.add(gap);
                if (r < H * 3) gsmall.add(gap);
                if (active_days <= 8) lgap[active_days - 1] = gap;
            }
            active_days++;
            last_r = r;
            day_n = 0;
            day_s = 0;
            wdmatch += r % 7 == rec % 7;
            wknd += ((t - r + 3) % 7 >= 5);
        }
        day_n++;
        day_s += e[2];
        if (active_days <= 8) {
            dayamt[active_days - 1] = day_s;
            daycnt[active_days - 1] = day_n;
            lagday[active_days - 1] = r;
        }
        int k = r / H;
        if (k != prev) {
            if (prev >= 0) {
                block_n.add(weekblock);
                block_amt.add(weekamt);
            }
            if (k == streak) streak++;
            prev = k;
            weekblock = 0;
            weekamt = 0;
            act++;
        }
        weekblock++;
        weekamt += e[2];
        if (k < 6) by[k].put(e, r);
        for (int j = 14; j >= 0 && r < win[j]; j--) all[j].put(e, r);
        if (r == rec) basket.put(e, r);
        if (r == age) first.put(e, r);
        for (int j = 0; j < 4; j++) {
            const float decay[] = {.25, 1, 4, 12};
            double w = exp(-r / (decay[j] * H));
            ema[j] += w;
            ewp[j] += e[2] * w;
        }
        // Item popularity, age, discount and peer statistics.
        float rel = e[2] / max(.000001f, ag[8]);
        float attr[16] = {float(id), e[2],  e[3],  e[4], e[5],          e[6],  e[7],  e[8],
                          e[9],      e[10], e[11], rel,  log1pf(ag[0]), ag[2], ag[9], ag[10]};
        float peer[16] = {ag[0],
                          ag[1],
                          ag[2] - r,
                          ag[4],
                          ag[5],
                          ag[6],
                          ag[9],
                          ag[10],
                          ag[11],
                          ag[14],
                          ag[15],
                          ag[4] / (1 + ag[5]),
                          float(ag[2] < H),
                          float(ag[4] == 1),
                          float(p[3]),
                          float(p[4])};
        for (int j = 0; j < 16; j++) {
            past[j].add(attr[j]);
            if (r < H) cur[j].add(attr[j]);
            if (r == rec) last[j].add(attr[j]);
            if (r < H) linked[j].add(peer[j]);
        }
        group[0].put(id);
        for (int j = 1; j <= 4; j++) group[j].put(int(p[j - 1]));
        if (r < H) {
            grpnow[0].put(id);
            for (int j = 1; j <= 3; j++) grpnow[j].put(int(p[j - 1]));
        }
        if (r < H && rel < .92) stype++;
    }
    if (n) {
        daily_n.add(day_n);
        daily_amt.add(day_s);
        block_n.add(weekblock);
        block_amt.add(weekamt);
    }
    wr.add(act, streak, active_days, stype, wdmatch, wknd, n / (age + 1.01),
           float(active_days) / (age + 1.01));
    for (auto& pp : all) wr.add(pp.n, pp.days, pp.amt);
    for (auto& pp : by) wr.add(pp.n, pp.days, pp.amt, pp.flag.avg());
    for (const auto& pp : {basket, first, by[0], all[14]})
        wr.add(pp.n, pp.amt, pp.price.avg(), pp.price.hi(), pp.price.sd(), pp.flag.avg(), pp.center());
    for (int k = 0; k < 4; k++) wr.add(ema[k], ewp[k]);
    for (auto& z : {daily_n, daily_amt, gaps, gsmall, block_n, block_amt}) wr.stats(z);
    wr.add(rec / (1. + gaps.avg() + .01), float(by[0].n) / max(n, 1), by[0].amt / (all[14].amt + .01),
           (by[0].n + 1.) / (1. + by[1].n), (by[0].amt + 1.) / (1. + by[1].amt),
           (basket.amt + 1.) / (1. + daily_amt.avg() + .01));
    for (int k = 0; k < 6; k++) wr.add(lagday[k], lgap[k], daycnt[k], dayamt[k]);
    for (int j = 0; j < 16; j++) {
        wr.stats(past[j]);
        wr.add(cur[j].avg(), cur[j].sd(), last[j].avg(), linked[j].avg(), linked[j].hi(), linked[j].lo());
    }
    for (auto& z : group) z.emit(wr);
    for (auto& z : grpnow) z.emit(wr);
    // Recency in units of the customer's own time scale.
    wr.add((age - rec) / (1. + active_days), gaps.sd() / (gaps.avg() + 1.1),
           (by[0].amt - all[14].amt / max(1, act)), (by[0].n - n / double(max(1, act))), n / (1. + act),
           active_days / float(max(n, 1)), basket.n / float(max(n, 1)), act / (1. + age / H),
           float(age + H) / (act + 1), lgap[0] / (1.1 + gaps.avg()));
}

void item_features(Write& wr, bool amz, int t, int a, int b, const Events& ev, const float* opp,
                   const float* user, int uw) {
    const int H = amz ? 91 : 7;
    auto lag = [&](int i) { return int(t - ev.get(i)[1]); };
    int n = b - a, age = n ? lag(a) : -1, rec = n ? lag(b - 1) : -1;
    wr.add(n, age, rec, age - rec);
    const int aw[] = {1, 3, 7, 14, 21, 30, 45, 60, 75, 91, 120, 150, 182, 273, 365, 547, 730, 99999};
    const int hw[] = {1, 2, 3, 4, 5, 6, 7, 10, 14, 18, 21, 28, 35, 42, 56, 84, 140, 99999};
    const int* win = amz ? aw : hw;
    Period all[18], by[10], fine[14], annual[3], first, mostrec;
    double ema[5] = {}, amt[5] = {}, ema_chan[5] = {}, chamt[5] = {};
    Stat gaps, counts, daily, coarse, week_amt, prices, attr[18], current[18];
    int ndays = 0, periods = 0, nrun = 0, nshort = 0, peakday = -1, last = -1, prevk = -1, lock = 0, pcnt = 0,
        peak = 0;
    float sum = 0, week = 0;
    int channel_time[] = {99999, 99999}, channel_cnt[] = {0, 0};
    double revenue[] = {0, 0}, p1 = 0, p2 = 0;
    Bag who, whonow;
    for (int i = b - 1; i >= a; i--) {
        auto e = ev.get(i);
        int r = lag(i), id = e[0];
        auto ag = opp + id * 16;
        auto u = user + int64_t(id) * uw;
        int ch = e[3] > 0.5;
        if (r != last) {
            if (last >= 0) {
                gaps.add(r - last);
                counts.add(lock);
                daily.add(sum);
            }
            if (r == nshort) nshort++;
            ndays++;
            last = r;
            sum = 0;
            lock = 0;
        }
        sum += e[2];
        lock++;
        if (lock > peak) {
            peak = lock;
            peakday = r;
        }
        int k = r / H;
        if (prevk != k) {
            if (prevk >= 0) {
                coarse.add(pcnt);
                week_amt.add(week);
            }
            if (k == nrun) nrun++;
            prevk = k;
            periods++;
            pcnt = 0;
            week = 0;
        }
        pcnt++;
        week += e[2];
        if (k < 10) by[k].put(e, r);
        int f = r / (amz ? 7 : 1);
        if (f < 14) fine[f].put(e, r);
        for (int j = 0; j < 3; j++) {
            int diff = r - 365 * (j + 1);
            if (diff >= -H && diff < 0) annual[j].put(e, r);
        }
        for (int j = 17; j >= 0 && r < win[j]; j--) all[j].put(e, r);
        if (r == rec) mostrec.put(e, r);
        if (age - r < H) first.put(e, r);
        channel_time[ch] = min(r, channel_time[ch]);
        if (r < H) {
            channel_cnt[ch]++;
            revenue[ch] += e[2];
        } else if (r < 2 * H) {
            p1 += e[2];
            p2 += e[2] * ch;
        }
        prices.add(e[2]);
        for (int j = 0; j < 5; j++) {
            const float decay[] = {.13, .33, .7, 1.7, 4.0};
            double w = exp(-r / (decay[j] * H));
            ema[j] += w;
            amt[j] += e[2] * w;
            ema_chan[j] += w * ch;
            chamt[j] += e[2] * w * ch;
        }
        float row[18] = {float(id),     e[4],  e[5],  e[6],  e[7],   e[8],
                         e[9],          e[10], e[11], u[0],  u[1],   u[2],
                         log1pf(ag[0]), ag[1], ag[4], ag[9], ag[10], float(ag[0] == 1)};
        for (int j = 0; j < 18; j++) {
            attr[j].add(row[j]);
            if (r < H) current[j].add(row[j]);
        }
        who.put(id);
        if (r < H) whonow.put(id);
    }
    if (n) {
        counts.add(lock);
        daily.add(sum);
        coarse.add(pcnt);
        week_amt.add(week);
    }
    wr.add(ndays, periods, nrun, nshort, peakday, n / (age + 1.01), float(ndays) / (age + 1.01));
    for (auto& z : all) {
        wr.add(z.n, z.days, z.center(), z.flag.avg());
        if (!amz) wr.add(z.amt, z.price.avg());
    }
    for (auto& z : by) {
        wr.add(z.n, z.days, z.flag.avg());
        if (!amz) wr.add(z.amt, z.price.avg());
    }
    for (auto& z : fine) {
        wr.add(z.n);
        if (!amz) wr.add(z.amt, z.flag.avg(), z.price.hi(), z.price.sd());
    }
    for (auto& z : annual) wr.add(z.n, z.days, z.amt);
    for (const auto& z : {first, mostrec, by[0], by[1], all[17]}) {
        wr.add(z.n, z.peak, z.center(), z.flag.avg());
        if (!amz) {
            wr.add(z.amt);
            wr.stats(z.price);
        } else
            wr.stats(z.rating);
    }
    for (int k = 0; k < 5; k++) {
        wr.add(ema[k], ema_chan[k]);
        if (!amz) wr.add(amt[k], chamt[k]);
    }
    for (int k = 0; k < 2; k++) wr.add(channel_time[k], channel_cnt[k], revenue[k]);
    wr.add(p1, p2, by[0].amt / (.1 + by[1].amt), by[0].n / (1. + by[1].n), by[0].n / (1. + n),
           prices.hi() > 0 ? by[0].price.avg() / prices.hi() : -1,
           prices.hi() > 0 ? mostrec.price.avg() / prices.hi() : -1, ema[0] / (1 + ema[2]));
    for (auto& z : {gaps, counts, daily, coarse, week_amt}) wr.stats(z);
    for (int j = 0; j < 18; j++) wr.add(attr[j].avg(), attr[j].sd(), current[j].avg(), current[j].sd());
    who.emit(wr);
    whonow.emit(wr);
    for (int j : {2, 5, 10, 20, 50, 100}) wr.add(n >= j ? lag(b - j) : -1);
    wr.add((by[0].n + 1.) / (coarse.avg() + 1.1), ema[1] / (1 + ema[3]), (n + 1.) / (age + 1.01),
           (by[0].amt + .1) / (first.amt + .1), float(peak) / max(n, 1), (n + 1.) / (1 + periods),
           rec / (gaps.avg() + 1.1));
}

extern "C" int history(int amz, int isuser, int t, int count, const I* queries, const I* ptr,
                       const float* events, int w, const float* opposite, const float* table, int tw,
                       float* output, int ow) {
    Events ev{ptr, events, w};
    int width = 0;
#pragma omp parallel for schedule(dynamic, 256) num_threads(10)
    for (int ix = 0; ix < count; ix++) {
        int id = queries[ix];
        int a = ptr[id], b = ev.end(id, t);
        Write wr{output + int64_t(ix) * ow};
        if (isuser)
            user_features(wr, amz, t, a, b, ev, opposite, table, tw);
        else
            item_features(wr, amz, t, a, b, ev, opposite, table, tw);
        if (ix == 0) width = wr.n;
        assert(wr.n <= ow);
    }
    return width;
}
