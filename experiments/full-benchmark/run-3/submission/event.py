"""Invitation, response and neighbourhood dynamics in a partially observed social graph."""

import sys

import numpy as np
import pandas as pd
import polars as pl
from common import SEED, Data, cat, log
from groups import Group, keys
from scipy.special import expit, logit

DAY = pd.Timedelta(days=1)


def read(d):
    user = d.db("users", "joinedAt").sort("user_id").to_pandas().set_index("user_id")
    friends = d.db("user_friends")
    nf = friends.group_by("user").len().drop_nulls().to_pandas().set_index("user").len
    user["degree"] = nf.reindex(user.index).fillna(0)
    friends = friends.drop_nulls().to_pandas().sort_values("user")
    # Maintain event-level counts even for participants not in the user table
    all_events = d.db(
        "events",
        "start_time",
        ["event_id", "user_id", "start_time", "country", "state", "city", "lat", "lng"],
    )
    a = d.db("event_attendees", "start_time")
    m = a.group_by("event").agg(
        pl.len().alias("total"),
        pl.col("user_id").count().alias("known"),
        *[
            (pl.col("status") == j).sum().alias("event_" + j)
            for j in ("yes", "maybe", "invited", "no")
        ],
    )
    event = (
        all_events.join(m, left_on="event_id", right_on="event", how="inner")
        .to_pandas()
        .set_index("event_id")
    )
    event["ap"] = (event.event_yes + event.event_maybe) / event.total
    event["yp"] = event.event_yes / event.total
    event["no_p"] = event.event_no / event.total
    event["kp"] = event.known / event.total
    event["logsize"] = np.log(event.total)
    event["h_loc"] = event.lat.notna()
    event["h_owner"] = event.user_id.notna()
    event["hour"] = event.start_time.dt.hour
    event["weekday"] = event.start_time.dt.weekday
    event["wkend"] = event.weekday >= 5
    event["coord"] = keys(event.lat.round(2).astype(str) + "," + event.lng.round(2).astype(str))
    event["city"] = keys(event.city)
    a = (
        a.drop_nulls()
        .to_pandas()
        .sort_values(["user_id", "start_time"], ascending=[True, False])
        .reset_index(drop=True)
    )
    a = a.join(event.drop(columns=["start_time", "user_id"]), on="event")
    a["owner"] = a.event.map(event.user_id)
    a["self"] = a.user_id == a.owner
    a["rid"] = np.arange(len(a))
    a["attend"] = a.status.isin(["yes", "maybe"])
    a["inv"] = a.status == "invited"
    a["yes"] = a.status == "yes"
    a["maybe"] = a.status == "maybe"
    a["no"] = a.status == "no"
    # event_interest may include expressions of interest in as-yet unheld events;
    # use a pending flag, never features from any future event.
    interests = (
        d.db("event_interest", "timestamp")
        .to_pandas()
        .sort_values(["user", "timestamp"], ascending=[True, False])
    )
    interests["estart"] = interests.event.map(
        all_events.select(["event_id", "start_time"]).to_pandas().set_index("event_id").start_time
    )
    u = user.copy()
    u["sex"] = u.gender.map({"male": 1.0, "female": 0.0})
    u["age"] = 2012 - u.birthyear
    u["lang"] = u.locale.str.split("_").str[0]
    u["country"] = u.locale.str.split("_").str[-1]
    u["place"] = u.location.str.split(" ").str[-1]
    u["loclen"] = u.location.str.len()
    u["locmiss"] = u.location.isna()
    u["localeUS"] = u.locale == "en_US"
    u["localeID"] = u.locale == "id_ID"
    u["when"] = u.joinedAt.dt.hour
    u["local_h"] = (u.when + u.timezone / 60) % 24
    u["weekday"] = u.joinedAt.dt.weekday
    u["weekend"] = u.weekday >= 5
    for k in ["lang", "country", "place", "locale", "location"]:
        u[k] = keys(u[k].to_numpy())
    u["join_day"] = (u.joinedAt - pd.Timestamp("2012-01-01")) / DAY
    u = u.drop(columns="gender")
    log("event info", u.shape, a.shape, interests.shape)
    return u, a, friends, interests


def history(a, t, n):
    h = a[a.start_time <= t]
    v = h.user_id.to_numpy()
    age = ((t - h.start_time) / DAY).to_numpy()
    g = Group(v)
    D = {}
    weeks = np.floor(age / 7).astype(int)
    weeks = np.maximum(0, weeks)
    s = np.r_[True, weeks[1:] != weeks[:-1]]
    s[g.s] = True
    ss = np.flatnonzero(s)
    gs = Group(v[ss])
    D["weekend_pct"] = g.mean(h.wkend.to_numpy())
    D["active_weeks"] = gs.cnt
    D["events_per_week"] = g.cnt / gs.cnt
    D["lastweek"] = weeks[g.s]
    D["vol_last"] = np.diff(np.r_[ss, len(h)])[gs.s]
    for key in ["total", "attend", "yes", "maybe", "inv", "no"]:
        x = np.ones(len(v), bool) if key == "total" else h[key].values
        num = g.sum(x)
        D[key] = num
        D[key + "_first"] = g.max(np.where(x, age, -1))
        D[key + "_last"] = g.min(np.where(x, age, 1000))
        D[key + "_prev"] = x[g.s]
        D[key + "_prop"] = num / g.cnt
        D[key + "_wkprop"] = num / (gs.cnt + 1)
        nweek = np.add.reduceat(x, ss)
        D[key + "_weeks"] = gs.sum(nweek > 0)
        D[key + "_max"] = gs.max(nweek)
        if key in ["attend", "inv", "total"]:
            D[key + "_second"] = gs.sum(nweek >= 2)
            D[key + "_three"] = gs.sum(nweek >= 3)
            D[key + "_lastwk"] = nweek[gs.s]
            D[key + "_sd"] = gs.std(nweek)
            D[key + "_wkavg"] = gs.mean(nweek > 0)
            D[key + "_age"] = g.mean(np.where(x, age, 0)) * g.cnt / np.maximum(1, num)
            D[key + "_samewkday"] = g.sum(x & (age % 7 < 1))
            for days in [7, 21, 49]:
                D[key + f"_decay{days}"] = g.sum(np.exp(-age / days) * x)
        for days in (
            [2, 5, 7, 10, 14, 21, 28, 42, 70] if key in ["total", "attend", "inv"] else [7, 14, 28]
        ):
            y = (age < days) & x
            D[key + str(days)] = g.sum(y)
        if key in ["attend", "inv"]:
            for days in [7, 14, 21, 28, 70]:
                D[key + "prop" + str(days)] = D[key + str(days)] / (D["total" + str(days)] + 0.2)
    D["a_sm"] = (D["attend"] + 0.45) / (D["total"] + 1.5)
    D["a_recent"] = (D["attend14"] + 0.45) / (D["total14"] + 1.5)
    D["a_recent_exp"] = (D["attend_decay21"] + 0.4) / (D["total_decay21"] + 1.5)
    D["inv_rate"] = D["inv"] / (D["total_first"] + 7)
    D["n_rate"] = D["total"] / (D["total_first"] + 7)
    D["inv_dif"] = D["inv7"] * 2 - D["inv14"]
    D["vol_change"] = (D["total14"] + 1) / (D["total42"] + 2)
    D["invprop_sm"] = (D["inv"] + 1) / (D["total"] + 1.5)
    D["respond"] = 1 - D["inv_prop"]
    D["burst"] = D["total_max"] / D["total"]
    D["lag2"] = g.nth(age, 2)
    D["lag5"] = g.nth(age, 5)
    D["days"] = g.nunique(age.astype("int32"))
    D["dow_n"] = g.nunique(h.weekday.values)
    for k in [
        "total",
        "known",
        "ap",
        "yp",
        "no_p",
        "kp",
        "logsize",
        "h_loc",
        "h_owner",
        "hour",
        "weekday",
        "self",
        "lat",
        "lng",
    ]:
        a = h[k].to_numpy(dtype="float32")
        a = np.nan_to_num(a, nan=-200.0)
        g.agg(
            D,
            "e" + k,
            a,
            "mean min max last std" if k in ["total", "known", "ap", "yp", "kp"] else "mean last",
        )
        if k in ["total", "ap", "known", "logsize"]:
            selected = h.attend.values
            D["a" + k] = g.sum(a * selected) / np.maximum(1, D["attend"])
            D["r" + k] = g.sum(a * (age < 14)) / np.maximum(1, D["total14"])
    for k in ["coord", "city", "hour"]:
        num = g.nunique(h[k].to_numpy(dtype="int32"))
        D[k + "_uniq"] = num
        D[k + "_div"] = num / g.cnt
    start = h.start_time.dt.dayofweek.to_numpy() * 24 + h.start_time.dt.hour.to_numpy()
    D["periodic"] = g.cnt - g.nunique(start)
    X = pd.DataFrame(D, index=g.id, dtype="float32")
    return X


def interest_features(i, t):
    a = i[i.timestamp <= t]
    if len(a) == 0:
        return pd.DataFrame()
    g = Group(a.user.to_numpy())
    age = ((t - a.timestamp) / DAY).to_numpy()
    D = {}
    pending = (a.estart.isna() | (a.estart > t)).to_numpy()
    D["recent"] = age[g.s]
    for k in ["n", "invited", "interested", "not_interested"]:
        x = np.ones(len(a), bool) if k == "n" else a[k].values > 0
        D[k] = g.sum(x)
        D[k + "open"] = g.sum(x & pending)
        D[k + "day"] = g.sum(x & (age < 8))
        D[k + "gap"] = g.min(np.where(x, age, 1000))
        D[k + "recent"] = g.sum(x & pending & (age < 10))
    return pd.DataFrame(D, index=g.id, dtype="float32").add_prefix("int_")


def social(X, f, a, t, n):
    # Only use known neighbours for dynamic user properties.
    f0 = f[f.user.isin(X.index) & f.friend.isin(X.index)]
    v = f0.user.to_numpy()
    g = Group(v)
    D = {}
    D["kn"] = g.cnt
    D["kprop"] = g.cnt / (X.degree.loc[g.id].values + 1)
    for k in [
        "degree",
        "join_day",
        "age",
        "sex",
        "timezone",
        "locale",
        "location",
        "total",
        "attend",
        "inv",
        "inv14",
        "attend14",
        "total14",
        "a_sm",
        "int_n",
        "int_nopen",
        "int_invitedrecent",
    ]:
        r = X[k] if k in X else pd.Series(index=X.index, dtype=float)
        z = r.reindex(f0.friend).to_numpy()
        np.isnan(z)
        z = np.nan_to_num(z)
        if k in ["timezone", "locale", "location", "sex"]:
            D[k + "match"] = g.mean(z == r.reindex(v).values)
        if k in ["degree", "age", "sex", "join_day", "timezone"]:
            D[k + "mean"] = g.mean(z)
            D[k + "std"] = g.std(z)
        elif k in ["locale", "location"]:
            continue
        else:
            D[k + "sum"] = g.sum(z)
            D[k + "mean"] = g.mean(z)
            D[k + "max"] = g.max(z)
            D[k + "pos"] = g.sum(z > 0)
            D[k + "prob"] = g.mean(z > 0)
    S = pd.DataFrame(D, index=g.id, dtype="float32").add_prefix("f_")
    # Group activity via co-invitations; counts are aggregated over past events only.
    h = a[(a.start_time <= t) & (a.start_time > t - 35 * DAY) & a.user_id.isin(X.index)]
    if len(h) == 0:
        return S
    v = h.user_id.values
    e = keys(h.event.values)
    g = Group(v)
    E = {}
    c = np.bincount(e)[e]
    for k in ["total", "inv14", "attend14", "a_sm", "degree", "int_nopen"]:
        y = X[k].fillna(0).loc[v].values if k in X else np.zeros(len(v))
        w = (np.bincount(e, weights=y)[e] - y) / np.maximum(c - 1, 1)
        g.agg(E, k, w, "mean max last")
    return pd.concat([S, pd.DataFrame(E, index=g.id, dtype="float32").add_prefix("co_")], axis=1)


def snapshot(user, a, f, i, t):
    u = user[user.joinedAt <= t].copy()
    u["days_join"] = (t - u.joinedAt) / DAY
    u = u.drop(columns="joinedAt")
    h = history(a, t, len(user))
    x = u.join(h).join(interest_features(i, t))
    s = social(x, f, a, t, len(user))
    x = x.join(s)
    # Locale and place activity, with pooling of sparse groups
    D = {}
    for gr in ["timezone", "location", "locale"]:
        ind = keys(x[gr].to_numpy())
        c = np.bincount(ind)[ind]
        D[gr + "_n"] = c
        for k in ["total", "degree", "inv", "attend", "attend14", "inv14", "int_n"]:
            v = x[k].fillna(0).to_numpy() if k in x else np.zeros(len(x))
            D[gr + "_" + k] = (np.bincount(ind, weights=v)[ind] - v) / (c + 3)
        D[gr + "_rate"] = (D[gr + "_attend"] + 0.1) / (D[gr + "_total"] + 0.5)
        D[gr + "_recent"] = (D[gr + "_attend14"] + 0.1) / (
            D[gr + "_attend14"] + D[gr + "_inv14"] + 0.5
        )
    x = pd.concat([x, pd.DataFrame(D, index=x.index)], axis=1)
    x["freqfriend"] = x.degree / (1 + x.total.fillna(0))
    x["active_after"] = x.days_join - x.total_first
    x["friend_rate"] = (x.f_attend14sum + 0.5) / (x.f_total14sum + 1.8)
    x["joinedrecent"] = x.days_join < 14
    x["day"] = (t - pd.Timestamp("2012-01-01")).days
    return x.astype("float32")


def feature_set(d):
    user, a, f, i = read(d)
    xs = []
    # extra supervised origins; the selection and targets are from historical RSVP rows
    for t in [d.cut] + list(
        pd.date_range(d.cut - 7 * DAY, pd.Timestamp("2012-07-12"), freq=-3 * DAY)
    ):
        x = snapshot(user, a, f, i, t)
        if t == d.cut:
            x.to_parquet(d.work / "q.parquet")
        else:
            y = (
                a[(a.start_time > t) & (a.start_time <= t + 7 * DAY)]
                .groupby("user_id")[["attend", "inv"]]
                .sum()
            )
            x = x.loc[x.index.intersection(y.index)].copy()
            x["Y"] = y.attend
            x["I"] = y.inv
            xs.append(x)
    pd.concat(xs).to_parquet(d.work / "x.parquet")
    log("event features", len(xs))


def models(d):
    from sklearn.ensemble import ExtraTreesClassifier

    x = pd.read_parquet(d.work / "x.parquet")
    q = pd.read_parquet(d.work / "q.parquet").reindex(columns=x.columns.drop(["Y", "I"]))
    y = x.pop("Y").values
    ign = x.pop("I").values
    w = np.exp(0.009 * (x.day - x.day.max()).values)
    # Reduced view emphasizing own history, responses and personal network
    drop = (
        "co_",
        "f_",
        "int_",
        "place_",
        "location_",
        "timezone_",
        "locale_",
        "eap",
        "eyp",
        "ekp",
        "elogsize",
        "eno_",
        "elat",
        "elng",
        "ehour_",
        "etotal_",
        "eknown",
        "eweekday",
        "eh_",
        "eself",
        "day",
        "join_day",
    )
    base = [k for k in x if not k.startswith(drop)]
    base += [
        "f_kn",
        "f_kprop",
        "int_n",
        "int_recent",
        "int_interested",
        "int_invited",
        "f_degreemean",
        "location_n",
        "eap_mean",
        "eknown_mean",
        "eap_last",
        "eknown_last",
        "ekp_last",
        "day",
        "eap_std",
    ]
    q = q.reindex(columns=x.columns)
    log("training on historic invitation windows", x.shape)

    def fit(cols, mask, target, it, depth, seed):
        return cat(
            x.loc[mask, cols],
            target[mask],
            q[cols],
            it=it,
            depth=depth,
            lr=0.08,
            wt=w[mask],
            seed=seed,
            params={"rsm": 0.6, "border_count": 48},
        )

    allrows = np.ones(len(x), bool)
    r = x.attend14.values > 0

    def estimate(mask):
        leaf = 10 if mask is r else 24
        et = ExtraTreesClassifier(
            n_estimators=400, min_samples_leaf=leaf, n_jobs=9, random_state=SEED
        ).fit(x.iloc[mask].fillna(-1), y[mask] > 0, sample_weight=w[mask])
        a = et.predict_proba(q.fillna(-1))[:, 1]
        b = np.mean([fit(base, mask, y > 0, 110, 5, i) for i in [0, 1, 2]], axis=0)
        c = np.mean(
            [fit(x.columns, mask, y > 0, 115, depth, i) for i, depth in enumerate([4, 5, 6])],
            axis=0,
        )
        return 0.32 * a + 0.39 * b + 0.29 * c

    both = estimate(allrows)
    repeat = estimate(r)
    s = 0.68 * repeat + 0.32 * both
    p = np.where(q.attend14 > 0, s, both)

    def save(name, vals, cl=True):
        ix = d.query("user-" + name).user
        d.output("user-" + name, pd.Series(vals, index=q.index).reindex(ix).fillna(0).values, cl)

    save("repeat", s)
    # Estimate the integer conditional median, not the conditional mean.
    two = fit(base, allrows, y >= 2, 95, 5, 0)
    save("attendance", (p > 0.543).astype(float) + ((two > 0.53) & (p > 0.65)), False)
    ignore = []
    # Also supervise the more prevalent event >=2: its ordering generalized
    # particularly well at the validation cutoff.
    for threshold in [2, 3]:
        pred = [fit(base, allrows, ign >= threshold, 80, 4, i) for i in [1, 2, 3]]
        pred += [fit(x.columns, allrows, ign >= threshold, 110, 5, 0)]
        ignore.append(np.mean(pred, axis=0))
    save("ignore", expit(0.63 * logit(ignore[0]) + 0.37 * logit(ignore[1]) - 0.52))


if __name__ == "__main__":
    d = Data("event", "--val" in sys.argv)
    feature_set(d)
    models(d)
