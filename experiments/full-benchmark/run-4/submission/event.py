"""Weekly event responses. Relational features include exposure to large
invitations, local cohort activity, co-attendance, and the friend graph."""

import numpy as np
import pandas as pd
import polars as pl
import scipy.sparse as sp
from common import DEV, TD, Data, cat, log, pfn

DAY = TD(days=1)


class Features:
    def __init__(self, db):
        u = db.table("users", "joinedAt").set_index("user_id")
        f = db.scan("user_friends").collect().drop_nulls("user")
        us = sorted(set(f["user"].unique().to_list()) | set(u.index))
        self.size = max(us) + 1
        self.u = u.reindex(np.arange(self.size))
        self.nf = f.group_by("user").len().to_pandas().set_index("user")["len"].reindex(self.u.index)
        f = f.drop_nulls().filter(pl.col("friend") < self.size)
        self.graph = sp.coo_matrix(
            (np.ones(len(f)), (f["user"].to_numpy(), f["friend"].to_numpy())), shape=(self.size,) * 2
        ).tocsr()
        self.graph = self.graph.maximum(self.graph.T)
        self.deg = self.graph.sum(1).A.ravel()
        self.it = db.table("event_interest", "timestamp")
        self.e = (
            db.scan("events", "start_time")
            .drop_nulls("user_id")
            .select("event_id", "user_id", "start_time")
            .collect()
            .to_pandas()
        )
        a = db.scan("event_attendees", "start_time").collect()
        b = a.group_by("event").agg(
            n=pl.len(),
            kin=pl.col("user_id").count(),
            inv=(pl.col("status") == "invited").sum(),
            yes=(pl.col("status") == "yes").sum(),
            no=(pl.col("status") == "no").sum(),
            may=(pl.col("status") == "maybe").sum(),
            kinv=((pl.col("status") == "invited") & pl.col("user_id").is_not_null()).sum(),
        )
        a = (
            a.drop_nulls("user_id")
            .join(b, on="event", how="left")
            .sort(["start_time", "event", "user_id"])
            .to_pandas()
        )
        a["take"] = (a.yes + a.may) / (a.n + 1)
        a["pass"] = a.inv / (a.n + 1)
        a["intensity"] = a.kin / a.n
        a["eff"] = (a.kinv + 1) / (a.kin + 1)
        a["local_n"] = a.kin - a.kinv
        a["go"] = a.status.isin(["yes", "maybe"]).astype(int)
        a["wait"] = a.status.eq("invited").astype(int)
        a["decline"] = a.status.eq("no").astype(int)
        a["sure"] = a.status.eq("yes").astype(int)
        a["maybe"] = a.status.eq("maybe").astype(int)
        a["respond"] = 1 - a.wait
        a["lsize"] = np.log(a.n)
        a["dow"] = a.start_time.dt.dayofweek
        a["hour"] = a.start_time.dt.hour
        a["solo"] = (a.kin <= 1).astype(int)
        a["crowd"] = (a.kin >= 15).astype(int)
        self.a = a.rename(columns={"user_id": "u"})

    def matrix(self, t):
        # All feature calculations are on the DB, independent of the query list.
        u = self.u
        graph = self.graph
        deg = self.deg
        x = pd.DataFrame(index=u.index)
        x["size"] = self.nf
        x["deg"] = deg
        x["pct"] = x.deg / (x["size"] + 1)
        here = u.joinedAt <= t
        x["age"] = (t - u.joinedAt) / DAY
        x["age"] = x.age.clip(lower=-1)
        x["tz"] = u.timezone.where(here)
        x["male"] = (u.gender == "male").astype(float).where(here)
        x["birth"] = u.birthyear.where(here)
        x["en"] = u.locale.eq("en_US").astype(float).where(here)
        x["joined"] = ((u.joinedAt.dt.hour + u.timezone / 60) % 24).where(here)
        x["uid"] = u.index
        x["density"] = u.joinedAt.dt.floor("D").where(here).map(u.joinedAt[here].dt.floor("D").value_counts())
        it = self.it[self.it.timestamp <= t]
        agg = it.groupby("user").agg(
            seen=("user", "size"),
            int_sum=("interested", "sum"),
            int_inv=("invited", "sum"),
            int_no=("not_interested", "sum"),
            int_last=("timestamp", "max"),
        )
        agg.int_last = (t - agg.int_last) / DAY
        x = x.join(agg)
        x["created"] = self.e[self.e.start_time <= t].groupby("user_id").size()
        a = self.a[self.a.start_time <= t].copy()
        a["days"] = (t - a.start_time) / DAY
        a["week"] = a.days.floordiv(7)
        a["day"] = a.days.floordiv(1)
        a["last_gap"] = a.groupby("u").days.diff().abs()
        a["after"] = a.days <= a.u.map(x.age)
        a["close"] = (a.days - a.u.map(x.age)).abs() < 7
        a["weekend"] = a.dow >= 5
        counts = ["go", "sure", "maybe", "decline", "wait", "respond"]
        parts = [x]
        for k in (0, 7, 14, 28, 56):
            b = a if not k else a[a.days < k]
            g = b.groupby("u")
            df = g[counts].sum()
            df["total"] = g.size()
            df["active"] = g.day.nunique()
            df["nweeks"] = g.week.nunique()
            for col in ["go", "wait", "decline", "sure", "maybe"]:
                df["r" + col] = df[col] / df.total
            df["rate"] = (df.go + 0.38) / (df.total + 2)
            df["perday"] = df.total / df.active
            df["perweek"] = df.total / df.nweeks
            df["waitwk"] = df.wait / df.nweeks
            df["gowk"] = df.go / df.nweeks
            if k in (0, 14):
                df["idays"] = g.days.max()
                for col in ["go", "wait", "respond"]:
                    dg = b[b[col] == 1].groupby("u")
                    df[col + "days"] = dg.day.nunique()
                    df[col + "weeks"] = dg.week.nunique()
                    df[col + "fr"] = df[col + "weeks"] / df.nweeks
                df["replyrate"] = (df.go + 0.4) / (df.respond + 1)
                df["invrate"] = (df.wait + 1) / (1 + df.idays / 7)
                df["freq"] = (df.total) / (1 + df.idays / 7)
            parts.append(df.add_suffix(str(k)))
        for col in ["go", "wait", "sure", "maybe", "decline", "respond", "all"]:
            g = a.groupby("u") if col == "all" else a[a[col] == 1].groupby("u")
            parts.append(g.days.agg(["min", "max", "mean"]).add_prefix("days" + col))
            if col in ["go", "all", "wait"]:
                ag = g[
                    [
                        "lsize",
                        "kin",
                        "intensity",
                        "eff",
                        "local_n",
                        "take",
                        "pass",
                        "weekend",
                        "solo",
                        "crowd",
                    ]
                ].mean()
                if col == "all":
                    ag = ag.join(
                        g[["n", "kin", "take", "last_gap", "days", "yes", "may"]]
                        .agg(["min", "max", "std"])
                        .pipe(lambda m: m.set_axis(["_".join(q) for q in m.columns], axis=1))
                    )
                    ag = ag.join(g[["last_gap", "after", "close", "dow", "hour"]].mean())
                    ag = ag.join(
                        g[["hour", "dow", "kin", "take", "pass", "lsize", "go", "wait", "decline"]]
                        .last()
                        .add_prefix("last")
                    )
                parts.append(ag.add_prefix(col + "_"))
        ww = (
            a.groupby(["u", "week"])
            .agg(go=("go", "sum"), wait=("wait", "sum"), cnt=("u", "size"))
            .reset_index()
        )
        ww["going"] = (ww.go > 0).astype(float)
        ww["ign"] = (ww.wait > 2).astype(float)
        ww = ww.sort_values("week")
        ww["rank"] = ww.groupby("u").cumcount()
        parts.append(
            ww[ww["rank"] < 2].groupby("u")[["go", "going", "ign", "wait", "cnt"]].mean().add_prefix("prev_")
        )
        weekly = ww.groupby("u")[["go", "going", "ign", "wait", "cnt", "week"]].agg(
            ["mean", "sum", "std", "max", "first"]
        )
        weekly.columns = ["wk_" + a1 + "_" + b for a1, b in weekly.columns]
        parts.append(weekly)
        x = pd.concat(parts, axis=1).reindex(u.index)
        x["smoothwk"] = (x.wk_going_sum + 1) / (x.nweeks0 + 4)
        x["smign"] = (x.wk_ign_sum + 0.5) / (x.nweeks0 + 3)
        x["expg"] = x.go0 - 0.15 * x.total0
        x["nogo"] = x.total0 - x.go0
        x["delta"] = x.dayswaitmin - x.daysgomin
        # neighborhood aggregations, including friends with no events
        active = x.total0.notna().astype(float)
        e = graph @ active.to_numpy()
        neig = pd.DataFrame(index=x.index)
        neig["active_friends"] = e
        neig["afshare"] = e / np.maximum(1, deg)
        for col in [
            "size",
            "deg",
            "birth",
            "male",
            "age",
            "tz",
            "pct",
            "rate0",
            "total0",
            "wait0",
            "go0",
            "rgo0",
            "rate14",
            "total14",
            "respond0",
            "wk_ign_mean",
            "wk_going_mean",
            "daysallmin",
            "all_kin",
            "all_lsize",
        ]:
            s = x[col].astype(float)
            v = graph @ s.fillna(0).to_numpy()
            cnt = graph @ s.notna().astype(float).to_numpy()
            neig["fr_" + col] = v / np.where(cnt > 0, cnt, np.nan)
            if col in ("birth", "age", "size", "deg", "tz", "rgo0", "rate0", "total0"):
                neig["dx_" + col] = s - neig["fr_" + col]
            if col in ("wait0", "go0", "rate14", "total0"):
                neig["sum_" + col] = v
        x = x.join(neig)
        # Co-attendee characteristics. Remove self from within-event means.
        pairs = a[["u", "event", "kin"]].copy()
        for col in [
            "total0",
            "go0",
            "rgo0",
            "rate0",
            "wk_ign_mean",
            "age",
            "size",
            "birth",
            "deg",
            "total14",
            "daysallmin",
        ]:
            pairs[col] = pairs.u.map(x[col])
        pcol = list(pairs.columns[3:])
        co = pairs.groupby("event")[pcol].transform("sum") - pairs[pcol]
        co = co.div((pairs.kin - 1).replace(0, np.nan), axis=0).groupby(pairs.u).mean()
        x = x.join(co.add_prefix("co_"))
        for col in ["location", "timezone", "locale"]:
            s = u[col].where(here)
            tmp = pd.DataFrame(index=x.index)
            tmp["size"] = s.map(s.value_counts())
            tmp["density"] = active.groupby(s).transform("mean")
            for c in ("total0", "rgo0", "wk_going_mean", "wk_ign_mean", "size", "deg", "rate14", "total14"):
                tmp[c + "avg"] = x[c].groupby(s).transform("mean")
            x = x.join(tmp.add_prefix(col + "_"))
        return x.astype("float32").replace([np.inf, -np.inf], np.nan)

    def label(self, t):
        a = self.a
        b = a[(a.start_time > t) & (a.start_time <= t + 7 * DAY)]
        return b.groupby("u").agg(att=("go", "sum"), ign=("wait", lambda s: int(s.sum() > 2)))


def generate(db):
    cache = db.cache / "event.pkl"
    if DEV and cache.exists():
        return pd.read_pickle(cache)
    f = Features(db)
    train = []
    for i in range(7, 146):
        if i % 7 not in (0, 2, 4):
            continue
        t = db.cut - i * DAY
        lb = f.label(t)
        if len(lb) < 100:
            continue
        x = f.matrix(t).reindex(lb.index)
        x["att"] = lb.att
        x["ign"] = lb.ign
        x["day"] = i
        train.append(x)
        if i % 7 == 0:
            log("built", t, len(x))
    v = f.matrix(db.cut)
    x = pd.concat(train)
    if DEV:
        pd.to_pickle((x, v), cache)
    return x, v


def main():
    db = Data("event")
    x, z = generate(db)
    days = x.pop("day")
    att = x.pop("att")
    ign = x.pop("ign")
    log("features", x.shape, z.shape)
    # Compact input for the in-context learner. Each fit uses non-overlapping weeks.
    skip = [
        "all_",
        "co_",
        "fr_",
        "sum_",
        "dx_",
        "location_",
        "timezone_",
        "locale_",
        "go_",
        "wait_",
        "daysmaybe",
        "dayssure",
        "daysdecline",
    ]
    cols = [c for c in x.columns if not (c.startswith(tuple(skip)) or c.endswith(("56", "28", "7", "_std")))]
    cols += [
        "all_lsize",
        "all_kin",
        "all_solo",
        "all_last_gap",
        "co_rate0",
        "fr_total0",
        "fr_rgo0",
        "location_rgo0avg",
        "location_density",
        "location_wk_ign_meanavg",
        "location_size",
        "fr_size",
        "fr_deg",
    ]
    compact = [
        "size",
        "deg",
        "pct",
        "birth",
        "male",
        "tz",
        "age",
        "en",
        "seen",
        "created",
        "active_friends",
        "afshare",
        "fr_size",
        "fr_deg",
        "fr_age",
        "fr_total0",
        "fr_rate0",
        "fr_birth",
        "co_rate0",
        "location_density",
        "location_size",
        "location_wk_ign_meanavg",
        "location_wk_going_meanavg",
        "all_lsize",
        "all_solo",
        "all_intensity",
        "all_crowd",
        "all_kin",
        "daysallmin",
        "daysallmax",
        "daysgomin",
        "dayswaitmin",
        "daysgomax",
        "prev_going",
        "prev_go",
        "prev_wait",
        "smoothwk",
        "smign",
        "expg",
        "nogo",
        "delta",
        "wk_go_mean",
        "wk_wait_mean",
        "wk_ign_mean",
        "wk_going_mean",
        "wk_go_max",
        "wk_wait_max",
        "wk_cnt_max",
    ]
    compact += [
        k + str(s)
        for s in [0, 14, 28]
        for k in [
            "go",
            "wait",
            "sure",
            "maybe",
            "decline",
            "total",
            "nweeks",
            "rgo",
            "rwait",
            "perweek",
            "gowk",
            "waitwk",
        ]
    ] + [k + "0" for k in ["goweeks", "waitweeks", "gofr", "waitfr", "invrate", "freq", "replyrate"]]
    # The repeat and count questions share an endpoint. Model the first CDF
    # crossing, using everyone in the broader study population as supervision.
    for kind, response in [("attend", (att > 0).astype(int)), ("ignore", ign)]:
        tasks = ["user-attendance", "user-repeat"] if kind == "attend" else ["user-ignore"]
        preds = []
        pp = []
        for i, k in enumerate([0, 2, 4]):
            idx = (days % 7 == k).values
            X = x.iloc[idx]
            y = response.iloc[idx].values
            w = np.exp(-days.values[idx] / 105.0) * np.where(X.age < 0, 0.6, 1.0)

            def boost(keys):
                return np.mean(
                    [
                        cat(
                            X[keys],
                            y,
                            z[keys],
                            n=[116, 197, 158][j],
                            d=[4, 5, 6][j],
                            lr=0.058,
                            w=w,
                            l2=5,
                            seed=i * 31 + j,
                        )
                        for j in range(3)
                    ],
                    0,
                )

            if kind == "attend":
                preds.append(0.6 * boost(list(X)) + 0.4 * boost(compact))
            else:
                preds.append(boost(compact))
                p = pfn(X[cols], y, z[cols], n=9, seed=i + 3, fit_mode="fit_with_cache")
                if i < 2:
                    p = 0.68 * p + 0.32 * pfn(
                        X[compact], y, z[compact], n=7, seed=50 + i, fit_mode="fit_with_cache"
                    )
                pp.append(p)
        p = np.mean(preds, 0)
        if pp:
            p = 0.15 * p + 0.85 * np.average(pp, axis=0, weights=[0.4, 0.34, 0.26])
        for task in tasks:
            out = pd.Series(p, index=z.index).reindex(db.query(task).user).fillna(0.2).values
            if task == "user-attendance":
                out = (out > 0.55).astype(float)
            db.emit(task, out)


if __name__ == "__main__":
    main()
