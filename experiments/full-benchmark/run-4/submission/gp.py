"""Extrapolate driver trajectories with preseason instances from historical seasons."""

import numpy as np
import pandas as pd
from common import cat


def history(db):
    g = db.table("results", "date").sort_values("date")
    g["team"] = g.constructorId.map(db.table("constructors").set_index("constructorId").name)
    q = db.table("qualifying", "date").sort_values("date")
    g = g.merge(q[["raceId", "driverId", "position"]].rename(columns={"position": "qual"}), how="left")
    g = g.rename(columns={"positionOrder": "result"})
    dr = db.table("drivers").set_index("driverId")
    g["qual"] = g.qual.fillna(g.grid.where(g.grid > 0)).fillna(g.result)
    g["yr"] = g.date.dt.year
    field = g.groupby("raceId").result.transform("max")
    g["width"] = field
    g["dnf"] = g.statusId != 1
    g["pole"] = g.qual <= 3
    g["win"] = g.result == 1
    g["podium"] = g.result <= 3
    g["batch"] = g.qual <= 8
    g["second"] = g.result <= 8
    for k in ["qual", "result"]:
        val = g[k] / field
        g[k + "rate"] = val
        g[k + "mate"] = (2 * (val - val.groupby([g.team, g.raceId]).transform("mean"))).clip(-0.5, 0.5)
    g["pace"] = 0.55 * g.qualrate + 0.45 * g.resultrate
    g["talent"] = 0.70 * g.qualmate + 0.30 * g.resultmate
    return dr, g


def grid(dr, g, t, prior=None):
    end = t.year
    past = g[(g.yr >= end - 9) & (g.yr < end)].copy()
    past["age"] = (past.date - past.driverId.map(dr.dob)).dt.days / 365
    rec = past[past.yr == end - 1].copy()
    last = past.groupby("driverId").last()
    team = last.team.reindex(dr.index)
    if prior:
        team = dr.driverRef.map(prior).fillna(team)
    age = (t - dr.dob).dt.days / 365
    field = rec.width.median()
    pct = past.dnf.mean()
    D = {
        "age": age,
        "height": field,
        "prev": rec.dnf.mean(),
        "prior": pct,
        "races": rec.raceId.nunique(),
        "lag": end - last.yr.reindex(dr.index),
        "since": (t - last.date.reindex(dr.index)).dt.days,
        "switch": team != last.team.reindex(dr.index),
    }
    D["country"] = dr.nationality.isin(
        ["British", "German", "French", "Italian", "Brazilian", "Australian", "Finnish"]
    )
    D["countryN"] = dr.nationality.map(dr.nationality.reindex(past.driverId).value_counts())
    cols = [
        "dnf",
        "pole",
        "win",
        "podium",
        "second",
        "batch",
        "pace",
        "talent",
        "qualrate",
        "resultrate",
        "resultmate",
        "qualmate",
    ]
    for key, a in [
        ("career", past),
        ("late", rec[rec.date.dt.month >= 8]),
        ("season", rec),
        ("before", past[past.yr == end - 2]),
        ("medium", past[past.yr >= end - 3]),
    ]:
        u = a.groupby("driverId")
        v = a.groupby("team")
        d = u[cols].mean().reindex(dr.index)
        b = v[cols].mean().reindex(team.values)
        b.index = dr.index
        D[key + "n"] = u.size().reindex(dr.index)
        D[key + "nt"] = v.size().reindex(team).values
        D[key + "std"] = u.pace.std().reindex(dr.index)
        for k in cols:
            D[key + k] = d[k]
            if k not in ["talent", "resultmate", "qualmate"]:
                D[key + k + "t"] = b[k]
    D["gain"] = D["seasonpace"] - D["beforepace"]
    D["teamgain"] = D["seasonpacet"] - D["beforepacet"]
    D["risk"] = D["seasonpace"] - D["seasonpacet"]
    D["weak"] = D["seasonpacet"] - D["latepacet"]
    D["bonus"] = D["careerpole"] - D["careerpole" + "t"]
    D["yp"] = D["careerpace"] * age
    D["slope"] = D["age"] - past.groupby("driverId").age.min()
    D["starts"] = D["careern"] / D["slope"]
    D["strong"] = D["seasonpacet"] + 0.25 * D["careertalent"]
    D["young"] = D["slope"] - age
    best = past.groupby(["driverId", "yr"])[cols].mean().groupby("driverId").min()
    for k in ["qualrate", "pace", "dnf", "talent"]:
        D["best" + k] = best[k]
    return pd.DataFrame(D, index=dr.index).astype("f").replace([np.inf, -np.inf], np.nan)


def finishing_order(db, forecast, moves, grid_size):
    """One observation per historical driver x 60-day window. Fit both
    rank and field-normalized rank. Use identical input features for all
    future origins, apart from known lead time and calendar covariates.
    """
    dr, g = history(db)

    def design(date, queries, prior=None):
        s = grid(dr, g, date, prior)
        hist = g[(g.yr >= date.year - 7) & (g.yr < date.year)]
        days = hist.groupby("raceId").date.first().dt.dayofyear.values
        x = s.reindex(queries.driverId).reset_index(drop=True)
        delta = queries.date.dt.dayofyear.to_numpy()[:, None] + 30 - days[None, :]
        x["density"] = np.exp(-0.5 * (delta / 46.2) ** 2).sum(1) / 7 / 0.77 / 2.507
        x["ahead"] = (queries.date - date).dt.days.to_numpy() / 365.25
        x["ageThen"] = x.ahead + x.age
        x["h"] = x.age * x.ahead
        x["jan"] = queries.date.dt.dayofyear.to_numpy()
        x["time"] = date.year
        return x

    samples = []
    for yr in range(1976, db.cut.year):
        t = pd.Timestamp(year=yr, month=1, day=1)
        future = g[(g.date > t) & (g.date <= t + pd.Timedelta(days=1800))]
        off = (future.date - t).dt.days
        past = future.groupby([(off - 1) // 60, "driverId"]).agg({"result": "mean"}).reset_index()
        past["date"] = t + pd.to_timedelta(past.date * 60, unit="D")
        past = past[past.date + pd.Timedelta(days=60) <= db.cut]
        x = design(t, past)
        x["y"] = past.result.values
        samples.append(x)
    x = pd.concat(samples, ignore_index=True)
    y = x.pop("y").values.astype(float)
    z = design(db.cut, forecast, moves)
    weights = np.exp((x.time.values - db.cut.year) / 16)
    weights /= weights.mean()
    ps = []
    for j in range(4):
        scaled = j % 2 == 0
        label = (y - 0.5) / x.height.to_numpy() if scaled else y
        p = cat(
            x,
            label,
            z,
            False,
            n=[137, 160, 197, 173][j],
            d=[4, 5, 4, 6][j],
            lr=0.055,
            seed=59 + j,
            loss="RMSE" if j < 2 else "MAE",
            l2=6,
            rsm=0.68,
            w=weights,
        )
        if scaled:
            p = p * grid_size + 0.5
        ps.append(p)
    return np.mean(ps, 0)
