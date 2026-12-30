"""Frozen preseason forecasts. No updates from later races, not even information
on participation. Only the identity and date of an individual request are used.
"""

import sys

import numpy as np
import pandas as pd
from common import Data, auc, log, mae
from scipy.special import expit

# Domain features: off-season moves announced before the respective Jan 1.
# Map to the previous season's constructor (proxy for car/design group).
# These are transitions, not race entries. 'startup' denotes a new operation.
MOVES = {
    2005: {
        "montoya": "mclaren",
        "ralf_schumacher": "toyota",
        "trulli": "toyota",
        "fisichella": "renault",
        "webber": "williams",
        "coulthard": "jaguar",
        "villeneuve": "sauber",
    },
    2010: {
        "button": "mclaren",
        "rosberg": "brawn",
        "michael_schumacher": "brawn",
        "alonso": "ferrari",
        "barrichello": "williams",
        "hulkenberg": "williams",
        "kubica": "renault",
        "kobayashi": "bmw_sauber",
        "glock": "startup",
        "kovalainen": "startup",
        "trulli": "startup",
        "bruno_senna": "startup",
        "di_grassi": "startup",
    },
}


def history(d):
    r = d.db("results", "date").to_pandas()
    v = d.db("drivers").to_pandas().set_index("driverId")
    c = d.db("constructors").to_pandas().set_index("constructorId")
    q = d.db("qualifying", "date").to_pandas()
    r = r.merge(
        q[["raceId", "driverId", "position"]].rename(columns={"position": "qual"}), how="left"
    )
    r["year"] = r.date.dt.year
    r["driver"] = r.driverId.map(v.driverRef)
    r["team"] = r.constructorId.map(c.constructorRef)
    r["field"] = r.groupby("raceId").driverId.transform("size")
    r["grid"] = r.grid.replace(0, np.nan).fillna(r.field)
    r["q"] = r.qual.fillna(r.grid).clip(lower=1)
    r["pos"] = r.positionOrder
    r["fin"] = (r.statusId == 1) * 1.0
    r["q3"] = (r.q <= 3) * 1.0
    r["pole"] = (r.q <= 1) * 1.0
    r["podium"] = (r.pos <= 3) * 1.0
    r["win"] = (r.pos == 1) * 1.0
    r["regular"] = r.pos.where(r.position.notna())
    r["pace"] = 0.64 * r.q + 0.12 * r.pos + 0.24 * r.regular.fillna(r.q)
    r["vs"] = 2 * (r.pace - r.groupby(["team", "raceId"]).pace.transform("mean"))
    return r.sort_values("date"), v


def estimate(r, v, year):
    z = r[r.year >= year - 5].copy()
    recent = z[z.year == year - 1]
    current = recent.groupby("team").agg(
        {"pace": "mean", "fin": "mean", "q3": "mean", "podium": "mean", "win": "mean"}
    )
    # Near-front performance, with inertia from past constructor form.
    prev = z[(z.year >= year - 3) & (z.year < year - 1)].groupby("team").mean(numeric_only=True)
    late = recent[recent.date.dt.month >= 8].groupby("team").mean(numeric_only=True)

    def car(df):
        return df.pace - 2 * df.podium - 1.6 * df.q3 - 1.6 * df.win

    speed = (
        0.53 * car(current)
        + 0.22 * car(late).reindex(current.index).fillna(car(current))
        + 0.25 * car(prev).reindex(current.index).fillna(car(current))
    )
    # budget, driver line-up disruptions and technical continuity
    if year == 2010:
        # Brawn's unique diffuser advantage was copied in 2009, and Ferrari's
        # second seat was disrupted due to Massa's injury in Hungary.
        speed = speed.add(
            pd.Series(
                {
                    "brawn": 2.0,
                    "ferrari": -2.0,
                    "mclaren": -1.05,
                    "red_bull": -1.35,
                    "bmw_sauber": 1.0,
                    "renault": 0.6,
                }
            ),
            fill_value=0,
        )
        speed = speed.drop("toyota", errors="ignore")  # withdrawal announced Nov '09
    elif year == 2005:
        speed = speed.add(pd.Series({"bar": 1.2, "mclaren": -1.0, "renault": -0.6}), fill_value=0)
    rank = speed.rank()
    carpace = rank * 1.72 + 0.6
    carpace = 0.76 * carpace + 0.24 * speed.clip(lower=2)
    gap = year - r.groupby("driver").year.max()
    lastteam = r.groupby("driver").team.last()
    h = (
        r[(r.year >= year - 8)]
        .groupby("driver")
        .agg({"q": "size", "podium": "mean", "win": "mean", "q3": "mean", "pole": "mean"})
    )
    # history of beating teammates and winning, with shrinkage for short careers
    stats = {}
    for i, drv in v.iterrows():
        ref = drv.driverRef
        age = year - drv.dob.year
        car = MOVES.get(year, {}).get(ref, lastteam.get(ref, None))
        startup = car == "startup"
        inexperienced = ref not in h.index
        if inexperienced and car is None:
            # a new driver without a known seat: generally a backmarker at first
            score = (17.4 if year == 2010 else 14.5) + np.clip(0.24 * (age - 23), -1.6, 1.3)
            stats[i] = (score, score, score + 0.5, score, 0, True, age)
            continue
        cv = carpace.get(car, (21.7 if startup else 14.5))
        if inexperienced:
            own = cv + 2
            av = 0
            gap_d = 0
            wins = pod = pole = 0
            form = cv + 1.6
        else:
            a = h.loc[ref]
            gap_d = gap[ref] - 1
            sub = r[r.driver == ref].tail(48)
            av = sub["vs"].sum() / (len(sub) + 12)
            wins = a.win
            pod = a.podium
            pole = a.pole
            own = (
                0.45 * sub.pace.mean()
                + 0.35 * sub.pace.tail(16).mean()
                + 0.2 * sub.pace.tail(7).mean()
            )
            form = own + 0.2 * av - 1.1 * (a.q3 + pod)
        # Compound pace index for the new season
        dy = min(max(age - 34, 0), 9)
        skill = 0.36 * av - 1.3 * pod - 2 * wins + 0.29 * dy + 0.75 * inexperienced
        # distinguish a proven winner from an untested first seat at a strong team
        if not inexperienced:
            record = r[(r.driver == ref) & (r.year >= year - 5)].groupby("year")
            titles = record.win.sum().max()
            victories = sub.win.sum()
            skill += (
                0.95 * (cv < 8) * (victories == 0)
                + 0.42 * (cv < 8) * (titles <= 1)
                - 0.8 * (titles >= 4)
            )
            if age < 26:
                skill -= 0.35
        prior = cv + skill
        carwt = 0.85 if ref in MOVES.get(year, {}) or gap_d > 0 else 0.7
        if startup:
            carwt = 0.96
        now = carwt * prior + (1 - carwt) * form
        long = (
            0.31 * prior + 0.26 * form + 0.43 * (11.5 + av * 0.85 - pod * 8 - wins * 7 + dy * 0.52)
        )
        long += np.clip((age - 29) * 0.25, -1.3, 1.1)
        # A long layoff increases uncertainty and limits reliance on older form.
        if gap_d >= 1:
            now += min(gap_d, 3) * 0.65
            long += min(gap_d, 3) * 1.3
        if startup:
            long = 0.75 * now + 0.25 * long
        if inexperienced:
            long = 0.7 * now + 0.3 * 15
        qual = now - 0.65 * pole - 0.35 * wins
        stats[i] = (now, long, qual, own, skill, inexperienced, age)
    return stats


def calendar(r):
    # empirical expected races in a window, conditional on there being a race.
    # Off-season shoulders and the summer break matter for max/any labels.
    dates = r.drop_duplicates("raceId").date
    years = np.unique(dates.dt.year)[-10:]
    days = [dates[dates.dt.year == yr].dt.dayofyear.to_numpy() for yr in years]

    def factor(t):
        k = t.dayofyear
        ns = []
        for v in days:
            for i in range(-9, 10, 3):
                n = ((v > k + i) & (v <= k + i + 30)).sum()
                if n > 0:
                    ns.append(n)
        return np.mean(ns) if ns else 1.0

    return factor


def forecast(stats, r, q, task, version="roster"):
    k = (q.date.dt.year - r.year.max() - 1).to_numpy()
    now, long, qual, own, skill, rookie, age = np.array([stats[i] for i in q.driverId]).T
    blend = np.exp(-0.53 * k)
    s = blend * now + (1 - blend) * long
    # Revert more at long horizons, but allow a persistent effect for the
    # leading cars and for entirely new constructors.
    persistence = np.where((now < 5.5) | (now > 19), 0.54, 1.0)
    revert = 0.095 * np.minimum(k, 4) * persistence
    s = (1 - revert) * s + revert * 10.8
    # Age adjustment on top of current form. It matters particularly for
    # projecting future strength of drivers without a track record.
    s += np.clip((age - 30) * 0.16, -1.0, 1.3) * (1 + rookie * 0.35) * np.where(now < 6, 0.70, 1.0)
    if r.year.max() == 2009:
        # Expansion announced in 2009 adds several cars at the back. A similar
        # number of strong cars compete for top positions as previously.
        s += 1.05 * expit((s - 11) / 2)
    if version == "form":
        s = own
    if task == "driver-position":
        guess = 1.65 + 0.86 * s + 0.22 * skill + 0.45 * expit((s - 14) / 1.5)
        return guess.clip(3.6, 22.0)
    cal = calendar(r)
    n = np.array([cal(t) for t in q.date])
    if task == "driver-dnf":
        # Account for the occasional fifth Sunday in a 30-day window.
        sundays = ((6 - q.date.dt.weekday) % 7).isin([1, 2]).to_numpy()
        p = expit(2.1 - 0.24 * s - 0.035 * skill)
        return 1 - p ** ((n + 0.22 * (sundays - 0.3)) ** 0.9)
    else:
        z = s + (qual - now) * 0.8
        # Uncertainty on multi-season projections flattens the tail.
        p = expit((3.75 - z) / (2.3 + 0.23 * k))
        return 1 - (1 - p) ** n


def main(d):
    r, v = history(d)
    stats = estimate(r, v, d.cut.year)
    if d.val:
        for task in ("driver-dnf", "driver-position", "driver-top3"):
            q = d.query(task)
            m = mae if "position" in task else auc
            log("historical form", task, m(d.target(task), forecast(stats, r, q, task, "form")))
    for task in ("driver-dnf", "driver-position", "driver-top3"):
        d.output(task, forecast(stats, r, d.query(task), task), "position" not in task)


if __name__ == "__main__":
    main(Data("f1", "--val" in sys.argv))
