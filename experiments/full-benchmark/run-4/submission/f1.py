"""Long range pace forecast. The grid changes between seasons. Use the pace of
both car and driver, with domain priors (inc. well-publicised off-season
contracts already announced before the start of the respective year).
Only re-assign drivers present in historical results. No future schedules.
"""

import numpy as np
from common import VAL, Data, score
from scipy.special import expit


def priors():
    # Scale is grid slots in the previous season. Distinguish experienced
    # constructors with a large development budget and brand new entrants.
    if VAL:
        moves = dict(
            montoya="McLaren",
            webber="Williams",
            ralf_schumacher="Toyota",
            trulli="Toyota",
            fisichella="Renault",
            villeneuve="Sauber",
            coulthard="Jaguar",
        )
        resources = {
            "Ferrari": 3,
            "McLaren": 4,
            "Renault": 5,
            "Williams": 6,
            "BAR": 8,
            "Toyota": 9,
            "Jaguar": 12,
            "Sauber": 12,
            "Minardi": 19,
            "Jordan": 17,
        }
        # Extraordinary career / prospects relative to the average driver.
        pedigree = dict(
            michael_schumacher=2,
            raikkonen=2,
            alonso=2,
            button=1,
            montoya=1.2,
            webber=0.7,
            trulli=0.6,
            heidfeld=0.5,
            massa=0.4,
        )
    else:
        # Dec 2009: Brawn bought by Mercedes; Lotus Racing and Virgin Racing
        # are start-ups. These are priors, not a reconstruction of any grid.
        moves = dict(
            button="McLaren",
            rosberg="Brawn",
            michael_schumacher="Brawn",
            alonso="Ferrari",
            barrichello="Williams",
            kubica="Renault",
            kobayashi="BMW Sauber",
            trulli="Startup",
            kovalainen="Startup",
            glock="Startup",
        )
        resources = {
            "Ferrari": 4,
            "McLaren": 4,
            "Red Bull": 3,
            "Brawn": 7,
            "Renault": 9,
            "BMW Sauber": 12,
            "Williams": 11,
            "Force India": 13,
            "Toro Rosso": 15,
            "Startup": 21,
        }
        pedigree = dict(
            michael_schumacher=1,
            raikkonen=1.5,
            alonso=2.2,
            button=1.1,
            massa=0.6,
            webber=0.8,
            hamilton=2.2,
            vettel=2.3,
            kubica=1.4,
            rosberg=1,
        )
    return moves, resources, pedigree


def estimates(db):
    dr = db.table("drivers").set_index("driverId")
    r = db.table("results", "date").sort_values("date")
    r["team"] = r.constructorId.map(db.table("constructors").set_index("constructorId").name)
    q = db.table("qualifying", "date")
    r = r.merge(q[["raceId", "driverId", "position"]].rename(columns={"position": "qual"}), how="left")
    r["qual"] = r.qual.fillna(r.grid.where(r.grid > 0)).fillna(r.positionOrder)
    r["pace"] = 0.5 * r.qual + 0.25 * r["rank"].fillna(r.qual) + 0.25 * r.positionOrder
    r["delta"] = 2 * (r.pace - r.groupby(["team", "raceId"]).pace.transform("mean")).clip(-4, 4)
    r["reliability"] = r.statusId.eq(1).astype(float)
    r["season"] = db.cut.year - r.date.dt.year
    moves, res, ped = priors()
    r = r[r.season <= 6]
    rec = r[r.season == 1]

    def weighted(d, w, key):
        return np.average(d[key].values, weights=w) if len(d) else 11

    def forecast(row):
        a = (db.cut - row.dob).days / 365.25
        key = row.driverRef
        h = r[r.driverId == row.name]
        if len(h) == 0:
            # Rookie & reserve prior, broader and younger talent pool
            # in countries with well-established junior formula ladders.
            youth = np.clip((26 - a) / 6, 0, 1.1)
            national = float(
                row.nationality
                in ("German", "British", "Finnish", "French", "Italian", "Australian", "Brazilian")
            )
            value = 16 - 1.6 * youth - 1.3 * national
            return [value + 0.8, value + 1.0, 0.26, value, 1.2 * youth + national * 0.42, 0, 0, 1]
        team = moves.get(key, h.team.iloc[-1])
        transfer = team != h.team.iloc[-1]
        hw = 0.62 ** (h.season - 1)
        talent = ped.get(key, 0)
        historic = weighted(h, hw, "pace")
        gap = weighted(h, hw, "delta") * min(1, len(h) / 22)
        qual = weighted(h, hw, "qual")
        rel = weighted(h, hw, "reliability")
        pace0 = 0.54 * historic + 0.46 * weighted(h, h.season**-2.0, "pace")
        if team == "Startup":
            return [17.8, 18.3, 0.04, pace0, 1, 1, 0, 0]
        tc = rec[rec.team == team]
        prior = res.get(team, 11.0)
        form = weighted(tc, 1 + (tc.date.dt.month >= 8) * 0.9, "pace")
        car = 0.46 * form + 0.54 * prior
        d = 0.33 * gap - 1.08 * talent
        # New cars erase some of last season's cross-team differences. Keep
        # the individual component when a driver changes employers.
        mature = max(0, a - 33) * 0.24
        ow = 0.13 if transfer else 0.37
        g = (1 - ow) * (car + d) + ow * (pace0 - 0.85 * talent) + mature
        if h.season.min() > 1 and not transfer:
            # drivers out of the series for a year are unlikely to return in a top car
            g = 0.45 * g + 0.55 * (16 - 2 * talent)
        qp = g + 0.42 * (qual - historic) + 0.09 * gap
        improve = np.clip((29 - a) * 0.13, -1, 1) + 0.26 * talent
        if len(h) < 12:
            improve += 0.6
        return [g, qp, rel, pace0, improve, 0, talent, 0]

    ds = dr.apply(forecast, axis=1, result_type="expand")
    ds.columns = ["g", "qp", "rel", "pace0", "improve", "startup", "talent", "rookie"]
    return ds


def main():
    db = Data("f1")
    drivers = estimates(db)
    for task in ["driver-position", "driver-dnf", "driver-top3"]:
        x = db.query(task)
        y = db.y(task)
        d = drivers.reindex(x.driverId).reset_index(drop=True)
        dt = x.date
        years = ((dt - db.cut).dt.days / 365.25).to_numpy()
        g, qp, rel, pace0, improve, startup, talent, rookie = d.values.T
        scale = 1.05 if VAL else 1.16
        # A long forecast horizon favours drivers on a rising trajectory
        # and attenuates the car-specific advantages.
        rate = np.maximum(0, years - 0.6)
        form = g - improve * np.minimum(rate, 3) * 0.65
        strength = form + (11 - form) * np.minimum(0.28, rate * 0.078) * (1 - 0.55 * startup)
        pace = strength - (0.55 + 0.24 * rate) * talent + 0.2 * np.maximum(0, 9 - strength) * (talent == 0)
        qual = pace + 0.37 * (qp - g)
        # Smooth estimate of calendar density from historical GP weekends
        days = dt.dt.dayofyear.values
        past = db.table("races", "date").date
        past = past[past.dt.year >= db.cut.year - 8].dt.dayofyear.values
        delta = (days[:, None] + 15) - past[None, :]
        races = np.clip(np.exp(-0.5 * (delta / 22) ** 2).sum(1) * 30 / (22 * 2.507 * 8), 1.05, 2.48)
        if task == "driver-position":
            score(task, y, scale * pace0, "individual")
            score(task, y, scale * g, "linear")
            score(task, y, scale * (10.5 + (strength - 10.5) * 0.8), "shrunk")
            factor = 0.63 + 0.12 * rookie + 0.25 * startup + 0.08 * (talent >= 1)
            p = scale * (10.5 + (strength - 10.5) * factor)
            from gp import finishing_order

            # Historical ensembles stabilize rankings when looking many
            # seasons ahead. New entrants have little comparable data.
            historical = finishing_order(db, x, priors()[0], scale * 20)
            score(task, y, historical, "historical")
            weight = (0.32 + 0.055 * np.minimum(3, rate)) * (1 - startup) * (1 - 0.60 * rookie)
            p = p * (1 - weight) + historical * weight
        elif task == "driver-top3":
            score(task, y, -pace0, "individual")
            score(task, y, -g, "pace")
            score(task, y, -qual, "qual")
            p = 1 - (1 - expit(1.28 - 0.425 * qual)) ** (races**0.55)
        else:
            score(task, y, pace0, "individual")
            score(task, y, g, "pace")
            score(task, y, strength, "adj")
            fin = expit(1.93 - 0.21 * pace + 0.15 * (rel - 0.5))
            score(task, y, -fin, "reliability")
            p = 1 - fin ** (2.1 * (races / 2) ** 0.64)
        db.emit(task, p)


if __name__ == "__main__":
    main()
