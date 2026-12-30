"""Expert prior for a multi-season, open-loop forecast.

The horizon is several years with *no* race updates, not a series of next-race
forecasts. Combine a power ranking with a longer-run driver rating. All manual
inputs are estimates from information known at the respective Jan 1 cutoffs:
previous championships, transfers, career stage, feeder series and team budgets.
We don't use the identities, ranks or even number of opponents at prediction time.
"""

import math

import numpy as np

# Rough strength tiers (in grid places, lower is better), not race predictions.
# Initial rating for the car/driver package -> long run rating. Optional
# qualifying bonus in places for drivers with outstanding one-lap pace.
# 2004: Ferrari's double, BAR's breakout, McLaren and Renault contenders.
V = {
    "michael_schumacher": (2, 3.8, 0.6),
    "barrichello": (4, 8),
    "button": (5.5, 6.5),
    "sato": (9, 12),
    "alonso": (5, 3.5, 0.4),
    "fisichella": (7, 9),
    "raikkonen": (4.5, 3.7, 0.7),
    "montoya": (5, 5, 0.3),
    "webber": (7.5, 8, 1),
    "heidfeld": (9, 8.5),
    "trulli": (9.5, 9.5, 1.3),
    "ralf_schumacher": (9, 10),
    "massa": (12, 8),
    "villeneuve": (12, 12),
    "coulthard": (12, 11),
    "klien": (14, 13),
    "wurz": (12, 12),
    "rosa": (11, 11),
    "davidson": (13, 14),
    "liuzzi": (14, 13),
    # junior drivers, e.g. Hamilton has McLaren backing
    "hamilton": (10, 6),
    "rosberg": (12, 10),
    "kovalainen": (12, 9),
    "albers": (18, 16),
    "monteiro": (17, 16),
    "friesacher": (19, 17),
}
# 2009: Red Bull's very strong end of season, McLaren/Ferrari pedigree,
# Mercedes takeover of Brawn, and the risk of new, small Cosworth teams.
T = {
    "vettel": (2.8, 3, 1),
    "webber": (5, 6.5, 0.7),
    "hamilton": (3.2, 3, 1),
    "button": (5.5, 6.5, -0.4),
    "alonso": (3.8, 3.5),
    "massa": (6, 7.5, 0.2),
    "rosberg": (6.7, 5, 0.8),
    "michael_schumacher": (6, 8),
    "raikkonen": (7, 7),
    "kubica": (8.5, 6.8, 0.4),
    "barrichello": (10, 11),
    "hulkenberg": (12, 10),
    "heidfeld": (11, 11),
    "kobayashi": (12, 11),
    "sutil": (12, 12),
    "liuzzi": (14.5, 15),
    "buemi": (14, 13),
    "alguersuari": (15, 13),
    "grosjean": (14, 12),
    "fisichella": (13, 14),
    "rosa": (14, 14),
    "trulli": (19.5, 16.5, 0.5),
    "kovalainen": (19.5, 16),
    "glock": (20, 17),
    "grassi": (21, 17),
    "bruno_senna": (21, 17),
    # feeder series: GP2, F3, Red Bull juniors, DTM, ...
    "petrov": (15, 14),
    "chandhok": (20, 17),
    "maldonado": (15, 14),
    "resta": (14, 12),
    "perez": (15, 12),
    "ricciardo": (15, 10),
    "vergne": (16, 12),
    "bottas": (15, 11),
    "jules_bianchi": (16, 12),
    "ambrosio": (19, 17),
}


def run(d):
    drivers = d.db("drivers").to_dicts()
    ratings = V if d.valid else T
    # exposure in the 30 day tasks matters because even a lapped finish
    # has status != 1. Estimate race density using previous seasons.
    race = d.db("races")["date"].to_list()

    def pred(i, t, task):
        who = drivers[i]["driverRef"]
        dob = drivers[i]["dob"]
        horizon = (t - d.cut).days / 365.25
        age = (t - dob).days / 365.25 if dob else 26
        init, skill, *qual = ratings.get(who, (16.4, 14.4) if d.valid else (17.9, 14.8))
        a = math.exp(-max(horizon - 0.38, 0) / 2.0)
        grid = init * a + skill * (1 - a)
        if who not in ratings and age <= 22:
            grid -= 1.4
        # some regression over long horizons; younger drivers tend to improve
        grid += (1 - a) * (
            0.055 * ((11 if d.valid else 12) - grid) + 0.10 * np.clip(age - 29, -5, 6)
        )
        if task == "driver-position":
            # convert pace into median finish accounting for retirements
            return (10.8 if d.valid else 11.9) + 0.84 * (grid - (10.5 if d.valid else 12))
        exp = (
            sum(
                0 < ((r.timetuple().tm_yday - t.timetuple().tm_yday) % 365) <= 30
                for r in race
                if r.year >= d.cut.year - 5
            )
            / 5
        )
        nr = min(2.7, max(1.2, 0.7 * exp + 0.6))
        if task == "driver-top3":
            speed = grid - (qual or [0])[0]
            p = 1 / (1 + math.exp((speed - 3.7) / (2.0 + 0.55 * (1 - a))))
        else:
            # probability of finishing on lead lap decreases steeply with rank
            p = 0.08 + 0.84 / (1 + math.exp(-(grid - (9.5 if d.valid else 11.8)) / 4.3))
        return 1 - (1 - p) ** nr

    for task in ("driver-dnf", "driver-position", "driver-top3"):
        d.save(
            task,
            [pred(i, t, task) for i, t in d.query(task).select("driverId", "date").iter_rows()],
        )
