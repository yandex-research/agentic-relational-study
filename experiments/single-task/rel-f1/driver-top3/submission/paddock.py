"""Subjective scouting / engineering priors as of each forecast origin.

These are inputs to a rating model, not finishes or top-3 frequencies. Each
snapshot stays fixed for the *entire* forecast. In particular there are no
race dates, post-origin results or subsequent seasons' team assignments.

  projects: engineering grades (current design outlook, longer-term resources)
            5 title-level, 4 front-running, 3 upper midfield, 2 midfield,
            1 small team, 0 start-up. Long-run grade is a potential, not a
            forecast for any particular season.
  scouting: peak one-lap talent prior before the age/experience adjustments;
            5 exceptional, 4 very quick, 3 ordinary F1 standard. Includes
            opinions about prospects, not just drivers with database starts.
  moves:    override the last team with winter transfer information. 'open'
            removes the old association; 'new' is a generic new constructor.
  links:    development programme, loan, test or other factory ties.

Team names use data.py's lineage keys (e.g. 'brawn' also denotes BAR or
Mercedes in the appropriate snapshots). Omission does not mean inactive.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Outlook:
    projects: dict
    scouting: dict
    moves: dict
    links: dict

    def grades(self):
        return {name: grade for grade, group in self.scouting.items()
                for name in group.split()}


# 1997/98: big chassis rule changes; Newey at McLaren, Williams losing
# both Newey and works Renault engines. Benetton = 'renault' here.
JAN98 = Outlook(
    projects={
        'williams': (3.5, 4), 'ferrari': (4.5, 5), 'mclaren': (5, 5),
        'renault': (3, 3), 'force_india': (3, 3.5), 'prost': (2.5, 2.5),
        'sauber': (2, 2), 'red_bull': (2, 2.5), 'arrows': (1.5, 1.5),
    },
    scouting={
        5: 'michael_schumacher', 4.5: 'hakkinen villeneuve',
        4: 'frentzen damon_hill trulli fisichella',
        3.5: 'barrichello coulthard panis ralf_schumacher alesi',
        3: 'herbert irvine wurz salo',
    },
    moves={'damon_hill': 'force_india', 'wurz': 'renault',
           'fisichella': 'renault', 'alesi': 'sauber'},
    links={},
)

# 2001/02: strong incumbent Ferrari and BMW-Williams, works Renault
# returning at Enstone, Toyota starting from scratch with a large budget.
JAN02 = Outlook(
    projects={
        'ferrari': (5, 5), 'mclaren': (4, 4.5), 'williams': (4.5, 4.5),
        'sauber': (3, 2.5), 'force_india': (3, 2), 'brawn': (3, 3.5),
        'renault': (3.5, 4.5), 'toyota': (2, 3), 'red_bull': (2, 2.5),
    },
    scouting={
        5: 'michael_schumacher', 4.5: 'montoya raikkonen alonso',
        4: 'ralf_schumacher trulli villeneuve fisichella',
        3.5: 'heidfeld massa button barrichello frentzen',
        3: 'coulthard irvine panis sato webber',
    },
    moves={'raikkonen': 'mclaren', 'salo': 'toyota', 'mcnish': 'toyota',
           'massa': 'sauber', 'trulli': 'renault', 'fisichella': 'force_india',
           'sato': 'force_india', 'alonso': 'open'},
    links={'alonso': 'renault', 'webber': 'renault', 'button': 'williams',
           'sato': 'brawn'},
)

# 2004/05 (RelBench validation): new tyre rules, Bridgestone has few
# competitive development partners. Expect less of a carryover from the
# dominant Ferrari; strong outlook for McLaren-Mercedes and works Renault.
# Test/junior links include Massa (ex Ferrari test driver), Hamilton
# (McLaren-Mercedes young driver), Kovalainen (Renault development),
# Heidfeld (winter Williams test), Vettel (Red Bull junior).
JAN05 = Outlook(
    projects={
        'ferrari': (3.5, 5), 'mclaren': (4.5, 5), 'renault': (4.5, 4),
        'williams': (3.5, 3), 'brawn': (3.5, 3), 'toyota': (3.5, 3),
        'sauber': (2.5, 2.5), 'red_bull': (2, 3),
    },
    scouting={
        5: 'michael_schumacher alonso raikkonen',
        4.5: 'montoya trulli hamilton', 4: 'button webber fisichella massa',
        3.5: 'barrichello ralf_schumacher heidfeld villeneuve kovalainen rosberg vettel kubica',
        3: 'sato davidson liuzzi piquet_jr bourdais', 2.5: 'coulthard',
    },
    moves={'montoya': 'mclaren', 'ralf_schumacher': 'toyota', 'webber': 'williams',
           'fisichella': 'renault', 'coulthard': 'red_bull', 'villeneuve': 'sauber',
           'heidfeld': 'open'},
    links={'massa': 'ferrari', 'hamilton': 'mclaren', 'rosberg': 'williams',
           'kovalainen': 'renault', 'liuzzi': 'red_bull', 'heidfeld': 'williams',
           'vettel': 'red_bull', 'davidson': 'brawn'},
)

# 2006/07: all on Bridgestone, factory investment at BMW-Sauber,
# first full Newey design cycle at Red Bull, major front-line transfers.
JAN07 = Outlook(
    projects={
        'ferrari': (5, 5), 'mclaren': (4.5, 5), 'renault': (3.5, 3.5),
        'brawn': (3.5, 3.5), 'sauber': (3.5, 4), 'toyota': (3, 3),
        'red_bull': (3, 4), 'williams': (2, 2.5), 'toro_rosso': (1.5, 2.5),
    },
    scouting={
        5: 'alonso raikkonen hamilton', 4.5: 'massa',
        4: 'trulli button webber kubica rosberg kovalainen vettel',
        3.5: 'barrichello fisichella heidfeld ralf_schumacher',
        3: 'sato davidson liuzzi piquet_jr',
    },
    moves={'alonso': 'mclaren', 'raikkonen': 'ferrari', 'hamilton': 'mclaren',
           'kovalainen': 'renault', 'wurz': 'williams', 'webber': 'red_bull',
           'davidson': 'super_aguri'},
    links={'vettel': 'sauber', 'piquet_jr': 'renault', 'bourdais': 'toro_rosso',
           'glock': 'sauber'},
)

# 2009/10: strong aero programme at Red Bull under Newey plus excellent
# end-of-2009 race pace. McLaren's late recovery and Ferrari's early shift
# of development to the next car; both lose the immediate KERS advantage.
# Discount Brawn's early double-diffuser head start after its rivals caught
# up; big staff cuts, but considerable upside from the announced Mercedes
# takeover. Renault is also in transition. No future schedules or form.
JAN10 = Outlook(
    projects={
        'red_bull': (5, 5), 'mclaren': (4.5, 4), 'ferrari': (4.5, 4),
        'brawn': (3, 5), 'renault': (3, 3.5), 'williams': (2.5, 2.5),
        'force_india': (2.5, 2.5), 'sauber': (2.5, 2.5),
        'toro_rosso': (1.5, 1.5), 'new': (0, 1.5),
    },
    # The grade is for outright speed, not racecraft. For instance, high
    # marks for Webber on his qualifying record vs team-mates before 2009,
    # and for the very young Vettel on his pole pace even at Toro Rosso.
    scouting={
        5: 'vettel hamilton michael_schumacher',
        4.5: 'alonso rosberg webber kubica',
        4: 'massa button trulli raikkonen hulkenberg ricciardo jules_bianchi',
        3.5: 'barrichello kovalainen heidfeld sutil kobayashi grosjean buemi bottas resta maldonado',
        3: 'glock liuzzi fisichella alguersuari perez petrov grassi',
    },
    # Transfers / changes known by the end of December 2009 only.
    moves={
        'michael_schumacher': 'brawn', 'rosberg': 'brawn', 'button': 'mclaren',
        'barrichello': 'williams', 'hulkenberg': 'williams', 'kubica': 'renault',
        'alonso': 'ferrari', 'kobayashi': 'sauber', 'glock': 'new',
        'trulli': 'new', 'kovalainen': 'new', 'grassi': 'new', 'bruno_senna': 'new',
        'raikkonen': 'open', 'fisichella': 'open', 'heidfeld': 'open',
        'badoer': 'open', 'piquet_jr': 'open', 'nakajima': 'open',
    },
    # Red Bull juniors go through the feeder team in this projection.
    links={'jules_bianchi': 'ferrari', 'grosjean': 'renault', 'ricciardo': 'toro_rosso',
           'vergne': 'toro_rosso', 'resta': 'force_india'},
)

OUTLOOK = {1998: JAN98, 2002: JAN02, 2005: JAN05, 2007: JAN07, 2010: JAN10}
