"""Domain features. These are subjective *as-of* assessments, not results.

Keys are driverRef strings in drivers (not numeric IDs or task records).
I use three types of information an F1 forecaster could use in the winter:

* A driver's pedigree and upside. 6 = benchmark / exceptional, 5 = potential
  world champion, 4 = much sought-after, 3 = solid, 2 = journeyman, 1 = weak.
  This is a career prospect rating, not current form. Penalize e.g. a driver
  bringing sponsorship without an impressive sporting CV. For young drivers
  use lower-series reputation, academy backing, family connections, etc.
* The quality of the opportunity at the cutoff. Team resources/engineering
  prior: 4 = title outfit, 3 = serious works effort, 2 = established midfield,
  1 = lower midfield, 0 = bootstrapping on a small budget. Fractions are
  for intermediate categories. Teams refer to the organization
  in the historical data, e.g. Brawn for the Mercedes purchase. Include
  transfers announced by the cutoff and some guesses re: unsigned drivers.
* Prospects not established in F1: how far along the junior ladder are they?

Each snapshot is fixed at the forecast origin. It contains no later
schedules, team updates, race results or forecast targets. Historical
snapshots are for backtesting the same idea.
"""


def pedigree(*groups):
    out = {}
    for score, names in groups:
        for name in names.split():
            assert name not in out, name
            out[name] = score
    return out


# Judged at the end of 2009. In particular, consider the two recent World
# Champions at McLaren, Alonso's double title, Vettel's win for Toro Rosso
# and runner-up season, Rosberg's Williams form, Kubica's BMW performances,
# and the uncertainty around a comeback after injury or retirement.
ratings09 = pedigree(
    (6, 'hamilton alonso michael_schumacher'),
    (5.75, 'vettel'),
    (5.25, 'raikkonen'),
    (5, 'rosberg kubica button'),
    (4.5, 'massa webber montoya'),
    (4, 'barrichello heidfeld'),
    (3.5, 'trulli kovalainen glock kobayashi buemi coulthard fisichella ralf_schumacher villeneuve'),
    (3, 'sutil alguersuari grosjean bourdais wurz'),
    (2.5, 'rosa liuzzi klien davidson'),
    (2, 'nakajima piquet_jr sato speed doornbos zonta monteiro pizzonia albers gene'),
    (1.5, 'karthikeyan badoer yamamoto ide friesacher'),
    # No GP history: GP2, F3, DTM, sponsor and development status through
    # 2009 only. E.g. Hülkenberg (dominant GP2, F3), Ricciardo (British F3,
    # Red Bull and the Jerez test), Bianchi (Euro F3, Ferrari), Bottas (Euro
    # F3 rookie, Masters, double FR2.0), di Resta (Mercedes / F3 / DTM).
    (4.75, 'hulkenberg ricciardo'),
    (4.5, 'jules_bianchi bottas'),
    (4, 'resta'),
    (3.75, 'perez vergne'),  # Telmex and Red Bull programmes
    (3.5, 'gutierrez kevin_magnussen nasr'),
    (3.25, 'grassi brendon_hartley ericsson'),
    (3, 'petrov bruno_senna lotterer merhi rossi'),
    (2.5, 'maldonado pic garde ambrosio'),
    (2, 'chandhok jolyon_palmer'),
    (1.5, 'chilton'),
)

# 2009 announcements and team priors, including assumed continuity if a
# renewal is uncertain (e.g. Toro Rosso). Four new entries were planned:
# very little development time and the cost cap did not materialize.
seats09 = [
    ('red_bull', 4, 'vettel webber'),        # Newey, very strong late 2009
    ('mclaren', 4, 'hamilton button'),
    ('ferrari', 4, 'alonso massa'),
    ('brawn', 3.75, 'michael_schumacher rosberg'),  # works Mercedes takeover
    ('renault', 2.75, 'kubica'),             # sale to Genii
    ('williams', 2.1, 'barrichello hulkenberg'),
    ('force_india', 1.9, 'sutil liuzzi'),    # Mercedes deal and Spa pace
    ('bmw_sauber', 1.9, 'kobayashi'),        # back to privateer status
    ('toro_rosso', 1.35, 'buemi alguersuari'),
    ('startup', .25, 'trulli kovalainen'),   # Lotus Racing
    ('startup', 0, 'glock grassi bruno_senna'),  # Virgin & Campos
]

# Which prospects are already at/near the top step of the feeder ladder
# (F1 testing/reserve duties, GP2, senior professional, etc.) this winter?
ready09 = ('hulkenberg petrov grassi bruno_senna chandhok maldonado resta '
           'perez ambrosio garde lotterer')


# ---- Earlier winter forecasts, for temporal validation. ----
# At end of 2004: Schumacher/Ferrari dominance, Kimi (close title race in
# '03), Alonso (Hungary in '03), BAR breakthrough, Williams and McLaren
# budgets. Heidfeld/Pizzonia competing for Williams, Red Bull took over
# Jaguar and is looking at Klien/Liuzzi. Few good opportunities still open.
ratings04 = pedigree(
    (6, 'michael_schumacher'),
    (5.5, 'raikkonen alonso'),
    (5, 'button montoya'),
    (4.5, 'webber barrichello fisichella'),
    (4, 'trulli ralf_schumacher villeneuve heidfeld massa coulthard'),
    (3.25, 'sato'),
    (3, 'wurz davidson glock rosa pizzonia panis matta'),
    (2.5, 'zonta klien gene'),
    (2, 'verstappen bruni pantano'),
    (1.5, 'baumgartner'),
    # McLaren protege/FRenault champion, Williams tests & FBMW champion,
    # FBMW domination & Red Bull; F3000 / Nissan / Champ Car credentials.
    (5, 'hamilton'),
    (4.5, 'rosberg vettel kovalainen liuzzi'),
    (4, 'bourdais piquet_jr'),
    (3.5, 'kubica speed'),
    (3, 'monteiro montagny albers doornbos buemi resta'),
    (2.5, 'karthikeyan friesacher nakajima sutil markus_winkelhock'),
    (2, 'yamamoto ide'),
)
seats04 = [
    ('ferrari', 4, 'michael_schumacher barrichello'),
    ('mclaren', 3.9, 'raikkonen montoya'),
    ('renault', 3.5, 'alonso fisichella'),
    ('bar', 3.25, 'button sato'),
    ('williams', 3.5, 'webber'),
    ('toyota', 2.75, 'trulli ralf_schumacher'),
    ('sauber', 2, 'massa villeneuve'),
    ('jaguar', 1.8, 'coulthard'),
    ('minardi', .35, 'albers'),
]
ready04 = 'monteiro karthikeyan montagny bourdais albers doornbos kovalainen liuzzi friesacher ide'

# At end of 2006. Ferrari and McLaren have made their big moves, Renault
# defending, double champion leaves. Newey at Red Bull, Honda and BMW works.
ratings06 = pedigree(
    (6, 'michael_schumacher alonso'),
    (5.5, 'raikkonen hamilton'),
    (5, 'button montoya'),
    (4.5, 'webber massa rosberg kubica kovalainen'),
    (4, 'barrichello fisichella trulli heidfeld ralf_schumacher'),
    (3.5, 'coulthard villeneuve wurz davidson glock'),
    (3, 'sato rosa liuzzi klien pizzonia'),
    (2.5, 'speed albers monteiro doornbos montagny'),
    (2, 'yamamoto ide'),
    (4.75, 'vettel'),  # BMW practice sessions
    (4.25, 'piquet_jr resta'),
    (4, 'bourdais hulkenberg'),
    (3.5, 'sutil buemi'),
    (3, 'nakajima grosjean kobayashi'),
    (2.5, 'markus_winkelhock'),
)
seats06 = [
    ('ferrari', 4, 'raikkonen massa'),
    ('mclaren', 3.9, 'alonso hamilton'),
    ('renault', 3.6, 'fisichella kovalainen'),
    ('honda', 3.2, 'button barrichello'),
    ('bmw_sauber', 3.15, 'heidfeld kubica'),
    ('red_bull', 2.75, 'coulthard webber'),
    ('toyota', 2.75, 'trulli ralf_schumacher'),
    ('williams', 2.2, 'rosberg wurz'),
    ('toro_rosso', 1.2, 'liuzzi speed'),
    ('super_aguri', .75, 'sato davidson'),
    ('spyker_mf1', .4, 'sutil albers'),
]
ready06 = 'hamilton kovalainen vettel piquet_jr bourdais sutil markus_winkelhock'

# End of 1999. Ferrari/McLaren, Jordan Mugen Honda, BMW Williams project,
# Jaguar purchase and BAR Honda. Williams second seat uncertain.
ratings99 = pedigree(
    (6, 'michael_schumacher'),
    (5.5, 'hakkinen'),
    (4.75, 'villeneuve ralf_schumacher'),
    (4.5, 'barrichello frentzen fisichella coulthard'),
    (4, 'irvine trulli alesi'),
    (3.5, 'salo herbert panis wurz'),
    (3, 'verstappen zonta rosa'),
    (2.5, 'gene badoer marques'),
    (2, 'takagi diniz'),
    (5, 'montoya'),  # CART, F3000, Williams ties
    (4.5, 'heidfeld'),
    (4.25, 'button alonso'),   # F3 rookie; Euro Open by Nissan champion
    (3.75, 'pizzonia hamilton webber'),
    (3.5, 'matta mcnish bourdais raikkonen'),
    (3, 'burti firman wilson sato massa bernoldi'),
    (2.5, 'karthikeyan enge albers'),
    (1.5, 'mazzacane yoong'),
)
seats99 = [
    ('ferrari', 4, 'michael_schumacher barrichello'),
    ('mclaren', 4, 'hakkinen coulthard'),
    ('williams', 3.5, 'ralf_schumacher'),
    ('jordan', 3, 'frentzen trulli'),
    ('stewart', 2.8, 'irvine herbert'),
    ('benetton', 2.6, 'fisichella wurz'),
    ('bar', 2.6, 'villeneuve zonta'),
    ('sauber', 1.9, 'salo diniz'),
    ('prost', 1.8, 'alesi heidfeld'),
    ('arrows', 1, 'rosa'),
    ('minardi', .3, 'gene'),
]
ready99 = 'montoya heidfeld matta mcnish burti firman mazzacane'

# End of 1994.
ratings94 = pedigree(
    (6, 'michael_schumacher'),
    (5, 'hakkinen damon_hill mansell'),
    (4.5, 'barrichello frentzen coulthard alesi berger'),
    (4, 'herbert verstappen'),
    (3.5, 'irvine brundle panis wendlinger'),
    (3, 'blundell salo katayama martini morbidelli badoer zanardi'),
    (2.5, 'lamy suzuki moreno gachot'),
    (1, 'inoue deletraz'),
    (4.5, 'magnussen'),  # British F3
    (4, 'villeneuve boullion fisichella'),
    (3.5, 'ralf_schumacher trulli wurz'),
    (3, 'sospiri papis mcnish'),
    (1.5, 'diniz rosset'),
)
seats94 = [
    ('williams', 4, 'damon_hill coulthard'),
    ('benetton', 3.8, 'michael_schumacher herbert'),
    ('ferrari', 3.75, 'berger alesi'),
    ('mclaren', 3.6, 'hakkinen'),
    ('jordan', 2.5, 'barrichello irvine'),
    ('sauber', 2.1, 'frentzen wendlinger'),
    ('ligier', 2.2, 'panis'),
    ('tyrrell', 1.6, 'katayama'),
    ('minardi', 1.2, 'martini'),
    ('footwork', 1.25, 'morbidelli'),
    ('pacific', .4, 'gachot'),
]
ready94 = 'villeneuve boullion sospiri papis mcnish diniz'

# Uncertain connections without a clear seat. E.g. leading candidate for
# an established team vs reserve/stand-in vs looking for a backmarker drive.
# These are weaker priors, not assertions about participation.
connections09 = pedigree(
    (3, 'raikkonen'),  # leaving to rally, marketable recent F1 champion
    (2, 'heidfeld grosjean'),
    (1.75, 'petrov rosa resta'),
    (.75, 'nakajima piquet_jr sato bourdais davidson'),
    (.25, 'karthikeyan yamamoto chandhok'),
)
connections04 = pedigree(
    (2.75, 'heidfeld pizzonia davidson wurz rosa'),
    (1.75, 'klien liuzzi zonta'),
    (.7, 'glock monteiro doornbos karthikeyan pantano'),
    (.4, 'friesacher baumgartner bruni'),
)
connections06 = pedigree((2.5, 'vettel piquet_jr rosa'), (1.75, 'nakajima glock'),
                         (.7, 'yamamoto monteiro markus_winkelhock'))
connections99 = pedigree((3, 'montoya'), (2.25, 'button'), (1, 'verstappen'), (.5, 'mazzacane marques'))
connections94 = pedigree((3, 'mansell'), (2, 'brundle blundell suzuki'), (.5, 'inoue diniz deletraz'))

AS_OF = {
    1995: (ratings94, seats94, ready94, connections94),
    2000: (ratings99, seats99, ready99, connections99),
    2005: (ratings04, seats04, ready04, connections04),
    2007: (ratings06, seats06, ready06, connections06),
    2010: (ratings09, seats09, ready09, connections09),
}

# Support through the date. Features for early-career prospects.
# Direct relationship with an F1 organization, manufacturer/academy or
# very strong personal connections vs looking to buy a drive with funding.
# Intended as heuristics, not an exhaustive list of contracts.
SUPPORT = {
    1995: pedigree(
        (1, 'magnussen boullion'),  # McLaren, Williams
        (.6, 'villeneuve ralf_schumacher verstappen'),
        (-.9, 'inoue deletraz diniz rosset'),
    ),
    2000: pedigree(
        (1, 'montoya heidfeld'), # Williams and McLaren
        (.6, 'alonso button'),  # Minardi test, McLaren/Prost tests
        (-.6, 'yoong mazzacane bernoldi'),
    ),
    2005: pedigree(
        (1, 'hamilton massa kovalainen'),  # McLaren, Ferrari & Renault ties
        (.6, 'rosberg piquet_jr nakajima vettel liuzzi speed glock davidson pizzonia'),
        (.3, 'kubica bourdais'),
        (-.6, 'karthikeyan friesacher ide yamamoto baumgartner'),
    ),
    2007: pedigree(
        (1, 'hamilton rosberg kovalainen kubica vettel piquet_jr'),
        (.6, 'nakajima buemi kobayashi resta grosjean glock davidson speed liuzzi'),
        (-.6, 'ide yamamoto'),
    ),
    2010: pedigree(
        (1, 'hulkenberg ricciardo jules_bianchi resta'),
        (.65, 'vergne bottas grosjean brendon_hartley alguersuari buemi'),
        (.35, 'perez gutierrez kevin_magnussen kobayashi bruno_senna'),
        (-.5, 'petrov garde pic chandhok maldonado yamamoto jolyon_palmer'),
        (-1, 'chilton'),
    ),
}
