"""Domain priors. All are meant at the *winter* forecast origin.

These are feature hints, not lists of who participates. Anyone without a
hint gets the usual lagged constructor or a cold-start prior. No season of
interest is looked up: the key below is the cutoff, NOT the query year.
"""
from history import ALIASES

# Winter market hints (prior signings and likely affiliations). For example,
# announcements by the Jan 2010 freeze include:
# Alonso -> Ferrari (Sep), Kubica -> Renault (Oct), Williams pairing,
# Mercedes takeover of Brawn and Rosberg, Button -> McLaren and Glock ->
# Manor/Virgin (Nov), Lotus drivers, di Grassi, Kobayashi and Schumacher
# (Dec). Some names are the name of the operation before a rebranding.
# Give the new, from-scratch operations a common startup prior.
MOVES = {
    1996: dict(michael_schumacher='ferrari', irvine='ferrari', alesi='benetton',
               berger='benetton', villeneuve='williams', coulthard='mclaren'),
    1997: dict(damon_hill='arrows', frentzen='williams', barrichello='stewart',
               ralf_schumacher='jordan', magnussen='stewart'),
    1998: dict(damon_hill='jordan', fisichella='benetton', alesi='sauber'),
    1999: dict(villeneuve='bar', zonta='bar', ralf_schumacher='williams',
               zanardi='williams', frentzen='jordan', herbert='stewart'),
    2000: dict(barrichello='ferrari', irvine='jaguar', trulli='jordan',
               heidfeld='prost', alesi='prost'),
    2001: dict(montoya='williams', button='benetton', heidfeld='sauber',
               raikkonen='sauber', panis='bar'),
    2002: dict(raikkonen='mclaren', fisichella='jordan', trulli='renault',
               massa='sauber', sato='jordan', salo='toyota', mcnish='toyota'),
    2003: dict(button='bar', alonso='renault', webber='jaguar', pizzonia='jaguar',
               matta='toyota', panis='toyota'),
    2004: dict(fisichella='sauber', villeneuve='unknown', massa='sauber',
               klien='jaguar'),
    2005: dict(montoya='mclaren', fisichella='renault', webber='williams',
               ralf_schumacher='toyota', coulthard='red_bull', villeneuve='sauber',
               albers='minardi', heidfeld='unknown'),
    2006: dict(barrichello='honda', massa='ferrari', heidfeld='bmw_sauber',
               rosberg='williams', sato='startup', albers='mf1',
               liuzzi='toro_rosso', speed='toro_rosso'),
    2007: dict(raikkonen='ferrari', alonso='mclaren', hamilton='mclaren',
               kovalainen='renault', webber='red_bull', wurz='williams',
               davidson='super_aguri', sutil='spyker',
               michael_schumacher='unknown', montoya='unknown'),
    2008: dict(raikkonen='ferrari', alonso='renault', kovalainen='mclaren',
               piquet_jr='renault', bourdais='toro_rosso', glock='toyota',
               fisichella='unknown', ralf_schumacher='unknown'),
    2009: dict(vettel='red_bull', coulthard='unknown'),
    2010: dict(alonso='ferrari', button='mclaren', kubica='renault',
               rosberg='brawn', michael_schumacher='brawn',
               hulkenberg='williams', barrichello='williams', kobayashi='sauber',
               kovalainen='startup', trulli='startup', glock='startup',
               grassi='startup', bruno_senna='startup',
               raikkonen='unknown', heidfeld='unknown', fisichella='unknown',
               nakajima='unknown', badoer='unknown'),
}


def seat_hint(driver, year, default):
    key = MOVES.get(year, {}).get(driver, default)
    return ALIASES.get(key, key)


def backing(team, year):
    """Coarse resource tier: front-running works partnership / other
    works or large budget / privateer / small / startup. The 'team' keys
    here are canonicalized in history.py. Based on F1 domain knowledge.
    """
    if team == 'ferrari':
        return .75
    if team == 'mclaren':
        return .75 if year >= 1985 else .6
    if team == 'williams':
        if year <= 1997 or 2001 <= year <= 2005:
            return .73
        if 1998 <= year <= 2000:
            return .64
        return .46
    if team == 'benetton':
        if year == 2010:
            return .54  # sale of majority stake to Genii
        if 1993 <= year <= 1998 or 2003 <= year:
            return .68
        return .55 if year >= 1987 else .4
    if team == 'red_bull':
        if year == 2010:
            return .73  # winning Newey/Renault package
        if year >= 2007:
            return .58
        if year >= 2000:
            return .5
        return .39
    if team == 'bar':
        if year == 2010:
            return .67  # Mercedes works, ex-Brawn
        if year == 2009:
            return .31  # Honda pulling out
        return .59 if year >= 2004 else .49
    if team == 'sauber':
        if 2006 <= year <= 2009:
            return .62
        return .42
    if team == 'toyota':
        return .56
    if team == 'jordan':
        if year <= 2002:
            return .47
        if year <= 2004 or year >= 2009:
            return .37
        return .24
    if team == 'minardi':
        return .3 if year >= 2006 else .14
    if team in ['super_aguri', 'startup', 'forti', 'simtek', 'pacific']:
        return .11
    if team in ['brabham', 'team_lotus'] and year < 1989:
        return .60
    if team in ['ligier', 'arrows', 'tyrrell', 'march']:
        return .36
    return .25
