"""Cold-start priors from feeder racing and test-driver affiliations.

Approximate, not an exhaustive registry. A year is the first January at
which to consider the signal. No attempt is made to specify when or where
someone starts in F1.
"""

# Examples: good seasons in F3000 / GP2 / Formula Nippon / CART / World
# Series, or standout results lower down the ladder.
RESULTS = {
    1995: 'fisichella', 1996: 'sospiri fontana',
    1997: 'trulli ralf_schumacher zanardi', 1998: 'rosa zonta heidfeld montoya',
    1999: 'button', 2000: 'alonso', 2001: 'raikkonen massa webber',
    2002: 'sato wilson bourdais', 2003: 'matta firman rosberg',
    2004: 'hamilton', 2005: 'liuzzi kovalainen piquet_jr vettel',
    2006: 'kubica', 2007: 'sutil resta',
    2008: 'glock hulkenberg grosjean grassi',
    2009: 'alguersuari ricciardo bottas hartley bruno_senna garde',
    2010: 'petrov jules_bianchi vergne kobayashi perez ericsson',
}
# Major programme ties / testing (including manufacturer support in
# feeder series). E.g. McLaren-Mercedes support of Hamilton since karting,
# Kovalainen in Renault Driver Development, BMW-supported Vettel, and
# Mercedes DTM driver di Resta testing at Jerez in Dec 2009.
DEVELOPMENT = {
    1998: 'montoya heidfeld', 1999: 'hamilton', 2001: 'davidson webber',
    2002: 'alonso', 2003: 'rosberg kovalainen kubica',
    2004: 'montagny vettel', 2005: 'liuzzi speed',
    2007: 'piquet_jr nakajima kobayashi glock', 2008: 'grosjean buemi',
    2009: 'hulkenberg grassi', 2010: 'resta jules_bianchi ricciardo hartley',
}
# Strongest prior for standout graduates with ties to a championship-
# calibre F1 programme (long-term backing, works testing, etc.).
WORKS = {
    1998: 'montoya heidfeld', 2004: 'hamilton', 2005: 'kovalainen',
    2006: 'kubica vettel rosberg', 2007: 'piquet_jr',
}


def pedigree(driver, origin):
    def found(links):
        return any(driver in s.split() for start, s in links.items() if start <= origin)
    if found(WORKS):
        return 3
    return int(found(RESULTS)) + int(found(DEVELOPMENT))
