"""Read the RelBench tables. Times are UTC days and ids are the RelBench keys."""
from types import SimpleNamespace
from pathlib import Path
import duckdb
import pandas as pd
import numpy as np

ROOT = Path('/input/relbench/rel-stack')
TASK = ROOT / 'tasks/user-badge'
VAL = '2020-10-01'
TEST = '2021-01-01'
HORIZON = 91


def day(t):
    return pd.Timestamp(t).value / 86400e9


def dates(n=24, end=VAL):
    return pd.date_range(end=end, periods=n, freq=f'{HORIZON}D').strftime('%Y-%m-%d').tolist()


def take(table, t):
    # RelBench reindexed all the tables by ascending creation date.
    n = np.searchsorted(table.d, t, side='right')
    return SimpleNamespace(**{k: v[:n] for k, v in vars(table).items()})


def sub(table, selection):
    return SimpleNamespace(**{k: v[selection] for k, v in vars(table).items()})


# All text features here are row-wise. Use the profile and post fields as
# supplied in the database, not a reconstruction from a later event log.
PROFILE_SQL = r"""
    coalesce(AccountId,-1) acct,
    length(AboutMe) bio,
    length(Location) loc,
    length(WebsiteUrl) url,
    length(DisplayName) nm,
    lower(DisplayName) lname,
    regexp_matches(DisplayName, '^user[0-9]+$') anon,
    regexp_matches(DisplayName, '[0-9]') digit,
    regexp_matches(DisplayName, '[a-z][A-Z]') camel,
    regexp_matches(DisplayName, '[A-Z]') cap,
    regexp_matches(DisplayName, '[^ -~]') foreign_nm,
    regexp_matches(DisplayName, '[^a-zA-Z0-9 ]') special,
    regexp_matches(DisplayName, '[a-zA-Z] [a-zA-Z]') multi,
    regexp_matches(DisplayName, '(^[A-Z][a-z]+ [A-Z][a-z]+$)') realname,
    regexp_matches(DisplayName, '(stat|math|quanti|algo|regress|data|machine|learn|analys|model|bayes|econ|probab|predict|logit|glm|neural|phd|research|student|novice|newbie|noob)', 'i') nm_topic,
    regexp_matches(Location, '(india|bengaluru|bangalore|mumbai|delhi|hyderabad|karnataka|chennai|pune)', 'i') india,
    regexp_matches(Location, '(united states|us[a]?\b|\b[A-Z][A-Z]\b$|new york|california|francisco|united kingdom|london|canada|australia)', 'i') eng,
    contains(Location, ',') loc_comma,
    regexp_matches(WebsiteUrl,'^(https:|.*github|.*linkedin)','i') link,
    regexp_matches(AboutMe, '(stat|quanti|math|regress|data|machine|learn|analys|model|bayes|econ|probab|predict|neural|artificial intel|bioinfo|\\|\bML\b|\bAI\b)', 'i') bio_topic,
    regexp_matches(AboutMe, '(ph.?d|student|academic|scien|univers|research|graduate|studying)', 'i') bio_schol,
    regexp_matches(AboutMe, '(software|develop|program|engineer|cod[eio]|javascript|web|java|python)', 'i') bio_prog,
    regexp_matches(AboutMe, '(github|linkedin|https:|<a href)', 'i') bio_link,
    regexp_matches(AboutMe, '(201[0-9]|202[0-9])') bio_date,
    ends_with(AboutMe, chr(10)) bio_nl
"""

POST_SQL = r"""
    ParentId parent,
    PostTypeId kind,
    Tags tags,
    ContentLicense license,
    length(Title) title,
    length(Body) body,
    length(Body)-length(replace(Body,' ','')) wordmath,
    length(Body)-length(replace(Body,'$','')) maths,
    contains(Body,'<code>') code,
    contains(Body,'<img') img,
    contains(Body,'<a href') link,
    contains(Body,'<strong>') bold,
    contains(Body,'<blockquote>') quote,
    contains(lower(Body),'thank') thanks,
    (length(Body)-length(replace(Body,'<p>','')))//3 pars,
    length(Body)-length(replace(Body,'?','')) qmarks,
    length(Tags)-length(replace(Tags,'>','')) ntags,
    contains(Title, '?') quest,
    regexp_matches(Title,'^(how|why|what|when|does|where|can|is|which|are|should) ', 'i') how,
    regexp_matches(Title,'(difference|versus| vs|mean|interpret|definition|intuition|example|explain|intuiti|between|meaning)', 'i') compare,
    regexp_matches(Title,'(test|distribut|p.value|correlat|significan|probabili|variance|chi-|normal|averag|hypoth|t-test)', 'i') stat,
    regexp_matches(Title,'(regress|logit|model|mixed|logistic|coeffic|anova|predict|linear|residual|glm|lme)', 'i') model,
    regexp_matches(Title,'(neural|learning|classif|network|deep |random forest|gradient|svm|cluster|kernel|train|bias)', 'i') ml,
    regexp_matches(Title,'(\br\b|spss|stata|python|software|excel|ggplot|sas|package|matlab|function)', 'i') soft,
    regexp_matches(Title,'[0-9]') number,
    regexp_matches(Title,'(my |I |help|dataset|data set|assignment)', 'i') personal,
    regexp_matches(Title,'[^a-zA-Z0-9?, -]') tspecial,
    regexp_matches(Tags,'<(r|stata|spss|python|sas|matlab|software|excel)>') tagsoft,
    regexp_matches(Tags,'<(machine-learning|neural-networks|deep-learning|classification|clustering|svm|random-forest|reinforcement-learning)>') tagml,
    regexp_matches(Tags,'<(bayesian|mathematical-statistics|self-study|distributions|probability|maximum-likelihood|random-variable|proof)>') tagtheory,
    regexp_matches(Tags,'<(regression|logistic|hypothesis-testing|anova|multiple-regression|linear-model|mixed-model|p-value|correlation)>') tagstat
"""


class Database:
    def __init__(self, cutoff=TEST):
        c = duckdb.connect()
        c.execute('set threads=8')
        self.end = day(cutoff)

        def load(table, fields, time='CreationDate'):
            path = ROOT/'db'/(table+'.parquet')
            sql = (f"select Id id_key, epoch({time})/86400 d, {fields} from '{path}' "
                   f"where {time} <= timestamp '{cutoff}' order by Id")
            arrs = c.sql(sql).fetchnumpy()
            ids = arrs.pop('id_key')
            assert np.array_equal(ids, np.arange(len(ids)))
            for k, a in arrs.items():
                if a.dtype.kind == 'O':
                    if np.ma.isMaskedArray(a):
                        a = a.filled('')
                elif a.dtype.kind in 'biu':
                    a = a.astype('int32')
                    if np.ma.isMaskedArray(a):
                        a = a.filled(-1 if k in ['p','u','parent','rel'] else 0)
                arrs[k] = np.asarray(a)
            assert np.all(np.diff(arrs['d']) >= 0)
            return SimpleNamespace(**arrs)

        self.users = load('users', PROFILE_SQL)
        self.badges = load('badges', "UserId u, Class cl, case when TagBased then 'tag' else Name end b", 'Date')
        self.votes = load('votes', 'UserId u, PostId p, VoteTypeId k')
        self.comments = load('comments', 'UserId u, PostId p, length(Text) len, contains(Text,\'@\') mention')
        self.history = load('postHistory', 'UserId u, PostId p, PostHistoryTypeId k, ContentLicense license')
        self.links = load('postLinks', 'PostId p, RelatedPostId rel, LinkTypeId k')
        self.posts = load('posts', 'OwnerUserId u, '+POST_SQL)
        self.posts.q = np.where(self.posts.kind==1, np.arange(len(self.posts.d)), self.posts.parent).astype('int32')
        c.close()

        # A proxy for age on the wider Stack Exchange network. Compare the
        # network account number to the local upper envelope *at registration*.
        a, t = self.users.acct, self.users.d
        newest = pd.Series(a).rolling(35, min_periods=1).max().to_numpy()
        self.users.id_delta = newest - a
        self.users.id_ratio = a / np.maximum(newest, 1)
        self.users.newacct = (a >= newest).astype('int32')
        frontier = np.maximum.accumulate(np.where((newest > 3e6) & (t < day('2013-01-01')),0,newest))
        # searchsorted may return a position after i for an outlier; cap at i
        idx = np.minimum(np.searchsorted(frontier,a),np.arange(len(t)))
        self.users.net_age = t - t[idx]
        # Trailing signals (can be unstable for very early accounts).
        self.users.prev_reg = np.diff(t, prepend=t[0]-1)
        self.users.reg_rate = np.arange(len(a)) - np.searchsorted(t, t-7)
        self.users.repeat_nm = pd.Series(self.users.lname).groupby(self.users.lname, sort=False).cumcount().to_numpy()
        self.users.dow = np.floor(t+3) % 7
        self.users.hour = np.floor((t%1)*24)
        self.users.weekend = self.users.dow>=5
        del self.users.lname

    def asof(self, cutoff):
        t = day(cutoff)
        assert t <= self.end
        return SimpleNamespace(**{k: take(v, t) for k,v in vars(self).items() if k != 'end'}, t=t)
