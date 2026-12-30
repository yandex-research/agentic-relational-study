"""Textual signals of expertise, topic choice and long-term interest.

The learned text scores are cross-fitted by *author*. At each outer cutoff
we only supervise on posts with an entirely observed follow-up period.
"""
import numpy as np
import polars as pl
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from features import as_np, key, changes, ratio


def word_matrix(text, fit, pattern, min_df=20, bigram=False, sublinear=True):
    """Sparse count matrix. The vocabulary and IDF use reference documents only."""
    token = text.fill_null('').str.to_lowercase().str.extract_all(pattern)
    sizes = token.list.len().to_numpy()
    r = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
    tok = token.explode(empty_as_null=False)
    valid = pl.Series(fit[r])
    vocab = tok.filter(valid).value_counts(sort=False)
    vocab = vocab.filter(pl.col('count') >= min_df).sort(tok.name)[tok.name]
    cols = tok.replace_strict(vocab, np.arange(len(vocab), dtype='int32'), default=len(vocab)).to_numpy().astype('int32')
    use = cols < len(vocab)
    def make(row, col, dim):
        x = sparse.csr_matrix((np.ones(len(row), dtype=np.float32), (row, col)), shape=(len(text), dim))
        df = np.asarray((x[fit] > 0).sum(axis=0)).ravel()
        x = x[:, df >= min_df]
        if sublinear:
            x.data = 1 + np.log(x.data)
        idf = np.log((1 + fit.sum()) / (1 + df[df >= min_df])).astype('float32') + 1
        x.data *= np.power(idf[x.indices], .65)
        return x
    x = make(r[use], cols[use], len(vocab))
    if bigram:
        idx = np.flatnonzero(use[1:] & use[:-1] & (r[1:] == r[:-1]))
        pair = pl.Series('pair', cols[idx].astype(np.int64) * len(vocab) + cols[idx + 1])
        vv = pair.filter(pl.Series(fit[r[idx]])).value_counts().filter(pl.col('count') >= min_df).sort('pair')['pair']
        cc = pair.replace_strict(vv, np.arange(len(vv), dtype='int32'), default=len(vv)).to_numpy().astype('int32')
        ok = cc < len(vv)
        xb = make(r[idx[ok]], cc[ok], len(vv))
        x = sparse.hstack([x, .75 * xb], format='csr')
    return normalize(x, copy=False)


def learned(posts, db, seed=0, nfold=5):
    u, t = as_np(posts, 'u'), as_np(posts, 't')
    e = db.events
    eu, et = as_np(e, 'u'), as_np(e, 't')
    # Active weeks over the following year excluding immediate discussion.
    m = changes(eu, np.floor(et / 7))
    k = key(eu[m], et[m])
    weeks = np.searchsorted(k, key(u, t + 365), 'right') - np.searchsorted(k, key(u, t + 7), 'right')
    late = np.searchsorted(k, key(u, t + 365), 'right') - np.searchsorted(k, key(u, t + 90), 'right')
    y = np.log1p(weeks) + .65 * (late > 0)
    # Also predict sustained interest from the language of returning posters.
    # Use a fixed-width window so this auxiliary label isn't driven by age.
    prior = np.searchsorted(k, key(u, t), 'left') - np.searchsorted(k, key(u, t - 365), 'left')
    both = np.log1p(weeks + prior) + .65 * ((late > 0) | (prior > 1))
    fit = t + 365 <= db.cutoff
    kidx = np.arange(len(u)) - np.searchsorted(u, u)
    earliest = kidx == 0
    train = fit & earliest
    weight = (1. / (1. + kidx)**1.15).astype('float32')
    fold = np.random.default_rng(seed).integers(nfold, size=int(u.max()) + 1)[u]
    word_pat = r"[a-z][a-z]+|\\[a-z]+|[?$]|\b[rxynp]\b"
    # Fit the vocabulary on mature initial posts. All inputs are post rows,
    # independent of the existence and composition of any query file.
    tags = word_matrix(posts['tags'], train, r'[^<>\s]+', min_df=10)
    title = word_matrix(posts['title'], train, word_pat, min_df=15)
    body = word_matrix(posts['body'].str.slice(0, 6000), train, word_pat, min_df=25, bigram=True)
    text = sparse.hstack([body, .47 * title, .5 * tags], format='csr')
    ans = {}
    specs = [('tag', tags, train, y, 20), ('body', body, train, y, 6),
             ('text', text, train, y, 14), ('durable', text, fit, both, 8)]
    with threadpool_limits(limits=1):
        for name, x, which, label, alpha in specs:
            pred = np.zeros(len(t), dtype='float32')
            for i in range(nfold):
                isval = fold == i
                tr = which & ~isval
                model = Ridge(alpha=alpha, solver='lsqr', tol=.0005, max_iter=60)
                model.fit(x[tr], label[tr].astype('float32'), sample_weight=weight[tr])
                pred[isval] = model.predict(x[isval])
            ans[name] = pred
    return ans


def style(posts):
    b = pl.col('body').fill_null('')
    l = b.str.to_lowercase()
    title = pl.col('title').fill_null('')
    tags = pl.col('tags').fill_null('')
    patterns = {
        'first':r'\bi\b|\bmy\b|\bme\b', 'we':r'\b(we|our)\b', 'you':r'\b(you|your)\b',
        'thanks':r'thank|appreciat|grateful|please|sorry|[Hh]ello|\bhi\b',
        'novice':r'beginner|new to|not sure|not familiar|newbie|simple question|first (post|time)|someone|anyone|struggling',
        'study':r'homework|assignment|study|studying|student|exercise|textbook|exam\b|course|class\b|teacher|project\b|university',
        'paper':r'paper|research|literature|journal|report|analysis|experiment',
        'code':r'\b(r|matlab|python|spss|stata|sas|julia|sklearn|tensorflow|numpy|pandas)\b|package|function|algorithm',
        'spss':r'\bspss\b|\bsas\b|\bstata\b', 'r':r'\br\b',
        'ml':r'machine learning|neural|model|classification|prediction|classifier|train|forecast|deep learning|network|regularization',
        'prob':r'probability|dice|die |card\b|coin|chance|random|distribution|expected value',
        'math':r'theorem|lemma|proof|prove|converge|integral|formula|equation|assum|definition|deriv|estimate|estimator',
        'stat':r'test\b|significan|regression|variance|p-value|correlation|anova|data|normality|residual|statistic',
        'link':r'https?://', 'stack':r'stack(exchange|overflow)|cross ?validated|this site',
        'edit':r'edit:|update|added|clarif', 'image':r'!\[|imgur',
        'dollar':r'\$', 'question':r'\?', 'number':r'[0-9]+', 'break':r'\n', 'backticks':r'`',
        'arrow':r'<-|->|=>', 'mathcmd':r'\\[a-z]+', 'punct':r'[,.;:]', 'upper':r'[A-Z]',
    }
    tag_patterns = {
        'self':r'self-study|homework', 'dev':r'<r>|python|spss|stata|sas>|matlab',
        'ml':r'machine|neural|deep|network|classification|cluster|random-forest|predict|logistic',
        'hyp':r'test|signific|anova|correl|p-value|experiment|power|sample-size',
        'bayes':r'bayes|mcmc|prior|posterior|hierarch|monte-carlo|markov',
        'reg':r'regress|linear|mixed|multilevel|panel|time-series|economet|survival|model',
        'prob':r'probab|distribution|math|estimat|asymptot|variance|normal|random-variable|expect|likelihood|mean|matri|theory',
    }
    out = posts.select(
        length=b.str.len_chars(), words=b.str.count_matches('[a-zA-Z]+'),
        title=title.str.len_chars(), titlenew=title.str.contains('(?i)^how|what|which|can|why'),
        titleq=title.str.contains(r'\?'), tags=tags.str.count_matches('<'),
        **{n:(l if n != 'upper' else b).str.count_matches(p) for n, p in patterns.items()},
        **{'tag_' + n:tags.str.contains(p) for n, p in tag_patterns.items()})
    ans = {col:out[col].to_numpy().astype('float32') for col in out.columns}
    for n in ('upper', 'first', 'dollar', 'number', 'break', 'link', 'punct', 'question'):
        ans[n + '_density'] = ans[n] * 100 / (ans['length'] + 100)
    ans['wordsize'] = ratio(ans['length'], ans['words'])
    return ans


def prepare_text(db, seed=0):
    db.textposts = db.posts.drop_nulls('u').filter(pl.col('kind').is_in([1, 2])).sort(['u', 't', 'p'])
    db.style = style(db.textposts)
    db.learned = learned(db.textposts, db, seed)


def content(x, db):
    h = x.history(db.textposts)
    for n, a in db.style.items():
        x.add('sty_' + n, h.mean(a))
        if n in ['length', 'words', 'tags', 'tag_self', 'dollar', 'link', 'thanks', 'code', 'first', 'title', 'break', 'backticks', 'stack', 'study', 'novice']:
            x.add('sty_' + n + '_last', h.last(a))
    for n, a in db.learned.items():
        for method in ('first', 'mean', 'last'):
            x.add('txt_' + n + '_' + method, getattr(h, method)(a))
    comm = db.comments.drop_nulls('u').sort(['u', 't', 'Id'])
    c = x.history(comm)
    s = comm['Text'].fill_null('')
    length = s.str.len_chars().to_numpy()
    x.add('sty_com_length', c.mean(length))
    x.add('sty_com_length_last', c.last(length))
    for col, p in dict(mentions='@', math=r'\$', thanks='(?i)thank|cheers', question=r'\?', link='(?i)http|stackexchange', code='`').items():
        x.add('sty_com_' + col, c.mean(s.str.contains(p).to_numpy()))
    # Overall effort invested in contributions (separate frequency and size)
    total = c.sum(length) + h.sum(db.style['length'])
    x.add('sty_total_chars', total)
    x.add('sty_total_per_thread', ratio(total, x.th.n))
    x.add('sty_total_per_day', ratio(total, x.data['evt_days']))
