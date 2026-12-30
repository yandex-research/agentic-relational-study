"""Read the RelBench snapshot. The unit we model is a customer x shopping day (event)."""
import datetime as dt
from pathlib import Path
import subprocess
import ctypes
import numpy as np
import polars as pl

ROOT = Path('/input/relbench/rel-hm')
START = dt.date(2019, 9, 7)
VAL = 366
TEST = 373


def dayno(column):
    return (column.cast(pl.Date) - pl.lit(START)).dt.total_days().cast(pl.Int32)


def transactions(end):
    # cents undo the price rescaling; channel=1 means online (sales_channel_id=2)
    t = (pl.scan_parquet(ROOT / 'db/transactions.parquet')
         .select(dayno(pl.col('t_dat')).alias('day'),
                 pl.col('customer_id').cast(pl.Int32).alias('cid'),
                 pl.col('article_id').cast(pl.Int32).alias('aid'),
                 (pl.col('price')*59000).round(0).cast(pl.Int32).alias('price'),
                 (pl.col('sales_channel_id')-1).cast(pl.Int32).alias('web'))
         .filter(pl.col('day') <= end).collect())
    return t.sort(['cid','day'],maintain_order=True)


def customers():
    c = pl.read_parquet(ROOT / 'db/customer.parquet').sort('customer_id')
    assert (c['customer_id'].to_numpy()==np.arange(len(c))).all()
    return c.select(
        pl.col('FN').fill_null(0).alias('fn'),
        pl.col('Active').fill_null(0).alias('active'),
        pl.col('club_member_status').replace_strict({'ACTIVE':1,'PRE-CREATE':0,'LEFT CLUB':-1},default=2).alias('member'),
        pl.col('fashion_news_frequency').replace_strict({'NONE':0,'Regularly':1,'Monthly':2},default=-1).alias('news'),
        pl.col('age').fill_null(-1),
        pl.len().over('postal_code').alias('postal_count'),
        pl.col('postal_code').rank('dense').alias('pcid'),
    ).cast(pl.Int32)


def articles():
    a = pl.read_parquet(ROOT / 'db/article.parquet').sort('article_id')
    assert (a['article_id'].to_numpy()==np.arange(len(a))).all()
    return a.select(*[pl.col(k).rank('dense').alias(n) for n,k in [
        ('prod','product_code'),('ptype','product_type_no'),('group','product_group_name'),
        ('patt','graphical_appearance_no'),('color','colour_group_code'),
        ('value','perceived_colour_value_id'),('cc','perceived_colour_master_id'),('dept','department_no'),
        ('idx','index_code'),('ig','index_group_no'),('sect','section_no'),('gg','garment_group_no')]],
        pl.col('product_code').alias('code'),pl.col('detail_desc').str.len_chars().fill_null(0).alias('desc_len')
    ).cast(pl.Int32)


def events(t):
    c, d = (t[x].to_numpy() for x in ('cid','day'))
    ix = np.r_[0,np.flatnonzero((c[:-1]!=c[1:]) | (d[:-1]!=d[1:]))+1].astype(np.int32)
    return pl.DataFrame(dict(cid=c[ix],day=d[ix],beg=ix,qty=np.diff(ix,append=np.int32(len(c)))))


def cpp(name):
    """Compile the feature kernels locally. No binary artifacts are submitted.

    Arrays passed through ctypes have one row per customer, article,
    transaction or event and a layout matching the corresponding C++ struct.
    Features are float32, ids/indices are int32. A call with zero rows asks
    the library for the output column names, in memory order.
    """
    src = Path(__file__).with_name(name+'.cpp').resolve()
    dst = Path('/work')/(name+'.so')
    if not dst.exists() or src.stat().st_mtime>dst.stat().st_mtime:
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared','-fopenmp',str(src),'-o',str(dst)],check=True)
    return ctypes.CDLL(str(dst))


def ptr(x):
    assert isinstance(x, np.ndarray) and x.flags.c_contiguous
    assert x.dtype in (np.int32, np.float32)
    return x.ctypes.data_as(ctypes.c_void_p)


def stats(e,t,a,c):
    """Base features, one row per shopping day. The time series for each customer is causal."""
    day = e['day'].to_numpy()
    cid = e['cid'].to_numpy()
    aid = t['aid'].to_numpy()
    price = t['price'].to_numpy()
    web = t['web'].to_numpy()
    # 1..10 = A B C D F G H I J S
    art = {k:a[k].to_numpy()[aid] for k in ('ig','idx','group','prod','ptype','sect','dept','color')}
    art['article'] = aid
    beg = e['beg'].to_numpy()
    qty = e['qty'].to_numpy()
    f = {k:c[k].to_numpy()[cid] for k in c.columns if k!='pcid'}
    basket = np.cumsum(np.bincount(beg, minlength=len(t))) << 20

    def add(x): return np.add.reduceat(x,beg,dtype=np.float32)
    def mean(x): return add(x)/qty.astype('f')
    def mx(x): return np.maximum.reduceat(x,beg)
    def mn(x): return np.minimum.reduceat(x,beg)
    def uniq(x):
        # count distinct values within each basket
        code = basket + x
        code.sort()
        return add(np.r_[True,code[1:]!=code[:-1]])
    f.update(t=day,qty=qty,web=mean(web),spent=add(price),pr=mean(price),expensive=mx(price),cheap=mn(price),
             odd=mean(price%100!=99),pr_diff=mx(price)-mn(price),
             max_aid=mx(aid),min_aid=mn(aid),mid_aid=mean(aid),nprice=uniq(price))
    for k,x in art.items(): f['n'+k] = uniq(x)
    f['dups'] = qty-f['narticle']
    f['dup_pct'] = 1-f['narticle']/qty
    f['variety'] = f['nprod']/qty
    f['types_pct'] = f['nptype']/qty
    f['colors_pct'] = f['ncolor']/qty
    f['multi_color'] = f['narticle']-f['nprod']
    for i,k in enumerate(['ladies','lingerie','access','divided','mens','baby','child','teen','ch_acc','sport']):
        f[k] = mean(art['idx']==i+1)
    f['kids'] = mean(art['ig']==4)
    return pl.DataFrame(f).cast(pl.Float32)


def hists(e, s):
    """Cumulative customer features and interarrival time summaries."""
    h = cpp('history').history
    h.restype = ctypes.c_char_p
    inds = e.select('cid', 'day').to_numpy(order='c')
    fields = ['qty', 'web', 'spent', 'pr', 'odd', 'expensive', 'cheap', 'dups',
              'nprod', 'narticle', 'variety', 'kids', 'mens', 'ladies', 'divided',
              'lingerie', 'access', 'sport', 'types_pct', 'colors_pct']
    feat = s.select(fields).to_numpy(order='c')
    assert inds.dtype == 'int32' and feat.dtype == 'float32'
    names = h(0, ptr(inds), ptr(feat), None).decode().split()
    out = np.empty((len(e), len(names)), np.float32)
    h(len(e), ptr(inds), ptr(feat), ptr(out))
    return pl.DataFrame(out, schema=names, orient='row')


def chunks(sorted_key):
    edges = np.flatnonzero(sorted_key[1:] != sorted_key[:-1]) + 1
    return np.r_[0, edges, len(sorted_key)].astype('i')


def item_features(e, t, a, c, s, h):
    """Two chronological passes: product audience, then personal affinity."""
    lib = cpp('items')
    lib.itemnames.restype = ctypes.c_char_p
    fields = lib.itemnames().decode().split()
    v = np.empty((len(t), len(fields)), 'f')
    aid = t['aid'].to_numpy()
    day = t['day'].to_numpy()
    tr = t.to_numpy(order='c')
    art = a.to_numpy(order='c')
    cu = c.to_numpy(order='c')
    # Sentinel for evaluating seven-day activity at the right boundary of the data
    ev = np.vstack((e.to_numpy(order='c'), np.array([[-1,-1,0,0]], 'i')))
    assert all(x.dtype == 'int32' for x in (ev, tr, art, cu))
    ei = np.repeat(np.arange(len(e), dtype='i'), ev[:-1, 3])
    prev = pl.concat([s, h], how='horizontal').select(
        'days', 'recent90', 'gap', 'pr', 'dups', 'narticle', 'web',
        'freq100', 'p_web').to_numpy(order='c')
    assert prev.dtype == 'float32'
    lib.by_item.restype = None
    for kind, key in enumerate((aid, a['prod'].to_numpy()[aid])):
        perm = np.argsort(key*512 + day, kind='stable').astype('i')
        ix = chunks(key[perm])
        lib.by_item(kind, len(ix)-1, *map(ptr, (ix, perm, tr, ei, ev, prev, cu, v)))
    lib.by_cust.restype = ctypes.c_char_p
    ix = chunks(ev[:-1, 0])
    args = [ptr(x) for x in (ix, tr, ev, art, v)]
    names = lib.by_cust(0, *args, None).decode().split()
    out = np.empty((len(e), len(names)), 'f')
    lib.by_cust(len(ix)-1, *args, ptr(out))
    return (pl.DataFrame(out, schema=names, orient='row'),
            pl.DataFrame(v, schema=fields, orient='row'))


def dynamic(e, t, a, s, v):
    """Reordering propensity, discounts and demand-adjusted frequency."""
    lib = cpp('dynamics')
    ev = e.to_numpy(order='c')
    art = a.to_numpy(order='c')
    tr = t.to_numpy(order='c')
    orders = s.select('gap', 'web', 'daydisc', 'disc', 'spent', 'amt_day', 'odd', 'dups',
                      'days', 'active', 'age', 'member', 'last_sku', 'off10', 'off20',
                      'off25').to_numpy(order='c')
    it = v.select('disc', 'daydisc', 'weekdisc', 'dup', 'repeat', 'agep', 'popweek').to_numpy(order='c')
    perm = np.argsort(ev[:, 1], kind='stable').astype('i')
    names = 'sku style dept type cat risk dup dupch again qty frequency prev'.split()
    r = np.empty((len(t), len(names)), 'f')
    assert it.dtype == orders.dtype == 'float32'
    lib.markets.restype = None
    lib.markets(len(e), *map(ptr, (perm, ev, art, tr, it, orders, r)))
    day = ev[:, 1]
    web = orders[:, 1] >= .5

    def sums(x=None):
        return np.bincount(day*2 + web, x, minlength=(day.max()+1)*2).reshape(-1, 2)

    vol = sums()
    den = vol.clip(1)
    # Approximate volumes by weekday, as units of measurement. Day 0 = Saturday.
    typical = np.array([[6800,7900], [3000,7400], [3600,7500], [4200,7250],
                        [4700,8100], [5100,7850], [5900,7600]])
    base = typical[np.arange(len(vol)) % 7]
    cal = np.column_stack([vol.cumsum(0)/[5000,7400], vol/base, sums(orders[:, 2])/den,
                           sums(orders[:, 4]/ev[:, 3])/den, sums(ev[:, 3])/den, base]).astype('f')
    lib.dynamics.restype = ctypes.c_char_p
    args = [ptr(x) for x in (ev, tr, it, orders, r, cal)]
    feat = lib.dynamics(0, *args, None).decode().split()
    out = np.empty((len(e), len(feat)), 'f')
    lib.dynamics(len(e), *args, ptr(out))
    return (pl.DataFrame(out, schema=feat, orient='row'),
            pl.DataFrame(r, schema=['r_'+n for n in names], orient='row'))


def wardrobe(e, t, a, s, v):
    """Cross recent product trends with categories from each customer's history."""
    lib = cpp('wardrobe')
    ev = e.to_numpy(order='c')
    art = a.to_numpy(order='c')
    tr = t.to_numpy(order='c')
    orders = s.select('qty', 'web', 'disc', 'pr', 'age', 'odd', 'last_sku').to_numpy(order='c')
    it = v.select('disc', 'daydisc', 'agep', 'age_ch', 'popd', 'popweek',
                  'repeat', 'dup').to_numpy(order='c')
    lib.wardrobe.restype = ctypes.c_char_p
    args = [ptr(x) for x in (ev, tr, art, it, orders)]
    feat = lib.wardrobe(0, *args, None).decode().split()
    out = np.empty((len(e), len(feat)), 'f')
    lib.wardrobe(len(e), *args, ptr(out))
    return pl.DataFrame(out, schema=feat, orient='row')
