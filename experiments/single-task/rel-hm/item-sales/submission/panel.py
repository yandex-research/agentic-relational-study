"""Convert the historical tables to a daily item / channel panel.

No dependency on the query table. Day d denotes the end of day d.
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd

DB = Path('/input/relbench/rel-hm/db')
START = pd.Timestamp('2019-09-07')
TEST = pd.Timestamp('2020-09-14')
D = (TEST - START).days + 1
N = 105542
# A nominal week, used for the units of market share
VOLUME = np.array([84000., 175000.], np.float32)

def day(x):
    return (pd.Timestamp(x) - START).days

def data(path):
    return pd.read_parquet(DB / (path + '.parquet'))

def catalog():
    a = data('article').sort_values('article_id').reset_index(drop=True)
    assert np.all(a.article_id == np.arange(N))
    return a

def articles(a):
    out = pd.DataFrame(index=a.index)
    for c in ['product_type_no', 'product_group_name', 'graphical_appearance_no', 'colour_group_code', 'perceived_colour_value_id', 'perceived_colour_master_id', 'department_no', 'index_code', 'index_group_no', 'section_no', 'garment_group_no']:
        out[c] = pd.factorize(a[c], sort=True)[0]
    for name, col in [('prod', 'product_code'), ('name', 'prod_name'), ('desc', 'detail_desc')]:
        g = a[col].fillna('') if name != 'prod' else a[col]
        code = pd.factorize(g)[0]
        out[name + '_variants'] = np.bincount(code)[code]
    name = a.prod_name.str.lower().fillna('')
    desc = a.detail_desc.str.lower().fillna('')
    out['variant'] = a.groupby('product_code').cumcount()
    out['var_fr'] = out.variant / out.prod_variants
    out['is_black'] = (a.colour_group_name == 'Black')
    out['is_achrom'] = a.perceived_colour_master_name.isin(('Black', 'White', 'Grey', 'Beige'))
    out['is_solid'] = a.graphical_appearance_name == 'Solid'
    out['baby'] = a.index_group_no == 4
    out['men'] = a.index_group_no == 3
    out['len_name'] = name.str.len()
    out['name_num'] = name.str.contains(r'\(\d')
    out['name_pack'] = name.str.contains('pk|pck|pack| pcs|pieces')
    out['len_desc'] = desc.str.len()
    out['cotton'] = desc.str.contains('cotton')
    out['warm'] = desc.str.contains('wool|fleece|warm|knit|padded|hood|lined ')
    out['cool'] = desc.str.contains('sleeveless|short sleeves|linen|bikini|swim|straps|short leg')
    out['long_sleeve'] = desc.str.contains('long sleeves')
    return out.astype('float32')

def daily(cutoff=D - 1):
    # Calculations over transactions are pointwise, within a single day,
    # or prefix operations (e.g., duplicate flags and running prices).
    t0 = time.monotonic()
    a = catalog()
    cust = data('customer').sort_values('customer_id')
    transactions = data('transactions')
    dayid = (transactions.t_dat.to_numpy().astype('datetime64[D]') - np.datetime64(START.date())).astype(np.int32)
    assert np.all(dayid[1:] >= dayid[:-1])
    nd = cutoff + 1
    last = np.searchsorted(dayid, nd)
    dayid = dayid[:last]
    customer = transactions.customer_id.to_numpy(np.int32)[:last]
    item = transactions.article_id.to_numpy(np.int32)[:last]
    channel = transactions.sales_channel_id.to_numpy(np.int8)[:last] - 1
    # undo global price scaling to work with normal retail price points
    price = np.round(transactions.price.to_numpy()[:last] * 590, 2).astype(np.float32)
    del transactions
    def aggregate(i, w=None):
        return np.bincount(i, w, minlength=nd * N).astype(np.float32).reshape(nd, N)
    def scatter_max(i, w):
        out = np.zeros(nd * N, np.float32)
        np.maximum.at(out, i, w)
        return out.reshape(nd, N)
    allidx = item + dayid * N
    listprice = scatter_max(allidx, price)
    np.maximum.accumulate(listprice, axis=0, out=listprice)
    relative = price / listprice[dayid, item]
    # Customer activity before the current basket
    visits = pd.DataFrame({'c':customer, 'd':dayid, 's':channel})
    basket = pd.factorize((dayid.astype(np.int64) * len(cust) + customer) * 2 + channel)[0].astype('int32')
    size = np.bincount(basket).astype(np.float32)
    unique_basket = ~visits.duplicated().to_numpy()
    prior = pd.Series(customer[unique_basket]).groupby(customer[unique_basket], sort=False).cumcount().to_numpy('int32')
    prior = prior[basket]
    del visits
    # previous visits in same day are observable, including both channels
    cid = customer.astype(np.int64) * N + item
    repeat = pd.Series(cid).duplicated().to_numpy()
    dup = pd.Series(basket.astype(np.int64) * N + item).duplicated().to_numpy()
    repeat = repeat & ~dup
    del cid
    age = cust.age.fillna(35).clip(16, 78).to_numpy(np.float32)[customer]
    news = cust.Active.fillna(0).to_numpy(np.float32)[customer]
    del cust
    def others(x, default):
        return np.where(size[basket] > 1, (np.bincount(basket, x).astype(np.float32)[basket] - x) / np.maximum(1, size[basket] - 1), default)
    restprice = others(np.log(price + .1), 2.6)
    restdisc = others(relative, .91)
    older = others((a.index_group_name.to_numpy() == 'Baby/Children')[item].astype('float32'), 0)
    is99 = np.abs(price - np.round(price) + .01) < .002
    print('Processed baskets', round(time.monotonic() - t0, 1), flush=True)
    panels = []
    for s in range(2):
        m = channel == s
        idx = allidx[m]
        n = aggregate(idx)
        sale = aggregate(idx, price[m])
        max_price = scatter_max(idx, price[m])
        # Index of first appearance up to this day; censored for items yet to appear
        ds = np.arange(nd, dtype=np.int16)[:, None]
        first = np.minimum.accumulate(np.where(n > 0, ds, 999), axis=0)
        rec = ds - np.maximum.accumulate(np.where(n > 0, ds, -999), axis=0)
        release = first[dayid[m], item[m]]
        othernew = np.bincount(basket[m], (dayid[m] - release < 7)).astype(np.float32)[basket[m]]
        othernew = np.where(size[basket[m]] > 1, (othernew - (dayid[m] - release < 7)) / np.maximum(size[basket[m]] - 1, 1), 0)
        p = {'n':n, 'sale':sale, 'hi':max_price, 'rec':rec, 'first':first, 'othernew':aggregate(idx, othernew)}
        for k, x in [('dupe', dup), ('repeat', repeat), ('age', age), ('news', news), ('freq', np.log1p(prior)), ('logsize', np.log(size[basket])),
                    ('alone', size[basket] == 1), ('restprice', restprice), ('restdisc', restdisc), ('kids', older), ('p99', is99),
                    ('full', relative > .98), ('frac', relative), ('cheap', relative < .75)]:
            p[k] = aggregate(idx, x[m])
        panels.append(p)
        print('Daily matrices', s + 1, 'done', round(time.monotonic() - t0, 1), flush=True)
    return a, panels, listprice
