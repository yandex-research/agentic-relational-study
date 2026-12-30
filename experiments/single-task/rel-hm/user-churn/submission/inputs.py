"""Neural network inputs. The event index is in customer, date order."""
import numpy as np
import torch
from survival import gpu


# Feature sets used by the different ensemble members.
DAY_FEATS='''t days gap web qty spent pr expensive cheap odd pr_diff nprice narticle nprod nptype nidx nsect
  dup_pct variety types_pct colors_pct multi_color ladies lingerie access divided mens baby child teen ch_acc sport
  kids sku_age sku_age_min ch_age sku_new sku_old sku_last disc disc_max disc_min daydisc weekdisc modedisc relpr
  off10 off15 off20 off25 off_other sale dayoff amt amt_day vouch vouchday pop popd pop7 popchw popstyle only sku_web
  same_price trend7 trendd aud_age aud_fn aud_new aud_freq aud_rate aud_qty aud_dup aud_prev aud_again
  rep_sku rep_style rep_type rep_dep rep_idx sim_type sim_dep sim_idx gap_sku gap_style last_sku last_style
  dress lower upper shoes under acc swim pair dupart duptype'''.split()

PROFILE='''age postal_count member active news fn'''.split()

MEM_FEATS='''tenure first_day since3 since5 since10 avggap shrunkgap priorrate recent7 recent14 recent30 recent90 recent180
  freq7 freq30 freq100 power freq100adj freq30trend loggap stdgap maxgap mingap burst groups groups30 prev_retentions
  retention ret_adj ret14_adj same_dow_pct wd_max we_pct online_days store_days online_gap store_gap switch_pct p_web p_web30
  p_spent p_qty p_qty7 avg_qty avg_spent avg_price max_qty avg_odd avg_dup p_kids p_mens p_ladies p_ling p_acc
  qty_rel spend_rel pr_rel spent_dec100 web_dec30 store_dec30 web_dec100 store_dec100 qty_rate spent_rate
  prev_nidx prev_ntypes life_nart life_nstyle life_type_pct hhi_types hhi_idx h_disc h_off25 h_amt h_again h_prev h_rep'''.split()
DYN_KEYS='''r_min r_max r_type r_dept r_section r_base r_sum r_fresh r_single r_dup r_dupmax r_again r_freq r_qty r_repeat
  d_range d_10 d_15 d_20 d_25 clearance d_coupon d_misc d_voucher a_freq28 a_freq90 a_web90 a_store90 a_rate
  a_risk a_risk_item a_tiny a_coup a_vouchers a_rep a_rep7 a_rep_rate a_nonrep_rate a_nbatch a_same a_change a_rep_risk gap50 gap75'''.split()
WARD_KEYS='''w_hist_type w_recent_type w_hist_sect w_recent_sect w_hist_dept w_recent_dept w_hist_pg
 w_recSim_sect w_recSim_dept w_recSim_offer w_recSim_band w_hot w_cold w_full w_full_recent w_high w_high_recent
 w_sales w_sales_n w_regular_n w_fresh w_recent_pr w_recent_disc w_recent_qty w_storedisc w_webdisc'''.split()


def normalize(x, day, end):
    """Learn scales from training history only. Use asinh compression for
    skewed counts/amounts while leaving small and bounded features linear.
    """
    rng = np.random.default_rng(42)
    fit = gpu(rng.choice(np.flatnonzero(day <= end-14), 100000, replace=False))
    sample = x[fit]
    q = torch.quantile(sample, gpu([.1, .5, .9], torch.float32), dim=0)
    sd = sample.std(0).clamp(min=1e-6)
    mx = sample.abs().amax(dim=0)
    size = (q[2] - q[0]).clamp(min=1e-6)
    skewed = (mx > 2) & ((q[1]-q[0] < .46*size) | (mx > 5*sd)) & (q[1] >= 0)
    scale = torch.maximum(size*.08, sd*.10)
    scale = torch.where((mx < 1000) & (sd >= 1), scale.clamp(min=1.), scale)
    for chunk in x.split(262144):
        chunk.copy_(torch.where(skewed, torch.asinh(chunk/scale), chunk))
    sample = x[fit]
    x.sub_(sample.mean(0)).div_(sample.std(0).clamp(min=1e-5)).clamp_(-4., 4.)
    assert torch.isfinite(x).all()
    return x


def event_inputs(s, end, wardrobe):
    keys = DAY_FEATS + PROFILE + MEM_FEATS + DYN_KEYS
    if wardrobe == 'all':
        keys += [k for k in s.columns if k.startswith('w_')]
    elif wardrobe:
        keys += WARD_KEYS
    x = s.select(keys)
    age, postal, member, web, n, gap, t, news, qty, share, rep = (
        x[k].to_numpy() for k in ['age', 'postal_count', 'member', 'web', 'days', 'gap',
                                  't', 'news', 'qty', 'p_web', 'rep_sku'])
    extra = [age < 0, np.maximum(0, 26-age), np.maximum(0, age-42),
             member == 0, member != 1, postal > 500, news == -1, web < 1, web > 0,
             n == 0, n == 1, n < 4, n > 12, gap <= 2, gap <= 7, gap <= 14, gap <= 30,
             np.log1p(t), t % 7 <= 1, qty == 1, qty > 5, share == 1, share == 0,
             rep == 1, rep == 0]
    while (len(extra)+len(keys)) % 8:
        extra.append(np.zeros(len(t), dtype='f'))
    mat = torch.cat([gpu(x.to_numpy(order='c')), gpu(np.column_stack(extra))], dim=1)
    return normalize(mat, t, end)


def next_match(e, t, a):
    """Additional training labels. Given that some products are ordered
    again on the next visit, learn which of the basket's styles they are.
    """
    day = e['day'].to_numpy()
    cid = e['cid'].to_numpy()
    ix = np.repeat(np.arange(len(e)), e['qty'].to_numpy())
    code = a['prod'].to_numpy()[t['aid'].to_numpy()]
    use = (cid[1:] == cid[:-1]) & (day[1:] - day[:-1] <= 13)
    pair = ix * 131072 + code
    src = np.flatnonzero(np.r_[use, False][ix])
    targets = np.r_[False, use][ix]
    match = np.zeros(len(t), 'f')
    match[src] = np.isin(pair[src] + 131072, pair[targets], kind='sort')
    return gpu(match)


class Baskets:
    def __init__(self, e, t, a, items, end, cap=12):
        # Cap only the neural set encoder; the basket and history statistics
        # use every item, including all items from unusually large baskets.
        self.start = gpu(e['beg'].to_numpy(), torch.int32)
        self.n = gpu(e['qty'].to_numpy(), torch.int32).clamp(max=cap)
        self.arange = gpu(np.arange(cap, dtype='i'))
        aid = t['aid'].to_numpy()
        price = t['price'].to_numpy()
        web = t['web'].to_numpy()
        keys = ['ptype','group','patt','color','value','cc','dept','idx','ig','sect','gg']
        cats = a.select(keys).to_numpy(order='c')
        offsets = cats.max(0).cumsum() - cats.max(0)
        self.cats = gpu(cats+offsets, torch.int32)
        self.ncat = int(cats.max(0).sum()+2)
        self.aid = gpu(aid, torch.int32)
        x = gpu(items.to_numpy(order='c'), torch.float32)
        ext = np.column_stack([price, web, price % 100 == 99, aid,
                               a['desc_len'].to_numpy()[aid], price > 2999])
        x = torch.cat([x, gpu(ext, torch.float32)], 1)
        self.x = normalize(x, t['day'].to_numpy(), end).half()
        self.match = next_match(e, t, a)

    def get(self, idx):
        n = self.n[idx]
        mask = self.arange < n[:, None]
        p = (self.start[idx, None]+self.arange).masked_fill_(~mask, 0)
        return self.x[p], self.cats[self.aid[p]], mask, n, p


class Sequences:
    def __init__(self, e, end, length=24):
        """Pack histories into blocks. Supervise each training visit once.
        Each later block of a long history includes the preceding half-block
        for context. A unidirectional GRU processes all these sequences.
        """
        self.length = length
        cid = e['cid'].to_numpy()
        day = e['day'].to_numpy()
        ix = np.flatnonzero(day < end).astype('i')
        c = cid[ix]
        starts = np.r_[0, np.flatnonzero(c[1:] != c[:-1])+1, len(ix)].astype('i')
        lens = np.diff(starts)
        stride = length//2
        packed = []
        # Final column: flag indicating a block with a warmup prefix
        for pos in [0] + list(range(length, lens.max(), stride)):
            lo = max(0, pos-stride)
            sub = lens > pos
            arr = lo + np.arange(length, dtype='i')
            idx = np.where(arr[None, :] < lens[sub, None],
                           ix[np.minimum(starts[:-1][sub, None]+arr, len(ix)-1)], -1)
            packed.append(np.column_stack([idx, np.full(len(idx), int(pos > 0), 'i')]))
        self.train = gpu(np.vstack(packed), torch.long)

        # Score one history per observed customer, in a fixed database-defined
        # order. The masked query table isn't needed even for inference.
        self.positions = np.r_[np.flatnonzero(cid[:-1] != cid[1:]), len(cid)-1].astype('i')
        last = self.positions[:, None]
        block = last + np.arange(1-length, 1, dtype='i')
        missing = (block < 0) | (cid[last] != cid[block.clip(min=0)])
        block = block + missing.sum(1, keepdims=True)
        self.infer = gpu(np.where(block > last, -1, block), torch.long)
