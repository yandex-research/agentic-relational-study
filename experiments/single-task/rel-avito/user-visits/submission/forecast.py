"""Model recipes and score combination. Inference is for the UserInfo table."""
import time
import numpy as np
import torch
from scipy.special import expit

from events import DAY
from neural import Recipe, train
from coldstart import browser_log_odds
from context import off
from panel import CHANGE


# Ensemble models using different summaries of the history. Each predicts
# all the heads, so we can use both observed and simulated outcomes.
def recipes():
    return [
        (.13, Recipe(calendar=True, lag=1., seeds=7)),
        (.09, Recipe(columns='full', lag=.6, recent=1.6, seeds=6)),
        (.21, Recipe(sequence='mean', width=128, input_drop=.17, dropout=.35, lag=1., seeds=8)),
        (.19, Recipe(sequence='gru', calendar=True, width=128, input_drop=.15, dropout=.35,
                     n_session=32, lag=1., seeds=6)),
        (.22, Recipe(columns='small', sequence='gru', calendar=True, width=128, input_drop=.15,
                     dropout=.35, n_session=32, lag=.8, seeds=7)),
        (.16, Recipe(columns='small', sequence='gru', calendar=True, width=128, input_drop=.25,
                     dropout=.42, n_session=16, lag=1., recent=2., start=1, epochs=10, seeds=6)),
    ]


def combine_heads(pred):
    return .18*pred['obs']+.08*pred[0]+.34*pred[2]+.40*pred[4]


def calibrate(x, warm, browser, freeze, h):
    """Place the two models on a common scale. Constants are chosen from
    historical temporal splits, not tuned to a distribution of input queries.
    """
    # The last two observed days have many new visitors and more short
    # trajectories. Interpolate between regimes for windows crossing May 12.
    late = np.clip((freeze+h-CHANGE)/h, 0., 1.)
    share = 2*late/(1+late)
    center = (1-share)*1.80 + share*(1.29+.11*np.log2(h))
    cold_base = (1-share)*1.77 + share*(1.21+.08*np.log2(h))
    # Weak priors for region-specific browsing intensity and sessions which
    # don't lead to visits. Align weekday/weekend users with the horizon.
    geo = .30*x.region_pace.values+.11*x.city_pace.values
    penalty = .03*(x.logins.values>0)+.014*x.m_zero.values.clip(max=4)
    holiday = np.mean([off(freeze+j) for j in range(h)])
    adjust = .27*(holiday-.55)*(x.d_foff.values-.45)
    adjust += geo-penalty+.017
    adjust -= .055*late*(x.m_fsearch.values-.45)
    if freeze>CHANGE:
        recent = x.w2_s.values if freeze-CHANGE>=2 else x.w1_s.values
        adjust += .04*(recent/(recent+3.)-.18)
    z = cold_base+1.10*(warm+adjust-center)
    # A small minority have only a search history. Those with old searches
    # but no visits tend to have shallower visits than entirely new users.
    first_search = x.fs.values
    prior = .5*browser+.5*x.agent_prior.values
    prior -= (x.s.values>0)*np.where(first_search>3*DAY,.50,.28)
    z = np.where(x.v.values>0,z,cold_base+prior)
    return expit(z)


def forecast(panel, seed):
    browser = browser_log_odds(panel.users,panel.cold,panel.freeze)
    warm = np.zeros(len(panel.users))
    for i,(weight,recipe) in enumerate(recipes()):
        torch.cuda.empty_cache()
        start = time.time()
        print('Model',i+1,recipe,flush=True)
        logits = train(panel,recipe,seed+100*i)
        warm += weight*combine_heads(logits)
        print('Training and inference took %.1f seconds'%(time.time()-start),flush=True)
    return calibrate(panel.score,warm,browser,panel.freeze,panel.horizon)
