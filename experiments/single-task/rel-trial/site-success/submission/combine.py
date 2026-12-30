"""Calibrate the trial-level forecasts for the MAE decision rule."""
import pandas as pd
import numpy as np
from scipy.special import expit,logit


def hazard(report,primary,z):
    # Result availability and the probability that a report includes
    # an eligible primary analysis. Reports were somewhat underpredicted
    # under right truncation in the rolling evaluations.
    h=report*primary*1.10
    # Exceptional recruitment and followup speed during the pandemic.
    fast=z.covid.to_numpy()==1
    h[fast]=expit(logit(report[fast])+.95)*primary[fast]
    return np.clip(h,1e-7,.96)


def postprocess(p, raw):
    """Shrink noisy estimates using prior expectations of effect size.

    This is a fixed, domain-based tilt in log odds, strongest on confirmatory
    industry trials and mild for phase 2; scale selected on historical years.
    Both risk features contain phase/design effects, hence the *contrast*
    between the more specific and broader mechanism classifications.
    """
    b=p.b_score
    strong=p.e_strong
    general=(.53*b-.23*p.e_risk+.55*(strong-.5)-.12*p.b_unusual+.16*p.b_class_cv)
    onc=.34*b-.07+.13*p.e_approved
    delta=np.where(p.e_cancer>0,onc,general)
    dose_finding=.12*b+.15+.09*strong-.13*p.b_difficult
    tilt=np.select([p.p3ind==1,p.ind==0,p.p2==1,p.phase==4],
                   [delta,0,dose_finding,.7*delta+.11],default=.32*delta+.05)
    out=raw+1.15*tilt*np.where(p.nfac>=10,1,.5)
    # An emerging disease with little historical context. Use the late-2020
    # clinical distinction between vaccination / early passive immunization
    # and treatment of severe disease in hospital. Retain the model signal.
    if (p.b_covid>0).any():
        early_ab=(p.b_agent_neutral>0)&((p.b_advanced<1)|(p.b_early>0)|(p.b_prophylaxis>0))
        prior=np.select([p.b_vaccine>0,early_ab,(p.b_early>0)&(p.b_agent_antiviral>0)],
                        [1.32,.68,.08],default=-.93)
        prior=prior-.34*(p.number_of_arms>2)-.35*(p.phase<2.5)
        out=out.where(p.b_covid!=1, .52*out+.48*prior)
    return expit(out.fillna(raw))
