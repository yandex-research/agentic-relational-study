"""Long-range racing forecast. No updating from later windows or other drivers in a window."""
from common import *
D=Data('f1')

# Subjective preseason priors, on a 20-car pace scale. Positive adjustment =
# relatively better on Saturday than on Sunday. The two sets of priors refer
# respectively to information available at the ends of 2004 and 2009, e.g.
# transfers already announced, team resources, GP2 and teammate comparisons.
# New faces and drivers without a prior shrink to a lower midfield prior.
PRIORS={
    2005:{
        'michael_schumacher':(2.4,0), 'barrichello':(4.5,.1),
        'raikkonen':(3.8,.4),'montoya':(5.1,.4),
        'alonso':(4.2,-.1),'fisichella':(6.7,-.3),
        'button':(5.1,0),'sato':(8.7,.3),
        'webber':(7.7,1),'heidfeld':(8.6,-.6),'pizzonia':(11.,-.3),
        'ralf_schumacher':(8.9,.2),'trulli':(8.7,1.3),
        'massa':(9.8,.2),'villeneuve':(11,-.4),'coulthard':(10.3,-1),
        'klien':(12.7,0),'liuzzi':(12,0),'wurz':(10,-1), 'rosa':(11,-.3),
        'glock':(14,0),'monteiro':(16,0),'albers':(17,0),'karthikeyan':(16,0)
    },
    2010:{
        # Red Bull (strong finish to 2009, Newey, unchanged pairing)
        'vettel':(2.45,.65),'webber':(4.7,.7),
        # McLaren: last two WDCs, Hamilton's qualifying advantage
        'hamilton':(3.3,.65),'button':(5.3,-.6),
        # Ferrari: incoming twice champion & Massa returning from injury
        'alonso':(3.3,-.9),'massa':(6.5,.35),
        # Mercedes taking over Brawn; uncertainty around the comeback
        'rosberg':(6.6,.6),'michael_schumacher':(7.1,-.2),
        'kubica':(7,-.1),'barrichello':(9.8,0),'hulkenberg':(10.7,.2),
        'sutil':(10.8,.3),'liuzzi':(13.7,0),'kobayashi':(10.8,-.4),
        'buemi':(12.5,.2),'alguersuari':(13,-.1),
        # New teams (Cosworth engine, little development time)
        'glock':(17.2,-.1),'trulli':(16.6,.5),'kovalainen':(16.2,.3),
        'grassi':(18,0),'bruno_senna':(16,0),
        # Established drivers without secure seats, junior series prospects
        'raikkonen':(6,-.7),'heidfeld':(9,-.9),'grosjean':(11,.6),
        'rosa':(14,0),'klien':(15.7,0),'yamamoto':(17.8,0),'karthikeyan':(17.8,0),
        'fisichella':(11,0),'nakajima':(13.5,0),'davidson':(14,0),
        'di_resta':(11.5,0),'petrov':(12,0),'maldonado':(12,.6),
        'perez':(11.5,-.4),'ricciardo':(12,.6),'bottas':(12,.1)
    }
}

def reliability():
    # Shrunk log-odds correction relative to cars starting in a similar
    # grid band that season. Use six seasons, decaying the older ones.
    r=D.db('results',time='date')
    r=r[r.date.dt.year>=D.cut.year-6].copy()
    year=r.date.dt.year
    band=np.minimum((r.grid.mask(r.grid==0,20)-1)//4,4)
    observed=(r.statusId==1).astype(float)
    expected=observed.groupby([year,band]).transform('mean')
    weight=.78**(D.cut.year-1-year)
    resid=(weight*(observed-expected)).groupby(r.driverId).sum()
    info=(weight*expected*(1-expected)).groupby(r.driverId).sum()
    return resid/(info+5)

def position_adjustment(pos,field,ahead):
    # Position is the 60-day average of positionOrder, so a car which
    # retires still counts, usually near the back. A less reliable field
    # attenuates the pace advantage and raises the front runners' median.
    r=D.db('results',cols=['date','position'],time='date')
    years=D.cut.year-r.date.dt.year
    prior=years.between(1,5)
    failure=np.average(r.position.isna()[prior],weights=.64**years[prior])
    excess=max(failure-.22,0)
    shrink=excess+.035*np.clip(ahead,0,4)
    return pos+6.*excess+shrink*((field+1)/2-pos)


def forecasts(data):
    yr=D.cut.year
    names=data.driverRef
    ahead=(data.date.dt.year-yr).to_numpy()
    pace,qadj=np.array([PRIORS[yr].get(s,(14.35,0)) for s in names]).T
    # fade a little with forecasting horizon; long-term upside for young drivers
    age=(D.cut-data.dob).dt.days.to_numpy()/365.25
    trend=np.clip((age-28)/8,-1,1)*.32 + (9-pace)*.043
    pace=pace+np.minimum(ahead,4)*trend
    pace=np.where((age<28)&(pace>10),pace-.27*ahead,pace)
    # Estimate number of opportunities from a generic March-November F1
    # season with summer break. In particular a 30d window near either
    # boundary is more likely to contain only one GP.
    start=data.date.dt.dayofyear.to_numpy()
    end=start+30
    d0,d1=(66,300) if yr==2005 else (70,323)
    summer=(np.minimum(end,233)-np.maximum(start,214)).clip(0,19)
    active=(np.minimum(end,d1)-np.maximum(start,d0)).clip(0,30)
    # Calendar effects were noisy in backtesting; shrink halfway to two.
    nevents=1+.5*(active/13.6-.036*summer).clip(1.05,2.4)
    # Map pace to mean finishing position, qualifying top three, and lap
    # completion. statusId != 1 includes lapped cars, not just retirements.
    field=(21 if yr==2005 else 24)-.4*np.maximum(ahead-2,0)
    pos=np.interp(pace,[1.5,3.5,5,7,9,11,13,15,17,19],
                        [2.8,4.6,6.1,7.9,9.6,11.3,12.7,13.8,15.2,16.3])
    pos=pos*(field/20)**.84
    if yr==2010:pos+=np.interp(pace,[3,10,14,17,19],[-.3,0,.4,1.3,1.3])
    pos=position_adjustment(pos,field,ahead)
    ptop=expit((3.45-pace+qadj)/1.82)
    pfinish=expit((8.05+(yr==2010)*1.9-pace)/3.45).clip(.01,.89)
    # reliability improvements; development and accidents are more uncertain
    # at season start. A summer break can lower risk of a DNF in this task.
    historical=data.driverId.map(reliability()).fillna(0.).to_numpy()
    pfinish=expit(logit(pfinish-(start<90)*.023)+.4*historical)
    return {'driver-position':pos,'driver-dnf':1-np.maximum(pfinish,.005)**nevents,
            'driver-top3':1-(1-ptop)**nevents}

if __name__=='__main__':
    drivers=D.db('drivers').set_index('driverId')
    for task in ['driver-position','driver-dnf','driver-top3']:
        data=D.query(task).join(drivers,on='driverId')
        p=forecasts(data)[task]
        D.output(task,p,task=='driver-position')
