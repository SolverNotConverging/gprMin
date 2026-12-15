"""Evaluate competing fits with separate temporal power accounting."""
from joint import *

def run(s,name,options):
    s=Adjusted(s)
    data=[]
    for label,x in options.items():
        z=x['coeff']
        assert (slow_check(z)>0).all()
        s.scale=x['scale']
        q=s.details(z,label,x['gamma'])
        q['set']=name
        q['fit_sample']=(q.N.isin([6,10])) & (q.theta<=70) & (((name=='original')&(q.theta%10==0))|((name=='azimuth')&(q.phi==45)))
        if label=='Whitney': base=q
        q['gain_dB']=base.dB-q.dB
        q['gain_total_dB']=base.total_dB-q.total_dB
        q['P0_gain_pp']=100*(q.P0-base.P0)
        assert np.all(np.isfinite(q.select_dtypes('number')))
        assert q.power.between(0,1+1e-6).all() and q.P0.between(0,1+1e-6).all() and q.P_other.between(-1e-6,1+1e-6).all()
        assert np.all(abs(q.P0+q.P_other+q.power-1)<2.e-6)
        f,p,err=s.transmission(z)
        sub=p[:,1:].argmax(axis=1)+1
        q['largest_other_harmonic']=np.where(sub>s.M//2,sub-s.M,sub).ravel()
        q['largest_other_power']=p[:,1:].max(axis=1).ravel()
        data.append(q)
    return pd.concat(data,ignore_index=True)

def library():
    opts=json.loads((ROOT/'joint.json').read_text())
    z=verify_new(ROOT/'holdout')
    assert z==verify_new(ROOT/'azimuth')
    return {'Whitney':dict(scale=1.,gamma=0.,coeff=DEFAULT),
            'Clock only':dict(scale=1./16,gamma=0.,coeff=DEFAULT),
            'Axis only':dict(scale=1.,gamma=0.,coeff=z),
            'Axis with clock':dict(scale=1./16,gamma=0.,coeff=z),**opts}

def stats(d,groups):
    stats=[]
    for group,pts in groups:
        for label,q in pts.groupby('model'):
            stats.append(dict(group=group,model=label,**summarize(q)))
    return pd.DataFrame(stats)

if __name__=='__main__':
    verify()
    options=library()
    sets=[(Cases(),'original'),(Cases(3,ROOT/'holdout'),'new P3'),
          (Cases(4,ROOT/'holdout'),'new P4'),(AzimuthSet(ROOT/'azimuth'),'azimuth')]
    df=pd.concat([run(s,n,options) for s,n in sets],ignore_index=True)
    d=df[~(((df['set']=='azimuth')&(df.phi==0))|((df['set']=='new P3')&(df.N==6)))].copy()
    np.testing.assert_equal(len(d),234*len(options))
    assert np.all((d.ky**2+d.kz**2)<(2*np.pi/d.N)**2)
    d.to_csv(ROOT/'joint_reflection.csv',index=False)
    groups=[('all',d),('fitted',d[d.fit_sample]),('unfitted',d[~d.fit_sample]),
            ('original',d[d['set']=='original']),('N7 and N9',d[d['set']=='new P3']),
            ('P4',d[d.p==4]),('22.5 degrees',d[d.phi==22.5]),('45 degrees',d[d.phi==45])]
    a=stats(d,groups)
    a.to_csv(ROOT/'joint_summary.csv',index=False)
    print(a.query('group=="all" or (group!="all" and model=="smaller_diagonal")')[['group','model','count','improved_total','min_total_gain','median_total_gain','principal_better','worst_P0_change_pp','max_sideband','phase']].round(4).to_string(index=False))
    print(d.query('model=="smaller_diagonal"').nsmallest(5,'gain_total_dB')[['N','phi','pol','theta','total_dB','gain_total_dB','P0_gain_pp']].round(4).to_string(index=False))
