"""Report both polarizations, sidebands, phase and validation controls at full Courant."""
from shell import *
from azimuth import AzimuthSet

def verify_new(folder):
    m=json.loads((folder/'manifest.json').read_text())
    assert m['status']=='complete' and set(m['completed'])==set(m['jobs'])
    assert all(sha(REPO/f)==h for f,h in m['sources'].items())
    assert all(sha(folder/(f+'.npz'))==h for f,h in m['completed'].items())
    assert json.loads((ROOT/'fits.json').read_text())[3]==m['model']
    return m['model']['z']

def evaluate(s,name,z):
    sets=[]
    variants=[('Whitney',DEFAULT),('One row',theory(s)),('Three rows',z)]
    for label,weights in variants:
        assert (slow_check(weights)>0).all()
        d=s.report(weights,label)
        if 'phi' not in d.columns:
            d['phi']=0.
            d['ky']=d.k
            d['kz']=0.
        d['set']=name
        d['fit_sample']=(name=='original')&(d.theta<=60)&(d.theta%10==0)&(d.N!=8)
        d['total_dB']=10*np.log10(d.power)
        d['k_tangent']=np.hypot(d.ky,d.kz)
        d['principal_propagates']=d.k_tangent<2*np.pi/d.N
        assert d.principal_propagates.all()
        assert np.isfinite(d.select_dtypes('number')).all().all()
        assert d.power.between(0,1+1e-6).all() and d.P0.between(0,1+1e-6).all()
        assert d.P_other.between(-1e-6,1+1e-6).all()
        assert np.all(abs(d.P0+d.P_other+d.power-1)<2.e-6)
        np.testing.assert_allclose(d.power,d.mag**2+d.cross_mag**2,rtol=3e-15)
        if not sets: base=d
        d['gain_dB']=base.dB-d.dB
        d['gain_total_dB']=base.total_dB-d.total_dB
        d['P0_gain_pp']=100*(d.P0-base.P0)
        sets.append(d)
    return pd.concat(sets,ignore_index=True)

def summarize(a):
    return pd.Series(dict(count=len(a),improved=(a.gain_dB>0).sum(),
                          improved_total=(a.gain_total_dB>0).sum(),
                          min_gain=a.gain_dB.min(),median_gain=a.gain_dB.median(),
                          min_total_gain=a.gain_total_dB.min(),median_total_gain=a.gain_total_dB.median(),
                          mean_power=a.power.mean(),max_power=a.power.max(),
                          max_cross=a.cross_mag.max(),worst_P0_change_pp=a.P0_gain_pp.min(),
                          principal_better=(a.P0_gain_pp>0).sum(),
                          max_sideband=a.P_other.max(),phase=a.drive0_phase.abs().max(),
                          max_balance_error=a.balance_error.abs().max()))

if __name__=='__main__':
    ref=verify()
    new=ROOT/'holdout'
    az=ROOT/'azimuth'
    z=verify_new(new)
    assert z==verify_new(az)
    s=Cases()
    print('Unchanged reference (max dB error)',s.check(ref))
    print('Schur margins',slow_check(z))
    parts=[evaluate(s,'original',z),evaluate(Cases(3,new),'new P3',z),
           evaluate(Cases(4,new),'new P4',z),evaluate(AzimuthSet(az),'azimuth',z)]
    d=pd.concat(parts,ignore_index=True)
    d.to_csv(ROOT/'reflection.csv',index=False)
    # Independent re-solves of the old primary-plane points.
    common=['N','theta','pol','model']
    old=parts[0]
    for newdata in (parts[1].query('N==6'),parts[-1].query('phi==0')):
        both=newdata.merge(old,on=common,suffixes=('','_base'),validate='one_to_one')
        assert len(both)==len(newdata)
        print('Repeat (max dB error)',(both.dB-both.dB_base).abs().max())
    summaries=[]
    for group,pts in [('N6-10, original',parts[0]),('fit',old[old.fit_sample]),
                      ('original outside fit',old[~old.fit_sample]),
                      ('N7 and N9',parts[1].query('N!=6')),('N6, P4',parts[2]),
                      ('azimuth 22.5',parts[-1].query('phi==22.5')),
                      ('azimuth 45',parts[-1].query('phi==45'))]:
        for label,q in pts.groupby('model'):
            summaries.append(dict(group=group,model=label,**summarize(q)))
    stats=pd.DataFrame(summaries)
    stats.to_csv(ROOT/'summary.csv',index=False)
    print(stats[stats.model=='Three rows'].iloc[:,:12].round(4).to_string(index=False))
    print(d.query('phi>0 and model=="Three rows"').nsmallest(5,'gain_total_dB')[['N','phi','pol','theta','dB','total_dB','gain_dB','gain_total_dB','P0_gain_pp']].round(3).to_string(index=False))
