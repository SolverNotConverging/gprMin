"""Leading-order normal-incidence compensation when the host clock changes."""
import transferability as tf
from transferability import *
import hashlib

def beta2(t,M,a):
    return 5*t*t/24+(t/M)**2/24+2*a

def clocked(mesh,candidate):
    tau=tf.T
    ref=np.array(candidate['coeff'])
    mesh.scale=candidate['scale']
    x=np.array(candidate['x'])
    # Full-Courant P3/r4 anchor uses the same 1/16 multiplier as the candidate.
    cref=ref[0]-x[0]-.5
    Tref=1/np.sqrt(3)
    aref=(cref*ref[1]-Tref**2/6-(Tref/120)**2/12)/2
    B0=beta2(Tref,120,aref)
    a=mesh.config(*ref[:4])[1]
    z=ref.copy()
    for _ in range(12):
        dc=(B0-beta2(tau,mesh.M,a))/(2*ref[1])
        z[0]=.5+x[0]+(tau**2/6+(tau/mesh.M)**2/12+2*a)/ref[1]+dc
        z[4]=ref[4]-dc
        a=mesh.config(*z[:4])[1]
    return z

def report_clock(dest,groups):
    m=json.loads((dest/'manifest.json').read_text())
    assert m['status']=='complete' and set(m['jobs'])==set(m['completed'])
    assert all(sha(REPO/f)==h for f,h in m['sources'].items())
    assert all(sha(dest/(f+'.npz'))==h for f,h in m['completed'].items())
    candidate=m['model']
    records=[]
    for p,r,cf in groups:
        mesh=Adjusted(Mesh(dest,p,r,cf))
        base=mesh.details(DEFAULT,'Whitney')
        mesh.scale=candidate['scale']
        for label,z in [('Fixed',np.array(candidate['coeff'])),('Clock rule',clocked(mesh,candidate))]:
            if p==3 and r==4 and cf==1.:
                np.testing.assert_allclose(z,candidate['coeff'],atol=2.e-14,rtol=0)
            assert np.all(slow_check(z)>0)
            d=mesh.details(z,label)
            d['N']=mesh.N.repeat(2)
            d['r']=r
            d['courant']=cf
            d['reference_dB']=base.total_dB
            d['gain_total_dB']=base.total_dB-d.total_dB
            d['P0_gain_pp']=100*(d.P0-base.P0)
            assert (d.P0.between(0,1.000001)&d.P_other.between(-1.e-6,1.000001)).all()
            assert np.all(abs(d.P0+d.P_other+d.power-1)<1.e-6)
            records.append(d)
            print(p,r,cf,label,len(d),int((d.gain_total_dB>0).sum()),'min, median:',round(d.gain_total_dB.min(),4),round(d.gain_total_dB.median(),3),'P0 better',int((d.P0_gain_pp>0).sum()),'worst',round(d.P0_gain_pp.min(),4),flush=True)
    result=pd.concat(records,ignore_index=True)
    result.to_csv(dest/'clock_rule.csv',index=False)

if __name__=='__main__':
    report_clock(ROOT/'transfer',[(3,4,.5)])
