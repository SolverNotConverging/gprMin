"""Small, reciprocal transition on an otherwise uniform Yee half-space."""
from weights import *
from scipy.optimize import least_squares

def slow_check(z):
    # At q^2=8 the unmodified tail of 12I-C*C (or 12I-CC*) has diagonal
    # 2 and unit off-diagonals.  Eliminate it exactly at the band edge.
    # The remaining test uses the congruence by sqrt(M) or sqrt(C).
    c,m,r,b=np.reshape(list(z)+[1.]*4,(-1,4)).T
    hdiag=12*m-8*b-np.r_[1/c[1:],1]-np.r_[0.,1/c[1:]]
    hdiag[-1]-=1
    ediag=12*c[1:]-8*r[1:]-1/m[1:]-1/m[:-1]
    ediag[-1]-=1
    def check(diag,off):
        return np.linalg.eigvalsh(np.diag(diag)+np.diag(off,1)+np.diag(off,-1))[0]
    return np.array([check(hdiag,1/c[1:]),check(ediag,1/m[1:-1])])

def make(s,x,dual=True,extra=True):
    # m from H_t, C from E_t. Sum rules include the leading time response.
    d=4 if dual else 2
    data=x.reshape(-1,d)
    ds=np.vstack([data,-data.sum(0)])
    c,m=ds[:,0].copy()+1,ds[:,1].copy()+1
    c[0]-=.5
    r,b=c.copy(),m.copy()
    if dual:
        r+=ds[:,2]
        b+=ds[:,3]
    rest=c[0]
    if extra and r[0]>0 and b[0]>0 and m[0]>0 and c[0]>0:
        for _ in range(8):
            _,alpha=s.config(c[0],m[0],r[0],b[0])
            c[0]=rest+(T**2/6+(T/s.M)**2/12+2*alpha)/m[0]
    return np.stack([c,m,r,b],axis=1).ravel()

def fit(s,n,dual,extra,top=65,fold=0):
    # Hold out the entire N=8 frequency, 5 degree offsets, N6/N10 70 and 75.
    train=(s.N!=8)&(s.theta%10==fold)&(s.theta<=top)
    base=s.response(DEFAULT)[train]
    ref=np.sqrt(np.sum(abs(base)**2,axis=1))
    def res(x):
        z=make(s,x,dual,extra)
        minz=z.min()
        if minz<.05:
            return np.full(nres, 5+10*(.05-minz))
        stab=slow_check(z)
        R=s.response(z)[train]
        loss=np.sum(abs(R)**2,axis=1)/ref**2
        return np.r_[np.sqrt(loss).ravel(),np.maximum(0,loss-.8).ravel()*2,
                     np.minimum(stab-.015,0)*60, .5*x]
    guess=np.zeros((n-1)*(4 if dual else 2))
    nres=len(res(guess))
    sol=least_squares(res,guess,bounds=(-.33,.33),xtol=2e-7,ftol=2e-7,max_nfev=50)
    z=make(s,sol.x,dual,extra)
    return z,sol

if __name__=='__main__':
    s=Cases()
    print('control spectral margins',slow_check(DEFAULT),slow_check(theory(s)))
    rows=[]
    for n,dual,extra in [(2,False,True),(2,True,True),(3,False,True),(3,True,True),(3,True,False)]:
        z,sol=fit(s,n,dual,extra)
        d=s.report(z)
        print(n,dual,extra,'steps', sol.nfev, 'cost',round(sol.cost,5),np.round(z,5),'min',slow_check(z))
        print(d.query('N==6 and theta in [0,30,45,60,70]').dB.to_numpy().round(2),'max phase',round(d[d.theta<=70].drive0_phase.abs().max(),3),'P_alias',round(d[d.theta<=70].P_other.max(),4))
        rows.append(dict(n=n,dual=dual,extra=extra,z=list(z),x=list(sol.x)))
    (ROOT/'fits.json').write_text(json.dumps(rows,indent=2))
