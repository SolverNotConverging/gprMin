"""Multi-angle design. Fit only N=6 and 10 on two azimuths."""
from shell import *
from azimuth import AzimuthSet
from evaluate import verify_new, summarize

class Adjusted(Cases):
    def __init__(self,s,scale=1.,gamma=0.):
        self.__dict__.update(s.__dict__)
        self.scale=scale
        if not hasattr(self,'ky'):
            self.ky=self.k
            self.kz=np.zeros_like(self.k)
            self.phi=np.zeros_like(self.k)
        self.shape=((np.sin(self.ky)*np.sin(self.kz))**2)[:,None,None]
        self.pert=gamma*self.shape
    def config(self,*v):
        bound,alpha=super().config(*v)
        assert 0<=self.scale<=1
        return bound,alpha*self.scale

    def response(self,z,alpha=None):
        c,m,r,b=z[:4]
        D=self.transfer(z,alpha)
        B=I-b*self.vy/(self.ve**2)*(D@self.PTM)
        F=B@self.eH
        if len(z)>4:
            # Transfer through each extra slow pair toward the left.
            assert (len(z)-4)%4==0
            u=1j/self.ve*np.linalg.solve(B,D)
            for j,(c1,m1,r1,b1) in enumerate(np.reshape(z[4:],(-1,4)),start=1):
                assert min(c1,m1,r1,b1)>0
                if j==1: b1=b1-self.pert
                Y=u-1j*(self.ve*c1*I-r1*self.vy/self.ve*self.PTE)
                Z=1j*(self.ve*m1*I-b1*self.vy/self.ve*self.PTM)
                u=Y@np.linalg.inv(I-Z@Y)
            left=self.eH/self.exp-u/self.exp**2
            right=-self.eH*self.exp-u*self.exp**2
            return np.linalg.solve(right,-left)*self.Hscale/self.exp**(len(z)-4)
        a= F/self.exp-1j/self.ve*D/self.exp**2
        o=-F*self.exp-1j/self.ve*D*self.exp**2
        return np.linalg.solve(o,-a)*self.Hscale

    def transmission(self,z):
        """Effective radiating trace before the Whitney projection, in field units.
        Return the complex principal amplitude and fractional powers by fast harmonic.
        """
        c,m,r,b=z[:4]
        _,alpha=self.config(*z[:4])
        R=self.response(z)
        bfield=R/self.Hscale
        n=(len(z)-4)//4
        phase=self.exp**(2*n+1)
        v=self.eH@(I/phase-bfield*phase)
        e=I/(phase*self.exp)+bfield*(phase*self.exp)
        for j,(c1,m1,r1,b1) in reversed(list(enumerate(np.reshape(z[4:],(-1,4)),start=1))):
            if j==1: b1=b1-self.pert
            e=e+1j*(self.ve*m1*I-b1*self.vy/self.ve*self.PTM)@v
            v=v+1j*(self.ve*c1*I-r1*self.vy/self.ve*self.PTE)@e
        w=e-1j*b*self.vy/self.ve*self.PTM@v
        np.testing.assert_allclose(v,1j/self.ve*self.transfer(z)@w,atol=5e-12,rtol=1e-12)
        d=(I/m+self.vy*r*self.PTE)/c
        Z=self.elam-d[:,None]+self.G1/c
        phi=(self.w[:,None]*T+2*np.pi*np.arange(self.M))/self.M
        ct=np.cos(self.w.real*T/2)
        factor=-ct[:,None]*(1-alpha*self.lam)/(c*m)
        F=factor[:,:,None,None]*np.linalg.solve(Z,w[:,None])
        target=self.H*np.cos(self.x[:,None]/2)
        P=np.sum((F.conj()*(self.G@F)).real,axis=2)
        P*=np.cos(phi.real[:,:,None]/2)/ct[:,None,None]/target[:,None]
        resid=1-np.sum(abs(R)**2,axis=1)-P.sum(1)
        assert np.max(abs(resid))<1.e-5 and np.min(P)>-2.e-7,(abs(resid).max(),P.min())
        return F[:,0],P,resid

    def details(self,z,label,gamma=0.):
        if gamma: assert 0<=gamma<z[7]
        self.pert=gamma*self.shape
        d=super().report(z,label)
        d['phi']=self.phi.repeat(2)
        d['ky']=self.ky.repeat(2)
        d['kz']=self.kz.repeat(2)
        d['total_dB']=10*np.log10(d.power)
        d['alpha_scale']=self.scale
        d['gamma']=gamma
        return d

def trainset():
    cases=[Cases(),AzimuthSet(ROOT/'azimuth')]
    masks=[(s.N!=8)&(s.theta<=70)&(s.theta%10==0) if i==0 else
           (s.N!=8)&(s.phi==45)&(s.theta<=70) for i,s in enumerate(cases)]
    t=Adjusted(cases[0])
    both=[Adjusted(s) for s in cases]
    for key,v in vars(t).items():
        if isinstance(v,np.ndarray) and v.ndim>=1 and v.shape[0]==len(masks[0]):
            setattr(t,key,np.concatenate([getattr(s,key)[j] for s,j in zip(both,masks)]))
    assert len(t.N)==28
    return t

def design(s,x0,allow,scale):
    s.scale=1.
    s.pert=0*s.shape
    base=s.response(DEFAULT)
    norm=np.sum(abs(base)**2,axis=1)
    s.scale=scale
    def loss(x):
        z=make(s,x[:8],True,True)
        gamma=x[-1] if allow else 0.
        s.pert=gamma*s.shape
        if z.min()<.05 or z[7]-gamma<.1:return np.full(ns,1e3)
        R=s.response(z)
        rel=np.sum(abs(R)**2,axis=1)/norm
        return np.r_[np.sqrt(rel).ravel(),5*np.maximum(rel-.65,0).ravel(),
                     np.minimum(0,slow_check(z)-.025)*80, x*.5]
    guess=np.r_[x0,.15] if allow else np.array(x0)
    lo,hi=-.33*np.ones_like(guess),.33*np.ones_like(guess)
    if allow:lo[-1],hi[-1]=0,.42
    ns=len(loss(guess))
    res=least_squares(loss,guess,bounds=(lo,hi),max_nfev=100,xtol=1.e-7,ftol=1.e-7)
    z=make(s,res.x[:8],True,True)
    return dict(scale=scale,adjust=allow,coeff=list(z),x=list(res.x[:8]),gamma=float(res.x[-1]) if allow else 0.,
                cost=res.cost,nfev=res.nfev,success=bool(res.success))

if __name__=='__main__':
    s=trainset()
    x=json.loads((ROOT/'fits.json').read_text())[3]['x']
    variants={}
    for scale in [1.,1/16]:
        for allow in [False,True]:
            label=('current' if scale==1. else 'smaller')+('_mixed' if allow else '_diagonal')
            result=design(s,x,allow,scale)
            print(label,'cost,steps',round(result['cost'],4),result['nfev'],'gamma',round(result['gamma'],5),'margins',slow_check(result['coeff']))
            print('coeff',np.round(result['coeff'],5))
            variants[label]=result
    (ROOT/'joint.json').write_text(json.dumps(variants,indent=1))
