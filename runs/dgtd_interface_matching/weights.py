"""Single-interface calculations for positive diagonal boundary masses, normalized Yee units.

Run from the repository root with PYTHONPATH=. and a single BLAS thread.
The old cache is used only for the *unmodified* Whitney DG radiation map.
"""
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
MODES=REPO/'runs/dgtd_filter_math/modes'
ANALYSIS=REPO/'testing/dgtd/planar_interface'
sys.path.insert(0,str(ANALYSIS))
from planar import T, I, poles, reflect, port, incident, time_config, gram

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def verify():
    manifest=json.loads((MODES/'manifest.json').read_text())
    assert manifest['status']=='complete' and set(manifest['jobs'])==set(manifest['completed'])
    assert manifest['revision']=='098368f641a407b549dac0f702ec5a8c7dba22d7'
    for name in ('planar.py','bloch.py','reference.py','audit_modes.py'):
        path=(REPO/'gprMax/dgtd' if name=='reference.py' else ANALYSIS)/name
        assert sha(path)==manifest['sources'][name], name
    for key,data in manifest['completed'].items():
        assert sha(MODES/(key+'.npz'))==data['sha256']
    parent=REPO/'runs/dgtd_planar_interface/scattering'
    ref=json.loads((parent/'manifest.json').read_text())
    assert ref['status']=='complete' and set(ref['jobs'])==set(ref['completed'])
    assert ref['revision']==manifest['revision'] and sha(parent/'coefficients.csv')==ref['sha256']
    coeff=pd.read_csv(parent/'coefficients.csv').query("filter=='plain'")
    assert np.isfinite(coeff.select_dtypes('number')).all().all() and coeff.power.between(0,1.000001).all()
    return coeff

class Cases:
    def __init__(self,p=3,path=MODES):
        self.p=p
        self.M, self.alpha0, self.bound0=time_config(p,4,0.)
        self.g0=gram(p,4,0)[1,1]
        self.gpi=gram(p,4,np.pi)[1,1]
        data=[]
        for f in sorted(path.glob(f'P{p}_N*.npz')):
            if 'same_k' in f.name: continue
            with np.load(f) as a:
                assert a['M']==self.M and a['p']==p and a['r']==4
                np.testing.assert_allclose(incident(a['N'],a['theta']),[a['w'],a['Om'],a['x'],a['k']])
                data.append((float(a['N']),float(a['theta']),a['w']+1j*a['eta'],a['Om'],
                             a['x'],a['k'],a['Y'][0,:self.M],a['L'][0]))
        self.N,self.theta,self.w,self.O,self.x,self.k,self.G,self.L=map(np.stack,zip(*data))
        self.y2=4*np.sin(self.k/2)**2
        self.s2=np.sin(self.w*T/2)**2
        self.mu,self.wt=map(np.stack,zip(*(poles(w,self.M) for w in self.w)))
        self.lam=self.mu**2
        self.G1=1j*self.mu[:,:,None,None]*self.G
        self.elam=self.lam[:,:,None,None]*I
        self.PTM=np.diag([1.,0.])
        self.PTE=I-self.PTM
        self.X=2*np.sin(self.x/2)
        self.H=np.stack([self.O/self.X,self.X/self.O],axis=1)
        self.exp=np.exp(.5j*self.x[:,None,None])
        self.Hscale=np.sqrt(self.H[:,:,None]/self.H[:,None,:])
        self.eH=self.H[:,None,:]*I
        self.ve=self.O[:,None,None]
        self.vy=self.y2[:,None,None]

    def config(self,c,m,r,b):
        # E_t mass c, H_t mass m. r and b multiply the transverse stiffness
        # of H_normal at the face and E_normal in the last cell, respectively.
        assert min(c,m,r,b)>0
        g=self.g0
        # Planar shared-E absolute row sum including four cross-component entries.
        vmax=max(g,self.gpi+4*r)
        bound=(1/m+vmax+4*r)/c
        u=np.clip(4*(bound*T**2/np.pi**2-1),0.,1.)
        alpha=u*u*(3-2*u)*min((T/(2*np.pi))**2,1/bound)
        assert np.sqrt(bound)*T<.75*self.M
        return bound,alpha

    def transfer(self,z,alpha=None):
        c,m,r,b=z[:4]
        bound,auto=self.config(*z[:4])
        if alpha is None: alpha=auto
        d=(I/m+self.vy*r*self.PTE)/c
        j=1/(c*m)
        A=self.elam-d[:,None]+self.G1/c
        den=A[:,:,0,0]*A[:,:,1,1]-A[:,:,0,1]*A[:,:,1,0]
        inv=A[:,:,::-1,::-1].swapaxes(-1,-2)*np.array([[1.,-1.],[-1.,1.]])/den[:,:,None,None]
        V=j*self.s2[:,None,None]*(-2*alpha*I+alpha**2*(d+self.L/c))
        W=self.wt*(1-alpha*self.lam)**2
        U=j*np.einsum('nk,nkab->nab',W,inv)
        Z=-j*alpha**2*(self.wt*self.lam).sum(1)[:,None,None]*I
        D=(I+V+U+Z)/m
        return D

    def response(self,z,alpha=None):
        c,m,r,b=z[:4]
        D=self.transfer(z,alpha)
        B=I-b*self.vy/(self.ve**2)*(D@self.PTM)
        F=B@self.eH
        if len(z)>4:
            # Transfer through each extra slow pair toward the left.
            assert (len(z)-4)%4==0
            u=1j/self.ve*np.linalg.solve(B,D)
            for c1,m1,r1,b1 in np.reshape(z[4:],(-1,4)):
                assert min(c1,m1,r1,b1)>0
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
        for c1,m1,r1,b1 in np.reshape(z[4:],(-1,4))[::-1]:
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

    def report(self,z,model='baseline'):
        bound,alpha=self.config(*z[:4])
        R=self.response(z)
        assert np.isfinite(R).all() and np.max(np.linalg.svd(R,compute_uv=False))<=1.000001
        F,P,resid=self.transmission(z)
        rows=[]
        for i,(N,theta) in enumerate(zip(self.N,self.theta)):
            for j,pol in enumerate(['TM','TE']):
                a,x=R[i,j,j],R[i,1-j,j]
                rows.append(dict(p=self.p,r=4,steps=self.M,N=int(N),theta=theta,pol=pol,
                        model=model,C=z[0],M_H=z[1],r_H=z[2],b_E=z[3],alpha=alpha,bound=bound,
                        re=a.real,im=a.imag,mag=abs(a),dB=20*np.log10(abs(a)),cross_mag=abs(x),
                        power=abs(a)**2+abs(x)**2,k=self.k[i],x=self.x[i],
                        drive0_re=F[i,j,j].real,drive0_im=F[i,j,j].imag,
                        drive0_phase=np.angle(F[i,j,j],deg=True),P0=P[i,0,j],
                        P_other=P[i,1:,j].sum(),balance_error=resid[i,j],
                        slow_rows=json.dumps(list(map(float,z[4:])))))
        return pd.DataFrame(rows)

    def check(self,coeff):
        z=DEFAULT
        np.testing.assert_allclose(self.config(*z),[self.bound0,self.alpha0],rtol=3e-14)
        DD=self.transfer(z)
        RR=self.response(z)
        np.testing.assert_allclose(RR,self.response(z+(1.,1.,1.,1.)*2),atol=3.e-14,rtol=0)
        for i,(w,k,x,O) in enumerate(zip(self.w,self.k,self.x,self.O)):
            d=port(w,self.M,self.alpha0,k,self.G[i],self.L[i])
            np.testing.assert_allclose(DD[i],d,atol=2.e-13,rtol=0)
            np.testing.assert_allclose(RR[i],reflect(O,x,k,d),atol=2.e-13,rtol=0)
        ref=coeff[(coeff.p==self.p)&(coeff.r==4)]
        a=self.report(z)
        b=a.merge(ref,on=['N','theta','pol'],suffixes=('','_ref'),validate='one_to_one')
        if self.p==3 and set(self.N)=={6,8,10}:
            assert len(b)==len(a)==96
        for k in ['re','im','cross_mag','power']:
            np.testing.assert_allclose(b[k],b[k+'_ref'],atol=2.e-10,rtol=0)
        return (b.dB-b.dB_ref).abs().max()

DEFAULT=(.5,1.,.5,1.)

def compensated(cases,a=0.,d=None):
    h=T/cases.M
    alpha=cases.alpha0
    for i in range(12):
        A2=T**2/6+h**2/12+2*alpha
        B2=5*T**2/24+h**2/24+2*alpha
        da=(a-1/16-B2/2)/(1+a) if d is None else d
        m=1+a
        z=(.5+da+A2/m,m,.5+da,m,1-da,1-a,1-da,1-a)
        _,alpha=cases.config(*z[:4])
    return z

def theory(cases):
    h=T/cases.M
    a=cases.alpha0
    for i in range(10):
        A2=T**2/6+h**2/12+2*a
        B2=5*T**2/24+h**2/24+2*a
        m=.5+np.sqrt(1/8-B2)
        z=(m-.5+A2/m,m,m-.5,m)
        _,a=cases.config(*z)
    return z

if __name__=='__main__':
    c=Cases()
    ref=verify()
    print(c.check(ref))
    z=theory(c)
    for name,x in [('base',DEFAULT),('theory',z)]:
        print(name,x,c.config(*x))
        print(c.report(x).query("theta in [0, 30, 45, 60, 70, 75]").pivot(index='theta',columns=['N','pol'],values='dB').round(2))
