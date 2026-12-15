"""Evaluate the same frozen three-row coefficients with both tangential phases nonzero."""
from weights import *
from oblique import admittance
from scipy.optimize import brentq
import os,time,platform,scipy,subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed

def plane(N,theta,phi):
    w=2*np.pi/N
    O=2*np.sin(w*T/2)/T
    a,b=np.deg2rad([theta,phi])
    u=np.array([np.cos(a),np.sin(a)*np.cos(b),np.sin(a)*np.sin(b)])
    k=brentq(lambda k:np.sum((2*np.sin(k*u/2))**2)-O**2,0,2,xtol=2.e-15)
    x,y,z=k*u
    q=np.linalg.norm(2*np.sin(np.array([y,z])/2))
    return w,O,x,2*np.arcsin(q/2),y,z

def calc(folder,p,N,theta,phi,eta):
    w,O,x,k,y,z=plane(N,theta,phi)
    M,alpha,_=time_config(p,4,0)
    mu,_=poles(w+1j*eta,M)
    G,L=admittance(p,4,y,z,mu)
    if phi==0:
        with np.load(MODES/f'P3_N{N}_{theta}.npz') as a:
            np.testing.assert_allclose(L,a['L'][0],atol=3.e-11,rtol=0)
            np.testing.assert_allclose(G,a['Y'][0,:M],atol=5.e-7,rtol=1.e-7)
    R=reflect(O,x,k,port(w+1j*eta,M,alpha,k,G,L))
    assert np.isfinite(G).all() and np.max(np.linalg.svd(R,compute_uv=False))<=1.000001
    path=folder/f'P{p}_N{N}_{theta}_{phi}.npz'
    np.savez_compressed(path,p=p,r=4,N=N,theta=theta,phi=phi,eta=eta,M=M,k=k,x=x,ky=y,kz=z,
                        w=w,Om=O,Y=G,L=L)
    return sha(path)

class AzimuthSet(Cases):
    def __init__(self,folder):
        self.p=3
        self.M,self.alpha0,self.bound0=time_config(3,4,0.)
        self.g0=gram(3,4,0)[1,1]
        self.gpi=gram(3,4,np.pi)[1,1]
        data=[]
        for f in sorted(folder.glob("P3_N*.npz")):
            with np.load(f) as a:
                p=plane(float(a['N']),float(a['theta']),float(a['phi']))
                np.testing.assert_allclose(p,[a['w'],a['Om'],a['x'],a['k'],a['ky'],a['kz']])
                data.append((float(a['N']),float(a['theta']),a['w']+1j*a['eta'],a['Om'],
                             a['x'],a['k'],a['Y'],a['L'],a['phi'],a['ky'],a['kz']))
        self.N,self.theta,self.w,self.O,self.x,self.k,self.G,self.L,self.phi,self.ky,self.kz=map(np.stack,zip(*data))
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
    def report(self,z,model='baseline'):
        d=super().report(z,model)
        d['phi']=self.phi.repeat(2)
        d['ky']=self.ky.repeat(2)
        d['kz']=self.kz.repeat(2)
        return d

if __name__=='__main__':
    dest=ROOT/(sys.argv[1] if len(sys.argv)>1 else 'azimuth')
    dest.mkdir()
    cases=[(3,N,a,az,1.e-8) for N in (6,8,10) for a in (30,45,55,60,65,70,75) for az in (22.5,45)]
    cases=[(3,6,45,0,1.e-8),(3,6,70,0,1.e-8)]+cases
    jobs={f'P{p}_N{N}_{a}_{az}':(p,N,a,az,eta) for p,N,a,az,eta in cases}
    files=[ANALYSIS/'planar.py',ANALYSIS/'bloch.py',REPO/'gprMax/dgtd/reference.py',
           REPO/'gprMax/dgtd/coupling.py',ROOT/'azimuth.py',ROOT/'oblique.py',ROOT/'weights.py',ROOT/'shell.py',ROOT/'fits.json']
    m=dict(status='running',jobs=jobs,completed={},pid=os.getpid(),start=time.time(),
           revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
           sources={str(f.relative_to(REPO)):sha(f) for f in files},
           model=json.loads((ROOT/'fits.json').read_text())[3],argv=sys.argv,
           python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)
    def save():
        path=dest/'progress.tmp'
        path.write_text(json.dumps(m,indent=1))
        path.replace(dest/'manifest.json')
    save()
    print(m['pid'],len(jobs),'cases',flush=True)
    try:
        with ProcessPoolExecutor(5) as pool:
            tasks={pool.submit(calc,dest,*j):k for k,j in jobs.items()}
            for task in as_completed(tasks):
                key=tasks[task]
                m['completed'][key]=task.result()
                save()
                print(key,round(time.time()-m['start'],1),flush=True)
        m['status']='complete'
    except Exception as ex:
        m.update(status='failed',error=str(ex))
        raise
    finally:
        m['end']=time.time()
        save()
