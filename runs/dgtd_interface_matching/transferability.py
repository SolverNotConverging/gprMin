"""Additional grid-aligned comparisons. Retain the frozen full-Courant weights."""
from joint import *
import os,platform,subprocess,time,scipy
from concurrent.futures import ProcessPoolExecutor,as_completed
from bloch import admittance
import weights,planar,joint,shell

def set_clock(cf):
    global T
    T=cf/np.sqrt(3)
    for package in (weights,planar,joint,shell):
        package.T=T

def calc(folder,p,r,cf,N,theta):
    set_clock(cf)
    w,O,x,k=incident(N,theta)
    M,a,bound=time_config(p,r,0.)
    mu,_=poles(w+1j*1.e-8,M)
    G,L=admittance(p,r,k,mu)
    assert np.isfinite(G).all()
    np.testing.assert_allclose(L,gram(p,r,k),atol=1e-10)
    U=port(w+1j*1.e-8,M,a,k,G,L)
    V=reflect(O,x,k,U)
    assert np.max(np.linalg.svd(V,compute_uv=False))<=1.000001
    dest=folder/f'P{p}_r{r}_c{cf}_N{N}_{theta}.npz'
    np.savez_compressed(dest,N=N,theta=theta,w=w,Om=O,k=k,x=x,Y=G,L=L,M=M,base=V)
    return sha(dest)

class Mesh(Cases):
    def __init__(self,folder,p,r,cf):
        set_clock(cf)
        self.p=p
        self.M,self.alpha0,self.bound0=time_config(p,r,0.)
        self.g0=gram(p,r,0.)[1,1]
        self.gpi=gram(p,r,np.pi)[1,1]
        data=[]
        for path in sorted(folder.glob(f'P{p}_r{r}_c{cf}_N*.npz')):
            with np.load(path) as f:
                assert f['M']==self.M
                data.append((f['N'],f['theta'],f['w']+1j*1.e-8,f['Om'],f['x'],f['k'],f['Y'],f['L'],f['base']))
        self.N,self.theta,self.w,self.O,self.x,self.k,self.G,self.L,ref=map(np.stack,zip(*data))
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
        np.testing.assert_allclose(self.response(DEFAULT),ref,atol=2.e-11,rtol=0)
        np.testing.assert_allclose(self.config(*DEFAULT),[self.bound0,self.alpha0],rtol=3.e-12,atol=1.e-13)

groups=[(2,4,1.),(3,3,1.),(3,5,1.),(3,4,.5)]
def report(dest):
    m=json.loads((dest/'manifest.json').read_text())
    assert m['status']=='complete' and set(m['jobs'])==set(m['completed'])
    assert all(sha(REPO/f)==h for f,h in m['sources'].items())
    assert all(sha(dest/(f+'.npz'))==h for f,h in m['completed'].items())
    rows=[]
    for p,r,cf in groups:
        t=Adjusted(Mesh(dest,p,r,cf))
        base=t.details(DEFAULT,'Whitney')
        candidate=m['model']
        z0=np.array(candidate['coeff'])
        t.scale=candidate['scale']
        z=make(t,np.array(candidate['x']),True,True)
        for label,params in [('Fixed',z0),('Recalculate C0',z)]:
            assert min(slow_check(params))>0
            d=t.details(params,label)
            d['r']=r
            d['courant']=cf
            d['reference_dB']=base.total_dB
            d['gain_total_dB']=base.total_dB-d.total_dB
            d['P0_gain_pp']=100*(d.P0-base.P0)
            assert (d.P0.between(0,1.000001)&d.P_other.between(-1.e-6,1.000001)).all()
            assert np.all(abs(d.P0+d.P_other+d.power-1)<1.e-6)
            rows.append(d)
            print(p,r,cf,label,len(d),int((d.gain_total_dB>0).sum()),'min, median:',round(d.gain_total_dB.min(),3),round(d.gain_total_dB.median(),3),'P0 better',int((d.P0_gain_pp>0).sum()),'worst',round(d.P0_gain_pp.min(),4),flush=True)
    pd.concat(rows,ignore_index=True).to_csv(dest/'results.csv',index=False)

if __name__=='__main__':
    dest=ROOT/'transfer'
    if '--report' in sys.argv:
        report(dest)
        sys.exit()
    dest.mkdir()
    jobs={f'P{p}_r{r}_c{cf}_N{N}_{theta}':(p,r,cf,N,theta) for p,r,cf in groups
          for N in [6,8,10] for theta in (0,30,45,60,70)}
    files=[ANALYSIS/'planar.py',ANALYSIS/'bloch.py',REPO/'gprMax/dgtd/reference.py',
           REPO/'gprMax/dgtd/coupling.py',ROOT/'transferability.py',ROOT/'weights.py',
           ROOT/'shell.py',ROOT/'joint.py',ROOT/'joint.json']
    m=dict(status='running',jobs=jobs,completed={},pid=os.getpid(),start=time.time(),
           revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
           sources={str(f.relative_to(REPO)):sha(f) for f in files},
           model=json.loads((ROOT/'joint.json').read_text())['smaller_diagonal'],argv=sys.argv,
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


    report(dest)
