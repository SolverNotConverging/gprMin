"""Generate independent unfiltered radiation maps. Use a new output folder on reruns."""
from weights import *
from bloch import admittance
import os,time,platform,scipy,subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed

def calc(folder,p,N,angle,eta):
    w,Om,x,k=incident(N,angle)
    M,alpha,_=time_config(p,4,0)
    mu,_=poles(w+1j*eta,M)
    G,L=admittance(p,4,k,mu)
    np.testing.assert_allclose(gram(p,4,k),L,atol=1.e-10)
    R=reflect(Om,x,k,port(w+1j*eta,M,alpha,k,G,L))
    assert np.isfinite(G).all() and np.max(np.linalg.svd(R,compute_uv=False))<=1.000001
    path=folder/f'P{p}_N{N}_{angle}.npz'
    np.savez_compressed(path,p=p,r=4,N=N,theta=angle,eta=eta,M=M,k=k,x=x,w=w,Om=Om,
                        Y=G[None],L=L[None])
    return sha(path)

if __name__=='__main__':
    dest=ROOT/(sys.argv[1] if len(sys.argv)>1 else 'holdout')
    dest.mkdir()
    cases=[(3,N,a,1.e-9) for N in (7,9) for a in (0,13,27,37,45,52,58,63,68,72,75)]
    cases+=[(4,6,a,1.e-9) for a in (0,30,45,60,70)]
    cases+=[(3,6,a,1.e-10) for a in (0,45,60,70)]
    jobs={f'P{p}_N{N}_{a}':(p,N,a,eta) for p,N,a,eta in cases}
    files=[ANALYSIS/'planar.py',ANALYSIS/'bloch.py',REPO/'gprMax/dgtd/reference.py',
           REPO/'gprMax/dgtd/coupling.py',ROOT/'holdout.py',ROOT/'weights.py',ROOT/'shell.py',ROOT/'fits.json']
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
