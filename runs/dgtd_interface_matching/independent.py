"""A prospective stress test on fresh frequencies and azimuths. No refitting."""
from azimuth import *

if __name__=='__main__':
    dest=ROOT/(sys.argv[1] if len(sys.argv)>1 else 'independent')
    dest.mkdir()
    angles=[(17,12.),(39,33.),(51,-15.),(57,42.),(61,-45.),(63,37.5),(68,-30.),(71,7.),(73,35.)]
    cases=[(3,N,a,az,1.e-8) for N in (6.25,7.5,8.75,9.75) for a,az in angles]
    cases+=[(3,float(N),0,11.,1.e-8) for N in np.linspace(6.05,9.95,40)]
    cases+=[(3,6,angle,phi,1.e-8) for angle in [56,59,62,64,67,71] for phi in [-45.,44.]]
    jobs={f'P{p}_N{N}_{a}_{az}':(p,N,a,az,eta) for p,N,a,az,eta in cases}
    files=[ANALYSIS/'planar.py',ANALYSIS/'bloch.py',REPO/'gprMax/dgtd/reference.py',
           REPO/'gprMax/dgtd/coupling.py',ROOT/'azimuth.py',ROOT/'oblique.py',ROOT/'weights.py',ROOT/'shell.py',ROOT/'fits.json',ROOT/'joint.json',ROOT/'joint.py',ROOT/'assess.py',ROOT/'independent.py']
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
