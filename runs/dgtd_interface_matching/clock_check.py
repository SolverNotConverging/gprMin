"""Separate clock validation. No change of the original spatial fit."""
from clock_rule import *

if __name__=='__main__':
    dest=ROOT/'clocks'
    groups=[(3,4,cf) for cf in [.5,.75,.9,1.]]
    if '--report' in sys.argv:
        report_clock(dest,groups)
        sys.exit()
    dest.mkdir()
    jobs={f'P{p}_r{r}_c{cf}_N{N}_{theta}':(p,r,cf,N,theta) for p,r,cf in groups
          for N in [6.5,7.5,9.5] for theta in (0,22,37,43,51,57,66,72)}
    files=[ANALYSIS/'planar.py',ANALYSIS/'bloch.py',REPO/'gprMax/dgtd/reference.py',
           REPO/'gprMax/dgtd/coupling.py',ROOT/'transferability.py',ROOT/'clock_rule.py',ROOT/'clock_check.py',ROOT/'weights.py',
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


    report_clock(dest,groups)
