"""Check the modified coupling against the full, finite-dimensional symplectic map."""
from weights import *
from verify import finite, finite_admittance
from bloch import adj
from scipy.sparse import csr_matrix

def check(s,z):
    # One/two-cell P1-P2 termination for an algebraic control, no radiation approximation.
    c,m,r,b=z[:4]
    alpha=s.config(*z[:4])[1]
    w,Om,x,k=incident(6,42.)
    w+=1.e-8j
    p=1 if s.p==3 else 2
    F0,U=finite(p,k,3-p)
    b0=len(U)
    F=np.zeros((b0+3,b0+2),complex)
    F[:2,:2]=-I/np.sqrt(c*m)
    F[2,1]=-2j*np.sin(k/2)*np.sqrt(r/c)
    F[3:,:2]=U/np.sqrt(c)
    F[3:,2:]=F0.toarray()
    J=np.eye(b0+3,2)/np.sqrt(m)
    kick=J-alpha*F@(adj(F)@J)
    h=T/s.M
    size=sum(F.shape)
    n=len(F)
    kickhalf=np.eye(size,dtype=complex)
    kickhalf[:n,n:]=h/2*F
    drift=np.eye(size,dtype=complex)
    drift[n:,:n]=-h*adj(F)
    step=kickhalf@drift@kickhalf
    steps=np.linalg.matrix_power(step,s.M)
    V=np.vstack((kick,np.zeros((size-n,2))))
    phase=np.exp(-1j*w*T)
    X=np.linalg.solve(phase*np.eye(size)-steps,phase*T/2*(steps@V+V))
    Ddir=-1j*(2*np.sin(.5*w*T)/T)*np.exp(.5j*w*T)*(adj(V)@X)
    state=X+phase*T/2*V
    trace=np.zeros((2,2),complex)
    for i in range(s.M):
        trace+=np.exp(1j*w*(T/2+i*h))*state[n:n+2]/np.sqrt(c)/s.M
        state=step@state
    trace+=alpha*np.cos(w*T/2)*I/(m*c)
    mu,wt=poles(w,s.M)
    G=finite_admittance(csr_matrix(F0),U,mu)
    tmp=object.__new__(Cases)
    tmp.__dict__.update(s.__dict__)
    tmp.lam=mu[None,:]**2
    tmp.elam=tmp.lam[:,:,None,None]*I
    tmp.G1=1j*mu[None,:,None,None]*G[None]
    tmp.L=(adj(U)@U)[None]
    tmp.s2=np.array([np.sin(w*T/2)**2])
    tmp.wt=wt[None]
    tmp.vy=(4*np.sin(k/2)**2)*np.ones((1,1,1))
    D=tmp.transfer(z,alpha=alpha)[0]
    d=(I/m+tmp.vy[0]*r*tmp.PTE)/c
    Fp=-np.cos(w*T/2)*(1-alpha*mu[0]**2)*np.linalg.inv(tmp.elam[0,0]-d+tmp.G1[0,0]/c)/(m*c)
    # Second check. Solve for the reflected field with each slow row retained explicitly.
    # x consists of the exterior reflection, E at -(j+1), H at -(j+.5).
    nrows=len(z)//4
    def residual(y,a):
        refl=y[:2]
        E=y[2:2+2*nrows].reshape(nrows,2)
        H=y[2+2*nrows:].reshape(nrows,2)
        q2=tmp.vy.item()
        errs=[H[0]-1j/Om*Ddir@(E[0]-1j*b*q2/Om*tmp.PTM@H[0])]
        for j,(ce,mh,rh,be) in enumerate(np.reshape(z,(-1,4))[1:],start=1):
            errs+=[H[j]-H[j-1]+1j*(Om*ce*I-rh*q2/Om*tmp.PTE)@E[j-1],
                  E[j]-E[j-1]+1j*(Om*mh*I-be*q2/Om*tmp.PTM)@H[j]]
        Xw=2*np.sin(x/2)
        adm=np.diag([Om/Xw,Xw/Om])
        e=np.exp(-1j*x*nrows)
        g=np.exp(-1j*x*(nrows-.5))
        errs+=[E[-1]-a*e-refl/e,H[-1]-adm@(a*g-refl/g)]
        return np.hstack(errs)
    sy=2+4*nrows
    A=np.column_stack([residual(col,np.zeros(2)) for col in np.eye(sy)])
    rhs=np.column_stack([-residual(np.zeros(sy),exc) for exc in I])
    R=np.linalg.solve(A,rhs)[:2]
    tmp.ve=Om*np.ones((1,1,1))
    tmp.exp=np.exp(.5j*x)*np.ones((1,1,1))
    Xw=2*np.sin(x/2)
    tmp.eH=np.diag([Om/Xw,Xw/Om])[None]
    tmp.Hscale=1.
    Rfreq=tmp.response(z,alpha=alpha)[0]
    errs=[abs(Ddir-D).max(),abs(trace-Fp).max(),abs(Rfreq-R).max()]
    assert max(errs)<1.e-9,errs
    return dict(p=p,substeps=s.M,rows=nrows,alpha=alpha,transfer_error=errs[0],drive_error=errs[1],reflection_error=errs[2])

if __name__=='__main__':
    data=[]
    from joint import Adjusted
    opt=json.loads((ROOT/'fits.json').read_text())[3]['z']
    choice=json.loads((ROOT/'joint.json').read_text())['smaller_diagonal']
    for p in [3,4]:
        s=Cases(p)
        for M in [s.M,26 if p==3 else 34]:
            s.M=M
            for method,z in [('baseline',DEFAULT),('one_row',theory(s)),('axis_fit',opt)]:
                data.append(dict(method=method,**check(s,z)))
            data.append(dict(method='revised',**check(Adjusted(s,choice['scale']),choice['coeff'])))
    df=pd.DataFrame(data)
    print(df.to_string(index=False))
    df.to_csv(ROOT/'direct.csv',index=False)
