"""Sufficient planar energy checks for the unmodified and proposed operators."""
from shell import *
import oblique

rows=[]
for p in [3,4]:
    c=Cases(p)
    C0,Cy,Cz,F,J,_,_=oblique.unit_cell(p)
    n=len(J)
    L,R=F[:n],F[n:]
    V=-.5*R.T@J@L
    E=.5*L.T@J@L
    norm=lambda A: np.linalg.norm(A,2)
    A=[norm(X) for X in [C0,C0-E,Cy,Cz,V]]
    np.testing.assert_allclose(norm(C0+E),norm(C0-E),atol=2.e-12)
    # Sum of the norms of the on-site and six translation blocks.
    rate=4*(max(A[0:2])+2*sum(A[2:]))
    z=json.loads((ROOT/'joint.json').read_text())['smaller_diagonal']['coeff']
    for label,q in [('Whitney',DEFAULT),('Three rows',z)]:
        bound,alpha=c.config(*q[:4])
        if label=='Three rows':alpha/=16.
        upper=(T/c.M)**2*(rate**2+bound)
        tm,te=slow_check(q)
        assert upper<4 and min(tm,te)>0 and 0<=alpha*bound<=1+5.e-15
        rows.append(dict(p=p,rows=len(q)//4,model=label,steps=c.M,center=A[0],face=A[1],y=A[2],z=A[3],x=A[4],
                         rate=rate,interface_bound=bound,fast_bound=upper,slow_TM_margin=tm,slow_TE_margin=te,
                         alpha=alpha,alpha_bound=alpha*bound))
a=pd.DataFrame(rows)
print(a.round(6).to_string(index=False))
a.to_csv(ROOT/'energy.csv',index=False)
