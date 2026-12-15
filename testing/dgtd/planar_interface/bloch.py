"""Propagating and evanescent modes of a periodic tetrahedral DG half-space.
All lengths use the Yee spacing, c=Z=1 and phasors use exp(-i omega t).
"""
from itertools import permutations
from functools import lru_cache
import numpy as np
from scipy.linalg import block_diag, eigh
from gprMax.dgtd.reference import ReferenceTet

def cross(n):
    x,y,z=n
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])

def adj(x):
    return x.swapaxes(-1,-2).conj()

@lru_cache(None)
def unit_cell(p):
    """Build the centered curl with open x traces and one Bloch cell in y,z."""
    ref=ReferenceTet(p)
    n=ref.count
    nf=ref.triangle.count
    N=6*n
    tets=np.array([np.vstack((np.zeros(3),np.eye(3)[list(order)].cumsum(0))) for order in permutations(range(3))])
    coords=(ref.nodes@tets).reshape(N,3)
    I=np.eye(N)
    D=np.zeros((3,N,N))
    Dy=np.zeros_like(D)
    faces={}
    external=[[],[]]
    for k,t in enumerate(tets):
        idx=slice(k*n,(k+1)*n)
        inv=np.linalg.inv((t[1:]-t[0]).T)
        D[:,idx,idx]=np.einsum('ij,imn->jmn',inv,ref.derivative)
        for f in range(4):
            tri=np.delete(t,f,axis=0)
            normal=np.cross(tri[1]-tri[0],tri[2]-tri[0])
            if normal@(t[f]-tri[0])>0:normal*=-1
            ids=k*n+ref.faces[f]
            lift=I[:,idx]@ref.lift[f]
            D[:,idx,idx]-=.5*normal[:,None,None]*(ref.lift[f]@np.eye(n)[ref.faces[f]])
            shift=tri.min(0)
            key=tuple(sorted(map(tuple,tri-shift)))
            if np.ptp(tri[:,0])==0:
                external[int(tri[0,0])].append((key,ids))
            else:
                faces.setdefault(key,[]).append((shift,ids,lift,normal))
    for pair in faces.values():
        assert len(pair)==2
        for (s,idx,lift,norm),(t,jdx,_,_) in (pair,pair[::-1]):
            pts=coords[idx]-s
            target=coords[jdx]-t
            nearest=np.linalg.norm(pts[:,None]-target[None,:],axis=2).argmin(axis=1)
            assert np.max(abs(pts-target[nearest]))<1e-11
            # y<0 terms follow by mass skew-adjointness. kz=0.
            phase=int(s[1]-t[1])
            if phase>=0:
                X=D if phase==0 else Dy
                X[:,:,jdx[nearest]]+=.5*norm[:,None,None]*lift
    L=np.kron(np.eye(6),np.linalg.cholesky(ref.mass).T)
    Li=np.linalg.inv(L)
    def curl(deriv):
        return sum(np.kron(L@deriv[i]@Li,cross(np.eye(3)[i])) for i in range(3))
    C0=curl(D)
    Cy=curl(Dy)
    assert np.max(abs(C0-C0.T))<1.e-10
    # Each square face has two disjoint triangle traces. Whiten their surface mass.
    traces=[]
    for side in external:
        ind=np.concatenate([ids for _,ids in sorted(side,key=lambda q:q[0])])
        traces.append(ind)
    left,right=traces
    rlist=[]
    for a,b in zip(left.reshape(2,nf),right.reshape(2,nf)):
        inds=np.linalg.norm(coords[a,None,1:]-coords[None,b,1:],axis=2).argmin(axis=1)
        rlist.extend(b[inds])
    right=np.array(rlist)
    assert np.max(abs(coords[left,1:]-coords[right,1:]))<1.e-10
    W=np.kron(np.eye(2),np.linalg.cholesky(ref.triangle.mass).T)
    face=np.kron(W,np.eye(2))
    sel=np.eye(3)[1:]
    T=np.vstack([np.kron(W@Li[ind],sel) for ind in (left,right)])
    J=np.kron(np.eye(2*nf),cross([-1,0,0])[1:,1:])
    return C0,Cy,T,J,face,coords[left,1]

def strip(p,phase):
    C0,Cy,T,J,face,y=unit_cell(p)
    a=np.exp(1j*phase)
    C=C0+a*Cy+a.conjugate()*Cy.T
    vals,V=eigh(C,driver='evd',check_finite=False)
    return vals,T@V

def outgoing(A,B,C,D,tol=2e-11):
    """Cascade adjacent cells until there is no right-port contribution.
    Positive imaginary physical frequency selects the outgoing solution.
    """
    I=np.eye(len(A))
    for i in range(52):
        if max(abs(B).max(),abs(C).max())<tol:return A
        mid=np.linalg.solve(I-A@D,np.hstack((A@C,B)))
        X,Y=np.hsplit(mid,2)
        A,B,C,D=A+B@X,B@Y,C@(C+D@X),D+C@(D@Y)
    raise ArithmeticError('Half-space doubling failed to converge')

def boundary(spec,J,mus):
    """Tangential n x H as a function of imposed boundary E, at fine-cell frequencies."""
    ev,P=spec
    m=len(J)
    I=np.eye(m)
    rot=.5*block_diag(J,-J)
    right=adj(P)@rot
    V=-1j*block_diag(J,-J)
    E=np.eye(2*m)
    values=[]
    for mu in mus:
        resp=[]
        for z in (mu,-mu):
            G=(P*(1/(z-ev)))@right
            # Map raw neighbor fields to unit-power wave coordinates.
            # If x=G y then a=y+W x and b=x-W y are incoming and outgoing.
            # A shared face reverses W, so a on one cell equals b on the next.
            W=V if z.imag>0 else -V
            S=np.linalg.solve(E+G@W,G-W)
            A,B=S[:m,:m],S[:m,m:]
            C,D=S[m:,:m],S[m:,m:]
            R=outgoing(A,B,C,D)
            resp.append(np.linalg.solve(I-R@W[:m,:m],R+W[:m,:m]))
        # psi+ = E+iH, psi- = E-iH. Yee supplies E*, while H* = H_D.
        plus,minus=resp
        q=np.linalg.solve(I-plus@minus,2*(plus-plus@minus))
        other=minus@(2*I-q)
        values.append(J@(q-other)/(2j))
    return np.array(values)

def trace(p,r,ky,order):
    """Fold the piecewise Whitney trace into r fine-cell Bloch sectors.
    Ordering of tangential amplitudes is Ey (TM), Ez (TE)."""
    _,_,T,J,W,y=unit_cell(p)
    nodes=(order+y)/r
    vals=np.zeros((len(J),2),complex)
    vals[::2,0]=np.exp(.5j*ky)
    vals[1::2,1]=1+nodes*(np.exp(1j*ky)-1)
    return W@vals

def admittance(p,r,ky,mus):
    """Projected unfiltered current and Gram matrix of the magnetic lift."""
    _,_,T,J,W,y=unit_cell(p)
    tiles=np.stack([trace(p,r,ky,j) for j in range(r)])
    Y=np.zeros((len(mus),2,2),complex)
    L=np.zeros((2,2),complex)
    for sector in range(r):
        phase=(ky+2*np.pi*sector)/r
        S=np.einsum('j,j...->...',np.exp(-1j*phase*np.arange(r))/r,tiles)
        if np.linalg.norm(S)<1.e-13:continue
        U=T[:len(J)].T@J@S
        L+=r*adj(U)@U
        spec=strip(p,phase)
        Y+=adj(S)@boundary(spec,J,mus/r)@S
    assert np.max(abs(L.imag))<1e-10
    return Y,L.real
