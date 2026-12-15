"""Independent checks on Maxwell boundary assembly, the discrete port and modal matching."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from bloch import unit_cell, admittance, adj, trace
from planar import T, I, reflect, port, incident, gain, poles

def finite(p,k,n):
    A,B,T0,J,W,y=unit_cell(p)
    m=len(J)
    L,R=T0[:m],T0[m:]
    C=A+np.exp(1j*k)*B+np.exp(-1j*k)*B.T
    V=-.5*R.T@J@L
    Bnd=sp.kron(sp.diags([1.]+[0.]*(n-1)),.5*L.T@J@L)
    plus=sp.kron(sp.diags([1.]*(n-1),1,shape=(n,n)),V)
    # y'=F x. Prescribed E and internal H at the left. Zero exterior
    # neighbors at the right terminate the finite test problem.
    F=-sp.kron(sp.eye(n),C)-plus-plus.getH()+Bnd
    drive=np.zeros((F.shape[0],2),complex)
    drive[:len(A)]=-L.T@J@trace(p,1,k,0)
    return F.tocsr(),drive

def finite_admittance(F,U,mus):
    A=(F@F.getH()).tocsc()
    return np.array([adj(U)@spsolve(z*z*sp.eye(A.shape[0],format='csc')-A,1j*z*U)
                     for z in mus])

def outgoing_test():
    # Large positive imaginary frequency attenuates any finite back-wall echo.
    # Compare two finite depths with the radiation solution, with no time coupling.
    err=[]
    for p in [1,2]:
        k=.51
        mus=np.array([.9+1.2j,2.+1.5j,-1.3+1.1j])
        Y,_=admittance(p,1,k,mus)
        for n in [16,24]:
            F,U=finite(p,k,n)
            val=finite_admittance(F,U,mus)
            err.append(abs(Y-val).max())
    print('Outgoing vs finite sparse Maxwell, max errors',err)
    assert max(err)<1e-8

def time_test():
    # Directly form the staggered Verlet map for a finite stack. No spectral
    # partial fractions or spatial cascade enter the left side of this test.
    for p,n,M,a,alpha in [(1,2,14,0.,0.),(2,1,22,.5,.008)]:
        w,Om,x,k=incident(6,42.)
        w+=1.e-7j
        F0,U=finite(p,k,n)
        U=U@gain(k,a)
        F0=F0.toarray()
        b=len(F0)
        F=np.zeros((3+b,2+b),complex)
        F[:2,:2]=-np.sqrt(2)*I
        # Hx and the shared electric samples both have half-cell mass.
        F[2,1]=-2j*np.sin(k/2)
        F[3:,:2]=np.sqrt(2)*U
        F[3:,2:]=F0
        J=np.eye(b+3,2)
        kick=J-alpha*F@(adj(F)@J)
        h=T/M
        Y=np.eye(b+3)
        X=np.eye(b+2)
        size=len(Y)+len(X)
        K=np.eye(size,dtype=complex)
        K[:len(Y),len(Y):]=h/2*F
        A=np.eye(size,dtype=complex)
        A[len(Y):,:len(Y)]=-h*adj(F)
        steps=np.linalg.matrix_power(K@A@K,M)
        V=np.vstack((kick,np.zeros((len(X),2))))
        z=np.exp(-1j*w*T)
        mid=np.linalg.solve(z*np.eye(size)-steps,z*T/2*(steps@V+V))
        direct=-1j*(2*np.sin(.5*w*T)/T)*np.exp(.5j*w*T)*(adj(V)@mid)
        mus,_=poles(w,M)
        dg=finite_admittance(sp.csr_matrix(F0),U,mus)
        exact=port(w,M,alpha,k,dg,adj(U)@U)
        err=abs(direct-exact).max()
        print(f'Direct Verlet vs discrete port P{p} max error {err:.4g}')
        assert err<1.e-9

def matched_test():
    errs=[]
    for N in [6,8,10]:
        for angle in np.arange(0,89.1,1.):
            w,Om,x,ky=incident(N,angle)
            X=2*np.sin(x/2)
            Z=np.diag([X/Om,Om/X])
            # Outgoing Yee continuation. w = E0 - i Omega v.
            D=-1j*Om*np.linalg.inv(Z*np.exp(.5j*x)-1j*Om*I)
            errs.append(abs(reflect(Om,x,ky,D)).max())
            # Tangential electric coefficients are -1 for a short at x=0.
            errs.append(abs(reflect(Om,x,ky,I)+I).max())
    print('Uniform Yee and PEC max error',max(errs))
    assert max(errs)<2.e-11

if __name__=='__main__':
    matched_test()
    time_test()
    outgoing_test()
