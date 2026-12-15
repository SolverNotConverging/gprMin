"""Frequency response of the symmetric Yee / fast Verlet composition."""
import numpy as np
from scipy.optimize import brentq
from bloch import admittance, adj, unit_cell, trace

T=1/np.sqrt(3)
I=np.eye(2)

def incident(N,theta):
    omega=2*np.pi/N
    Omega=2*np.sin(omega*T/2)/T
    ang=np.deg2rad(theta)
    u=np.array([np.cos(ang),np.sin(ang)])
    k=brentq(lambda v:np.sum((2*np.sin(v*u*.5))**2)-Omega**2,0,2.,xtol=2e-15)
    x,y=k*u
    return omega,Omega,x,y

def gain(ky,a):
    # Tangential y edge is constant along y. A z edge interpolates across y.
    return np.diag([1.,1.+a*(1.-np.cos(ky))/3.])

def gram(p,r,k):
    _,_,T0,J,_,_=unit_cell(p)
    A=T0[:len(J)].T@J
    return sum(adj(A@trace(p,r,k,j))@(A@trace(p,r,k,j)) for j in range(r)).real

def time_config(p,r,a):
    # Symbol of -curl*F - feedback*lift. A row contains four mixed
    # curl differences (+/-1); its parallel-edge part is a 1-D convolution.
    g0=gram(p,r,0.)[1,1]
    gpi=gram(p,r,np.pi)[1,1]
    t=np.arange(16)*2*np.pi/16
    g=(g0+gpi+(g0-gpi)*np.cos(t))*.5
    parallel=2+2-2*np.cos(t)+2*g*(1.+a*(1-np.cos(t))/3)**2
    bound=float(np.sum(abs(np.fft.fft(parallel)/16))+4)
    ramp=np.clip(4*(bound*T*T/np.pi**2-1),0.,1.)
    alpha=ramp*ramp*(3-2*ramp)*min((T/(2*np.pi))**2,1./bound)
    diameter=1/((1+np.sqrt(2))*r)
    M=2*int(np.ceil(T*max((p+1)**2/diameter,np.sqrt(bound))/(2*.75)))
    return M,float(alpha),bound

def poles(omega,M):
    h=T/M
    phi=(omega*T+2*np.pi*np.arange(M))/M
    mu=2*np.sin(phi*.5)/h
    weights=np.sin(omega*T)/(2*M)/np.tan(phi*.5)
    return mu,weights

def port(omega,M,alpha,ky,Y,L):
    """Return the normalized port response D. v = i D w / Omega."""
    mu,weights=poles(omega,M)
    Yt=2*np.sin(ky/2)
    d=np.diag([2.,2.+Yt**2])
    lam=mu**2
    den=lam[:,None,None]*I-d+2j*mu[:,None,None]*Y
    QminusI=2*np.linalg.inv(den)
    # c=(I-alpha*K)J, J'*K*J=2I, J'*K^2*J=2*(d+2*L).
    # Use a stable polynomial division of (1-alpha*K)^2/(lambda-K).
    s2=np.sin(omega*T/2)**2
    assert abs(weights.sum()+s2-1.)<1.e-11
    V=s2*(-4*alpha*I+2*alpha**2*(d+2*L))
    F=(1-alpha*lam)**2
    return I+V+np.einsum('k,kab->ab',weights*F,QminusI)-2*alpha**2*(weights@lam)*I

def reflect(Omega,x,ky,D):
    X=2*np.sin(x/2)
    Yt=2*np.sin(ky/2)
    H=np.diag([Omega/X,X/Omega])
    B=I-D@np.diag([(Yt/Omega)**2,0])
    inc=B@H*np.exp(-.5j*x)-1j/Omega*D*np.exp(-1j*x)
    out=-B@H*np.exp(.5j*x)-1j/Omega*D*np.exp(1j*x)
    R=np.linalg.solve(out,-inc)
    # Off-diagonal entries normalized to equal incident and reflected modal power.
    return np.sqrt(H)@R@np.sqrt(np.diag(1/np.diag(H)))

def run(p,r,N,theta,eps=1e-8,subfactor=1):
    w,Om,x,ky=incident(N,theta)
    info={a:time_config(p,r,a) for a in (0.,.5)}
    M=info[0.][0]*subfactor
    assert M==info[.5][0]*subfactor
    mu,_=poles(w+1j*eps,M)
    Y,L=admittance(p,r,ky,mu)
    np.testing.assert_allclose(gram(p,r,ky),L,atol=1e-10)
    assert np.isfinite(Y).all()
    rows=[]
    for a in (0.,.5):
        S=gain(ky,a)
        alpha=info[a][1]
        D=port(w+1j*eps,M,alpha,ky,S@Y@S,S@L@S)
        R=reflect(Om,x,ky,D)
        assert np.isfinite(R).all()
        for j,pol in enumerate(['TM','TE']):
            co=R[j,j]
            cross=R[1-j,j]
            rows.append(dict(N=N,theta=theta,pol=pol,filter=('plain' if a==0 else 'taylor'),
                            p=p,r=r,steps=M,alpha=alpha,bound=info[a][2],kxd=x,kyd=ky,
                            re=co.real,im=co.imag,mag=abs(co),dB=20*np.log10(abs(co)),
                            cross_re=cross.real,cross_im=cross.imag,cross_mag=abs(cross),
                            power=abs(co)**2+abs(cross)**2,
                            Y_re=Y[0,j,j].real,Y_im=Y[0,j,j].imag,eta=eps))
    return rows
