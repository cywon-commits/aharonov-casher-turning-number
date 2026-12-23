"""Compute all numerical data of the manuscript (about one minute on two cores).

Spin transport along a curve in an electric field of direction E:  dpsi/ds = -i k0 (E x t).sigma psi.
The holonomy is an ordered product of exact SU(2) rotations, stored as unit quaternions (a, v):
U = a - i v.sigma.  Output: CSV files in ../data/.
"""
import numpy as np, pandas as pd, os, time, json, pathlib
t0=time.time(); D=str(pathlib.Path(__file__).resolve().parent.parent/'data')+os.sep; os.makedirs(D,exist_ok=True)
def qstep(a,v,a2,v2):
    return a2*a-np.einsum('...i,...i->...',v2,v), a2[...,None]*v+a[...,None]*v2+np.cross(v2,v)
ez=np.array([0,0,1.])
# ---------- manuscript Fig. 3: ring, tilted line charge vs tilted uniform field ----------
th=np.deg2rad(np.arange(0,86,5)); nth=len(th)
def f_line(p): return 0.5*np.sin(2*th)*np.cos(p)/(np.cos(th)**2*np.cos(p)**2+np.sin(p)**2)
def A_line(p):
    er=np.array([np.cos(p),np.sin(p),0.]); return ez[None,:]+f_line(p)[:,None]*er[None,:]
def A_unif(p):
    er=np.array([np.cos(p),np.sin(p),0.]); return -np.cos(th)[:,None]*er[None,:]+(np.sin(th)*np.cos(p))[:,None]*ez[None,:]
Lam=np.linspace(40,60,64); N=160000; dphi=2*np.pi/N
a=np.ones((len(Lam),2*nth)); v=np.zeros((len(Lam),2*nth,3)); L=np.zeros(2*nth)
for j in range(N):
    p=(j+0.5)*dphi; B=np.vstack([A_line(p),A_unif(p)]); m=np.linalg.norm(B,axis=1); L+=m*dphi; bh=B/m[:,None]
    f=Lam[:,None]*m[None,:]*dphi; a,v=qstep(a,v,np.cos(f),np.sin(f)[...,None]*bh[None])
B0=np.vstack([A_line(0.),A_unif(0.)]); n0=B0/np.linalg.norm(B0,axis=1)[:,None]
Zm=((a-1j*np.einsum('kbi,bi->kb',v,n0))*np.exp(1j*Lam[:,None]*L[None,:])).mean(0)
ps=(np.arange(200000)+0.5)*2*np.pi/200000; inv=np.mean(1/Lam)
rows=[]
for i,t in enumerate(th):
    fl=0.5*np.sin(2*t)*np.cos(ps)/(np.cos(t)**2*np.cos(ps)**2+np.sin(ps)**2)
    g_line=-0.5*np.sum(1-1/np.sqrt(1+fl**2))*(ps[1]-ps[0])            # -Omega/2
    c=np.cos(t); k2=np.sum(c**2/(np.sin(ps)**2+c**2*np.cos(ps)**2)**2.5)*(ps[1]-ps[0])   # ellipse: \oint kappa^2 ds
    rows.append(dict(theta_deg=np.rad2deg(t),gamma_line=np.angle(Zm[i]),absZ_line=abs(Zm[i]),pred_line=g_line,
                     gamma_unif=np.angle(Zm[nth+i]*np.exp(-1j*np.pi))+np.pi,absZ_unif=abs(Zm[nth+i]),pred_unif=np.pi-inv*k2/8,x_unif=50*c*c))
d2=pd.DataFrame(rows); d2.to_csv(D+'tilt_phase.csv',index=False); print(d2.round(4).to_string(index=False)); print('tilt',round(time.time()-t0))

# ---------- manuscript Fig. 4(a): single crossing on a half circle ----------
cb=np.linspace(0,0.45,46); rows=[]
for K in [20.,50.,200.]:
    Nn=int(np.pi*K/0.02); ph=(np.arange(Nn)+0.5)*np.pi/Nn; dph=np.pi/Nn
    tang=np.stack([-np.sin(ph),np.cos(ph),0*ph],-1); E=np.stack([np.sqrt(1-cb**2),0*cb,cb],-1)
    a=np.ones(len(cb)); v=np.zeros((len(cb),3))
    for j in range(Nn):
        b=np.cross(E,tang[j]); m=np.linalg.norm(b,axis=1); f=K*m*dph; a,v=qstep(a,v,np.cos(f),np.sin(f)[:,None]*b/m[:,None])
    ns=np.cross(E,[0,1.,0]); ns/=np.linalg.norm(ns,axis=1)[:,None]; ne=np.cross(E,[0,-1.,0]); ne/=np.linalg.norm(ne,axis=1)[:,None]
    mm=(a**2-np.sum(v*v,-1))[:,None]*ns+2*a[:,None]*np.cross(v,ns)+2*np.sum(v*ns,-1)[:,None]*v
    P=(1-np.sum(mm*ne,-1))/2
    rows+= [dict(K=K,cos_theta=c,x=K*c*c,P=p) for c,p in zip(cb,P)]
    print('K',K,'max|P-exp(-pi x)|',np.abs(P-np.exp(-np.pi*K*cb**2)).max())
pd.DataFrame(rows).to_csv(D+'lz_single.csv',index=False)
# ---------- manuscript Fig. 4(b): closed loops with two points of closest approach: |<Z>| vs x ----------
# each loop starts where its tangent is perpendicular to the in-plane field component, away from both points
cbl=np.concatenate([np.linspace(0,0.4,33),np.linspace(0.45,1,12)]); rows=[]
for K in [20.,60.]:
    k0=K*np.linspace(0.85,1.15,96)
    for name,T in [('circle',1),('fig8',0)]:
        Nn=int(8*k0.max()/0.02); t=np.arange(Nn+1)*2*np.pi/Nn
        if name=='circle': r=np.stack([np.cos(t),np.sin(t),0*t],-1); thE=0.0
        else: u=np.pi/2+t; r=np.stack([np.cos(u),np.sin(u)*np.cos(u),0*u],-1); thE=np.pi/2
        d=np.diff(r,axis=0); ds=np.linalg.norm(d,axis=1); that=d/ds[:,None]
        sb=np.sqrt(1-cbl**2); E=np.stack([sb*np.cos(thE),sb*np.sin(thE),cbl],-1)
        a=np.ones((len(k0),len(cbl))); v=np.zeros((len(k0),len(cbl),3)); Lc=np.zeros(len(cbl))
        for j in range(Nn):
            b=np.cross(E,that[j]); m=np.linalg.norm(b,axis=1); Lc+=m*ds[j]; f=k0[:,None]*m[None,:]*ds[j]
            a,v=qstep(a,v,np.cos(f),np.sin(f)[...,None]*(b/m[:,None])[None])
        b0=np.cross(E,that[0]); b0/=np.linalg.norm(b0,axis=1)[:,None]
        Z=((a-1j*np.einsum('kbi,bi->kb',v,b0))*np.exp(1j*k0[:,None]*Lc[None,:])).mean(0)
        pred=np.mean(1-np.exp(-np.pi*k0[:,None]*cbl[None,:]**2),0)
        rows+=[dict(curve=name,T=T,K=K,cos_theta=c,x=K*c*c,absZ=abs(z),argZ=np.angle(z),pred_abs=p) for c,z,p in zip(cbl,Z,pred)]
        print(name,K,'max||Z|-<1-P>| =',round(np.abs(np.abs(Z)-pred).max(),4))
pd.DataFrame(rows).to_csv(D+'lz_loops.csv',index=False); print('loops',round(time.time()-t0))

# ---------- manuscript Fig. 5: ring in tilted uniform field, half trace vs A0 ----------
A0=np.linspace(0.01,15,3000); rows=[]
for td in [0,45,67.5]:
    t=np.deg2rad(td); Nn=6000; dp=2*np.pi/Nn; a=np.ones(len(A0)); v=np.zeros((len(A0),3))
    for j in range(Nn):
        p=(j+0.5)*dp; al=np.array([-np.cos(t)*np.cos(p),-np.cos(t)*np.sin(p),np.sin(t)*np.cos(p)]); m=np.linalg.norm(al)
        f=A0*m*dp; a,v=qstep(a,v,np.cos(f),np.sin(f)[:,None]*(al/m)[None])
    rows.append(pd.DataFrame(dict(theta_deg=td,A0=A0,half_trace=a,envelope=-(1-2*np.exp(-np.pi*A0*np.cos(t)**2)))))
    print('theta',td,'min half trace on A0<=3.5:',a[A0<=3.5].min(),' on full range:',a.min())
pd.concat(rows).to_csv(D+'ring_tilted.csv',index=False)

# ---------- manuscript Fig. 2: closed 3D curves, uniform E || z ----------
curves={
 'circle':        lambda t: np.stack([np.cos(t),np.sin(t),0*t],-1),
 'figure eight':  lambda t: np.stack([np.sin(t),np.sin(t)*np.cos(t),0*t],-1),
 'limacon':       lambda t: np.stack([(0.5+np.cos(t))*np.cos(t),(0.5+np.cos(t))*np.sin(t),0*t],-1),
 'tilted circle': lambda t: np.stack([np.cos(t),0.5*np.sin(t),np.sqrt(3)/2*np.sin(t)],-1),
 'trefoil knot':  lambda t: np.stack([np.sin(t)+2*np.sin(2*t),np.cos(t)-2*np.cos(2*t),-np.sin(3*t)],-1)/3,
 'twisted eight': lambda t: np.stack([np.sin(t),np.sin(t)*np.cos(t),0.4*np.cos(t)],-1),
 'toroidal coil': lambda t: np.stack([(1+0.3*np.cos(5*t))*np.cos(t),(1+0.3*np.cos(5*t))*np.sin(t),0.3*np.sin(5*t)],-1),
}
K=np.linspace(60,80,64); rows=[]; shapes={}
for name,fn in curves.items():
    Nt=60000; tt=np.arange(Nt+1)*2*np.pi/Nt; r=fn(tt); d=np.diff(r,axis=0); ds=np.linalg.norm(d,axis=1); that=d/ds[:,None]
    dp=d[:,:2]; dsp=np.linalg.norm(dp,axis=1); ang=np.unwrap(np.arctan2(np.append(dp[:,1],dp[0,1]),np.append(dp[:,0],dp[0,0])))
    T=int(np.round((ang[-1]-ang[0])/(2*np.pi))); kap=np.diff(ang)/dsp; k2=np.sum(kap**2*dsp)
    b=np.cross(ez,that); m=np.linalg.norm(b,axis=1); bh=b/m[:,None]; Lp=np.sum(m*ds)
    a=np.ones(len(K)); v=np.zeros((len(K),3))
    for j in range(Nt):
        f=K*m[j]*ds[j]; a,v=qstep(a,v,np.cos(f),np.sin(f)[:,None]*bh[j][None])
    Z=((a-1j*v@bh[0])*np.exp(1j*K*Lp)).mean()
    pred=(-1)**T*np.mean(np.exp(-1j*k2/(8*K)))
    rows.append(dict(curve=name,T_perp=T,ReZ=Z.real,ImZ=Z.imag,pred_Re=pred.real,pred_Im=pred.imag,int_kappa2=k2,proj_length=Lp,min_proj_speed=(dsp/ds).min(),planar=bool(np.allclose(r[:,2],0))))
    shapes[name]=r[::300].tolist()
d5=pd.DataFrame(rows); d5.to_csv(D+'curves.csv',index=False); json.dump(shapes,open(D+'curves_shapes.json','w'))
print(d5.round(4).to_string(index=False)); print('total',round(time.time()-t0))
