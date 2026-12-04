"""Spherical induction solver v1.0: polynomial Galerkin weak formulation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['NUMEXPR_NUM_THREADS']='1'
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import eval_jacobi,lpmv,gammaln
from scipy.sparse.linalg import LinearOperator,eigs
from time import perf_counter
V=4*np.pi/3

def jp(n,a,b,r,d=0):
 if n<d:return np.zeros_like(r)
 z=1
 for k in range(d):z*=.5*(n+a+b+1+k)
 return z*eval_jacobi(n-d,a+d,b+d,2*r*r-1)

def radial(n,l,kind,r):
 if kind=='ut':cs=[1,-1];ns=[n,n-1];a=0
 elif kind=='up':cs=[2*l+4*n+1,-2*(2*l+4*n+3),2*l+4*n+5];ns=[n+1,n,n-1];a=0
 elif kind=='bt':
  # (1-r^2) times a Jacobi polynomial
  k=n-1;a=2;b=l+.5
  j,jx,jxx=(jp(k,a,b,r,d) for d in range(3))
  z=(1-r*r)*j
  zr=-2*r*j+4*r*(1-r*r)*jx
  zrr=-2*j+(4-20*r*r)*jx+16*r*r*(1-r*r)*jxx
  f=r**(l+1)*z
  fp=(l+1)*r**l*z+r**(l+1)*zr
  fpp=l*(l+1)*r**(l-1)*z+2*(l+1)*r**l*zr+r**(l+1)*zrr
  return f,fp,-fpp+l*(l+1)*f/r**2
 elif kind=='bp':cs=[(2*n-1)*(n+l),-(2*n+1)*(n+l+1)];ns=[n,n-1];a=0
 else:raise ValueError(kind)
 z,zx,zxx=(sum(c*jp(k,a,l+.5,r,d) for c,k in zip(cs,ns)) for d in range(3))
 f=r**(l+1)*z
 fp=(l+1)*r**l*z+4*r**(l+2)*zx
 fpp=l*(l+1)*r**(l-1)*z+4*(2*l+3)*r**(l+1)*zx+16*r**(l+3)*zxx
 return f,fp,-fpp+l*(l+1)*f/r**2

class Angular:
 def __init__(self,L,nt,np_):
  self.L=L;self.H=L*(L+2);self.nt=nt;self.np=np_
  x,w=leggauss(nt);self.x=x;self.w=w
  st=np.sqrt(1-x*x);self.table=[]
  for m in range(L+1):
   ls=np.arange(max(1,m),L+1)
   norm=np.exp(.5*(np.log((2*ls+1)/(4*np.pi))+gammaln(ls-m+1)-gammaln(ls+m+1)))
   p=np.array([lpmv(m,int(l),x) for l in ls])
   pm=np.array([lpmv(m,int(l)-1,x) if l>m else np.zeros_like(x) for l in ls])
   dy=(ls[:,None]*x*p-(ls+m)[:,None]*pm)/st
   p*=norm[:,None];dy*=norm[:,None];q=m*p/st
   idxc=ls*ls-1+(0 if m==0 else 2*m-1)
   idxs=ls*ls-1+2*m
   self.table.append((idxc,idxs,p,dy,q))
 def synth(self,a,kind=0):
  ft=np.zeros((a.shape[0],self.nt,self.np),complex)
  for m,(ic,iss,p,d,q) in enumerate(self.table):
   mat=(p,d,q)[kind]
   if m==0:
    if kind!=2:ft[:,:,0]=a[:,ic]@mat
   else:
    cp=(a[:,ic]-1j*a[:,iss])/np.sqrt(2)
    cm=(a[:,ic]+1j*a[:,iss])/np.sqrt(2)
    ft[:,:,m]=(cp@mat)*(1j if kind==2 else 1)
    ft[:,:,-m]=(cm@mat)*(-1j if kind==2 else 1)
  return np.fft.ifft(ft,axis=2)*self.np
 def analyze(self,f,kind=0):
  ft=np.fft.fft(f,axis=2)*(2*np.pi/self.np)
  a=np.zeros((f.shape[0],self.H),complex)
  for m,(ic,iss,p,d,q) in enumerate(self.table):
   mat=(p,d,q)[kind]*self.w
   if m==0:
    if kind!=2:a[:,ic]=ft[:,:,0]@mat.T
   else:
    c=(ft[:,:,m]+ft[:,:,-m])/np.sqrt(2)
    s=(ft[:,:,-m]-ft[:,:,m])/(1j*np.sqrt(2))
    a[:,ic]=(c if kind!=2 else -s)@mat.T
    a[:,iss]=(s if kind!=2 else c)@mat.T
  return a

class Solver:
 def __init__(self,N,L,nr=None,nt=None,np_=None):
  self.N=N;self.L=L;self.H=L*(L+2);self.dim=2*N*self.H
  nr=nr or 3*(N+L//2)+8
  x,w=leggauss(nr);self.r=(x+1)/2;self.w=w/2;self.nr=nr
  self.angular=Angular(L,nt or (2*L+3),np_ or (4*L+6))
  self.basis={};self.diff={}
  for l in range(1,L+1):
   ll=l*(l+1)
   for kind in ('ut','up','bt','bp'):
    raw=np.array([radial(n,l,kind,self.r) for n in range(1,N+1)])
    f,fp,df=raw.transpose(1,0,2)
    if kind=='ut':norm2=ll*((ll*f*f/self.r**2+fp*fp)@self.w)/V
    elif kind=='up':norm2=ll*((df*df)@self.w)/V
    elif kind=='bt':norm2=ll*((f*f)@self.w)/V
    else:norm2=ll*((ll*f*f/self.r**2+fp*fp)@self.w)/V
    raw/=np.sqrt(norm2)[:,None,None]
    self.basis[l,kind]=raw
   t=self.basis[l,'bt'];s=self.basis[l,'bp']
   dt=-ll*((t[:,1]*self.w)@t[:,1].T+ll*(t[:,0]*self.w/self.r**2)@t[:,0].T)/V
   dp=-ll*(s[:,2]*self.w)@s[:,2].T/V
   self.diff[l,0]=dt;self.diff[l,1]=dp
  self.u=None
 def synth(self,c,velocity=False):
  c=np.asarray(c).reshape(2,self.H,self.N)
  amps=np.zeros((3,self.nr,self.H),complex)
  for l in range(1,self.L+1):
   sl=slice(l*l-1,(l+1)**2-1);ll=l*(l+1)
   t=self.basis[l,'ut' if velocity else 'bt']
   p=self.basis[l,'up' if velocity else 'bp']
   amps[0,:,sl]=(c[1,sl]@(ll*p[:,0]/self.r**2)).T
   amps[1,:,sl]=(c[1,sl]@(p[:,1]/self.r)).T
   amps[2,:,sl]=(c[0,sl]@(t[:,0]/self.r)).T
  ag=self.angular
  return np.array([ag.synth(amps[0]),ag.synth(amps[1],1)+ag.synth(amps[2],2),ag.synth(amps[1],2)-ag.synth(amps[2],1)])
 def induction(self,c):
  b=self.synth(c)
  u=self.u
  f=np.array([u[1]*b[2]-u[2]*b[1],u[2]*b[0]-u[0]*b[2],u[0]*b[1]-u[1]*b[0]])
  ag=self.angular
  fy=ag.analyze(f[0]);fg=ag.analyze(f[1],1)+ag.analyze(f[2],2)
  ft=ag.analyze(f[1],2)-ag.analyze(f[2],1)
  out=np.zeros((2,self.H,self.N),complex)
  wr=self.w*self.r**2/V
  for l in range(1,self.L+1):
   sl=slice(l*l-1,(l+1)**2-1);ll=l*(l+1)
   t=self.basis[l,'bt'];p=self.basis[l,'bp']
   out[0,sl]=fy[:,sl].T@(ll*t[:,0]*wr/self.r**2).T+fg[:,sl].T@(t[:,1]*wr/self.r).T
   out[1,sl]=ft[:,sl].T@(p[:,2]*wr/self.r).T
  return out.ravel()
 def diffusion(self,c):
  c=np.asarray(c).reshape(2,self.H,self.N);out=np.empty_like(c)
  for l in range(1,self.L+1):
   sl=slice(l*l-1,(l+1)**2-1)
   for k in (0,1):out[k,sl]=c[k,sl]@self.diff[l,k].T
  return out.ravel()
 def curl_synth(self,c):
  c=np.asarray(c).reshape(2,self.H,self.N)
  amps=np.zeros((3,self.nr,self.H),complex)
  for l in range(1,self.L+1):
   sl=slice(l*l-1,(l+1)**2-1);ll=l*(l+1)
   t=self.basis[l,'bt'];p=self.basis[l,'bp']
   amps[0,:,sl]=(c[0,sl]@(ll*t[:,0]/self.r**2)).T
   amps[1,:,sl]=(c[0,sl]@(t[:,1]/self.r)).T
   amps[2,:,sl]=(c[1,sl]@(p[:,2]/self.r)).T
  ag=self.angular
  return np.array([ag.synth(amps[0]),ag.synth(amps[1],1)+ag.synth(amps[2],2),ag.synth(amps[1],2)-ag.synth(amps[2],1)])

 def induction_adjoint(self,c):
  curl=self.curl_synth(c);u=self.u
  f=np.cross(curl,np.conj(u),axisa=0,axisb=0,axisc=0)
  ag=self.angular
  fy=ag.analyze(f[0]);fg=ag.analyze(f[1],1)+ag.analyze(f[2],2)
  ft=ag.analyze(f[1],2)-ag.analyze(f[2],1)
  out=np.zeros((2,self.H,self.N),complex);wr=self.w*self.r**2/(4*np.pi/3)
  for l in range(1,self.L+1):
   sl=slice(l*l-1,(l+1)**2-1);ll=l*(l+1)
   t=self.basis[l,'bt'];p=self.basis[l,'bp']
   out[0,sl]=ft[:,sl].T@(t[:,0]*wr/self.r).T
   out[1,sl]=fy[:,sl].T@(ll*p[:,0]*wr/self.r**2).T+fg[:,sl].T@(p[:,1]*wr/self.r).T
  return out.ravel()
 def set_velocity(self,c):
  self.u=self.synth(c,True).real
 def operator(self,Rm):
  return LinearOperator((self.dim,self.dim),matvec=lambda x:self.diffusion(x)+Rm*self.induction(x),dtype=complex)
 def eigen(self,Rm,v0=None,tol=1e-7,maxiter=1000,k=2):
  return eigs(self.operator(Rm),k=k,which='LR',v0=v0,tol=tol,maxiter=maxiter,ncv=40)

SOLVER_VERSION='sphere-induction-1.0'
RESOLUTIONS=((16,32),(20,40))
GROWTH=1e-5
CONVERGENCE_TOL=2e-4
NUMERICAL_ALLOWANCE=5e-4
RESIDUAL_TOL=1e-7
MAX_ACTIONS=560
CONDITION_CAP=100.
SLOPE_FLOOR=1e-4
EIGENVALUE_ERROR_TOL=5e-5
GROWTH_ERROR_TOL=GROWTH/10

class NumericalFailure(ValueError):pass

def embed(c,oldN,oldL,N,L):
 a=np.asarray(c).reshape(2,oldL*(oldL+2),oldN)
 out=np.zeros((2,L*(L+2),N),dtype=a.dtype)
 h=min(oldL*(oldL+2),L*(L+2));n=min(oldN,N)
 out[:,:h,:n]=a[:,:h,:n]
 return out.ravel()

def stationary(s,u,seed=None):
 """Solve (gamma I - diffusion)^(-1) induction B = nu B, Rm=1/nu."""
 s.set_velocity(u)
 inverse={key:np.linalg.inv(GROWTH*np.eye(s.N)-d) for key,d in s.diff.items()}
 count=0
 def inv(v):
  z=np.asarray(v).reshape(2,s.H,s.N);out=np.empty_like(z)
  for l in range(1,s.L+1):
   sl=slice(l*l-1,(l+1)**2-1)
   for k in (0,1):out[k,sl]=z[k,sl]@inverse[l,k].T
  return out.ravel()
 def count_action():
  nonlocal count
  count+=1
  if count>MAX_ACTIONS:raise NumericalFailure('eigeniteration action budget exhausted')
 def mv(v):
  count_action()
  return inv(s.induction(v))
 def dual_mv(v):
  count_action()
  return s.induction_adjoint(inv(v))
 if seed is None:seed=np.random.default_rng(19260817).normal(size=s.dim)
 op=LinearOperator((s.dim,s.dim),matvec=mv,dtype=complex)
 try:values,vectors=eigs(op,k=1,which='LR',v0=seed,tol=2e-10,maxiter=35,ncv=16)
 except NumericalFailure:raise
 except Exception as exc:raise NumericalFailure('stationary eigeniteration did not converge') from exc
 nu=values[0];b=vectors[:,0]
 if nu.real<=0 or abs(nu.imag)>1e-9 or not np.isfinite(nu):
  raise NumericalFailure('no real positive stationary branch was recovered')
 rm=float((1/nu).real)
 if not 1<=rm<=500:raise NumericalFailure('recovered stationary threshold is outside [1,500]')
 b/=np.linalg.norm(b)
 residual=float(np.linalg.norm(s.diffusion(b)+rm*s.induction(b)-GROWTH*b))
 if not np.isfinite(residual) or residual>RESIDUAL_TOL:
  raise NumericalFailure('physical eigenpair residual exceeds tolerance')
 dual=LinearOperator((s.dim,s.dim),matvec=dual_mv,dtype=complex)
 try:left_values,left_vectors=eigs(dual,k=1,which='LR',v0=b,tol=2e-11,maxiter=35,ncv=16)
 except NumericalFailure:raise
 except Exception as exc:raise NumericalFailure('adjoint eigeniteration did not converge') from exc
 if not np.isfinite(left_values[0]) or abs(left_values[0]-nu.conjugate())>1e-10:
  raise NumericalFailure('adjoint solver recovered a different eigenbranch')
 left=inv(left_vectors[:,0]);left/=np.linalg.norm(left)
 overlap=np.vdot(left,b)
 condition=1/abs(overlap) if abs(overlap)>0 else float('inf')
 left_residual=float(np.linalg.norm(s.diffusion(left)+rm*s.induction_adjoint(left)-GROWTH*left))
 slope=np.vdot(left,s.induction(b))/overlap if abs(overlap)>0 else 0j
 error=condition*(residual+left_residual)/abs(slope) if abs(slope)>0 else float('inf')
 if not np.isfinite(condition) or condition>CONDITION_CAP:
  raise NumericalFailure('magnetic eigenvalue is too ill-conditioned')
 if not all(np.isfinite(x) for x in (left_residual,slope,error)) or left_residual>RESIDUAL_TOL or abs(slope)<SLOPE_FLOOR or error>EIGENVALUE_ERROR_TOL or condition*(residual+left_residual)>GROWTH_ERROR_TOL:
  raise NumericalFailure('adjoint residual or residual-to-Rm error estimate exceeds tolerance')
 return {'N':s.N,'L':s.L,'Rm':rm,'growth':GROWTH,'residual':residual,
         'adjoint_residual':left_residual,'eigenvalue_condition':float(condition),
         'growth_slope':float(slope.real),'eigenvalue_error_estimate':float(error),
         'growth_error_estimate':float(condition*(residual+left_residual)),
         'actions':count},b

def evaluate(c,N,L):
 results=[];seed=None;old=None
 for n,l in RESOLUTIONS:
  s=Solver(n,l)
  u=embed(c,N,L,n,l)
  if seed is not None:seed=embed(seed,old[0],old[1],n,l)
  result,seed=stationary(s,u,seed)
  results.append(result);old=(n,l)
  del s
 delta=abs(results[0]['Rm']-results[1]['Rm'])
 if delta>CONVERGENCE_TOL:raise NumericalFailure('magnetic resolutions disagree beyond 0.0002')
 return {'resolutions':results,'difference':delta,'Rm_worst':max(x['Rm'] for x in results),'Rm_safe':max(x['Rm'] for x in results)+NUMERICAL_ALLOWANCE,'numerical_allowance':NUMERICAL_ALLOWANCE,'solver_version':SOLVER_VERSION}
