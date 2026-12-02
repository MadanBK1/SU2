"""Regularized 2-D Lp Hessian metric, with bracketed complexity scaling.
Input: combined symmetric PSD Hessian (N,2,2), nodal lumped areas.
The Lp metric is an interpolation metric, not a PDE error estimator.
"""
import numpy as np


def metric_from_hessian(H,vol,target,hmin,hmax,aniso,p=np.inf,relative_floor=1e-8):
    H=np.asarray(H,float); vol=np.asarray(vol,float)
    if H.ndim!=3 or H.shape[1:]!=(2,2) or vol.shape!=(len(H),): raise ValueError('shape mismatch')
    if not np.isfinite(H).all() or not np.isfinite(vol).all() or (vol<=0).any(): raise ValueError('invalid metric input')
    if not (np.isfinite(target) and target>0 and 0<hmin<=hmax and np.isfinite(hmax) and np.isfinite(aniso) and aniso>=1 and 0<relative_floor<1 and (p>=1)):
        raise ValueError('invalid metric parameters')
    lam,R=np.linalg.eigh(.5*(H+H.swapaxes(1,2)))
    peak=float(np.max(lam))
    if peak<=0 or np.min(lam)<-1e-10*peak: raise ValueError('combined Hessian must be nonzero PSD')
    # Normalize by a common scale for conditioning; global scale is solved below.
    # Floor before determinant, so a rank-one shock Hessian is well defined.
    lam=np.maximum(lam/peak,relative_floor)
    exponent=0. if np.isinf(p) else -1./(2*p+2)
    loglam=np.log(lam)+exponent*np.log(lam).sum(axis=1,keepdims=True)
    lo,hi=1/hmax**2,1/hmin**2
    area=float(vol.sum()); minC,maxC=area*lo,area*hi
    if target<minC*(1-1e-10) or target>maxC*(1+1e-10): raise ValueError(f'complexity target infeasible [{minC:g},{maxC:g}]')
    def sizes(logc):
        L=np.exp(np.clip(loglam+logc,np.log(lo),np.log(hi)))
        L[:,0]=np.maximum(L[:,0],L[:,1]/aniso**2)
        return L
    def complexity(L): return float(np.dot(np.sqrt(L[:,0]*L[:,1]),vol))
    a=np.log(lo)-np.max(loglam)-2; b=np.log(hi)-np.min(loglam)+2
    for _ in range(90):
        mid=.5*(a+b); L=sizes(mid); C=complexity(L)
        if abs(C-target)<=1e-6*target: break
        if C<target: a=mid
        else: b=mid
    if abs(C-target)>1e-6*target: raise ValueError('complexity solve did not converge')
    M=np.einsum('nij,nj,nkj->nik',R,L,R)
    return np.stack([M[:,0,0],M[:,0,1],M[:,1,1]],axis=1),C
