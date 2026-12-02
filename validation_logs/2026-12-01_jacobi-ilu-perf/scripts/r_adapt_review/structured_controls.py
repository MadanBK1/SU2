#!/usr/bin/env python3
"""Controlled topology-only or wall-spacing-only changes to cylinder O-grid."""
import argparse
from pathlib import Path
import numpy as np
from structured_r_adapt import read_structured,write_mesh,quality,ray_parameters


def redistribute_wall(P,K,first_scale,max_growth=1.5):
    """Redistribute K radial intervals, keeping row K and all outer nodes fixed.
    Outlet rays fixed; taper spacing change near them. Geometric spacing per ray.
    Does not automatically locate the thermal boundary layer or vary layer count.
    """
    nj,ni,_=P.shape
    if not (2<=K<nj-1 and 0<first_scale<=1 and max_growth>1): raise ValueError('invalid controls')
    t,L=ray_parameters(P,P)
    i=np.arange(ni); taper=np.minimum(1.,np.minimum(i,ni-1-i)/max(2,.05*(ni-1)))
    taper=taper*taper*(3-2*taper)
    Q=P.copy(); d=P[-1]-P[0]
    k=np.arange(K,dtype=float)
    for col in range(1,ni-1):
        D=t[K,col]; first=t[1,col]*first_scale
        if first<=0 or K*first>D: raise ValueError('monotone geometric spacing infeasible')
        a,b=0.,np.log(max_growth)
        if first*np.exp(b*k).sum()<D: raise ValueError('requested first spacing incompatible with growth limit')
        for _ in range(70):
            mid=.5*(a+b)
            if first*np.exp(mid*k).sum()<D: a=mid
            else: b=mid
        widths=first*np.exp(.5*(a+b)*k)
        s=np.r_[0.,np.cumsum(widths)]; s*=D/s[-1]
        new=t[:K+1,col]+taper[col]*(s-t[:K+1,col])
        Q[1:K,col]=P[0,col]+new[1:K,None]*d[col]
    q,g,A=quality(Q); q0,g0,A0=quality(P)
    if q<=0 or q<.5*q0 or g>max(max_growth,1.05*g0) or abs(A-A0)>1e-9*abs(A0):
        raise ValueError('wall redistribution violates quality limits')
    return Q,{'first_spacing_center_m':float(np.linalg.norm(Q[1,ni//2]-Q[0,ni//2])),
              'min_scaled_corner_jacobian':q,'max_radial_spacing_ratio':g,'area_relative_change':(A-A0)/A0}


def split_outer(src,dst,ni,nj,K,mode):
    if not 0<=K<nj-1: raise ValueError('invalid number of preserved layers')
    P,lines,pi=read_structured(src,ni,nj)
    ei=next(i for i,s in enumerate(lines) if s.partition('=')[0].strip()=='NELEM')
    ne=(ni-1)*(nj-1); new=[]
    for j in range(nj-1):
        for i in range(ni-1):
            a=j*ni+i; b=a+ni; c=b+1; d=a+1
            if j<K: new.append((9,a,b,c,d))
            elif mode=='forward' or (mode=='alternating' and (i+j)%2==0): new.extend([(5,a,b,c),(5,a,c,d)])
            else: new.extend([(5,a,b,d),(5,b,c,d)])
    path=Path(dst)
    with path.open('x') as f:
        f.writelines(lines[:ei]); f.write(f'NELEM= {len(new)}\n')
        for idx,e in enumerate(new): f.write(' '.join(map(str,(*e,idx)))+'\n')
        f.writelines(lines[ei+1+ne:])
    return len(new)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['split','wall']); p.add_argument('mesh'); p.add_argument('out')
    p.add_argument('--ni',type=int,required=True); p.add_argument('--nj',type=int,required=True)
    p.add_argument('--layers',type=int,default=45); p.add_argument('--diagonal',choices=['forward','backward','alternating'],default='forward')
    p.add_argument('--first-scale',type=float,default=.5); p.add_argument('--max-growth',type=float,default=1.5)
    a=p.parse_args()
    if a.mode=='split': print('elements:',split_outer(a.mesh,a.out,a.ni,a.nj,a.layers,a.diagonal))
    else:
        P,lines,pi=read_structured(a.mesh,a.ni,a.nj)
        Q,stats=redistribute_wall(P,a.layers,a.first_scale,a.max_growth)
        write_mesh(a.out,Q,lines,pi); print(stats)

if __name__=='__main__': main()
