#!/usr/bin/env python3
"""Fixed-connectivity r-adaptation for make_cylinder_mesh_ext.py O-grids.

Run beside su2_mmg_adapt.py (uses its raw VTU reader). No SU2 source changes.
Preserves the original wall, farfield, outlet coordinates and first K rows.
This is an experimental feature-based monitor, not a truncation-error estimator.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile
import numpy as np


def read_structured(path, ni, nj):
    lines = Path(path).read_text().splitlines(keepends=True)
    def section(key):
        hits = [(i, int(s.split('=', 1)[1].split()[0])) for i,s in enumerate(lines)
                if s.partition('=')[0].strip() == key]
        if len(hits) != 1:
            raise ValueError(f'expected one {key} section')
        return hits[0]
    _, dim = section('NDIME')
    ei, ne = section('NELEM')
    pi, np_ = section('NPOIN')
    if dim != 2 or np_ != ni*nj or ne != (ni-1)*(nj-1):
        raise ValueError('not the specified structured 2-D grid')
    rows = [s.split() for s in lines[pi+1:pi+1+np_]]
    if any(len(r) not in (2,3) for r in rows):
        raise ValueError('unexpected NPOIN record')
    if any(len(r)==3 and int(r[2])!=i for i,r in enumerate(rows)):
        raise ValueError('point IDs do not match generator ordering')
    P = np.array([[float(r[0]),float(r[1])] for r in rows]).reshape(nj,ni,2)
    if not np.isfinite(P).all(): raise ValueError('nonfinite mesh coordinates')
    q = np.arange(np_).reshape(nj,ni)
    expected = np.stack([q[:-1,:-1],q[1:,:-1],q[1:,1:],q[:-1,1:]],axis=-1).reshape(-1,4)
    records = [s.split() for s in lines[ei+1:ei+1+ne]]
    if any(len(r) not in (5,6) or r[0]!='9' for r in records):
        raise ValueError('r-adaptation requires the generator quad connectivity')
    actual = np.array([[int(v) for v in r[1:5]] for r in records])
    # Strict ordering deliberately matches make_cylinder_mesh_ext.py.
    if not np.array_equal(actual, expected): raise ValueError('quad connectivity/order differs from generator')
    return P, lines, pi


def ray_parameters(P, base):
    start, end = base[0],base[-1]
    d = end-start
    L = np.linalg.norm(d,axis=1)
    if (L<=0).any(): raise ValueError('degenerate grid ray')
    t = np.sum((P-start)*d,axis=-1)/L**2
    projected = start[None]+t[:,:,None]*d[None]
    if not np.allclose(projected,P,rtol=0,atol=1e-10):
        raise ValueError('mesh does not lie on original straight generator rays')
    if np.min(np.diff(t,axis=0))<=0: raise ValueError('nonmonotone ray nodes')
    if not np.allclose(t[[0,-1]],np.array([[0.],[1.]]),rtol=0,atol=1e-10):
        raise ValueError('wall or farfield moved')
    return t,L


def quality(P):
    q = np.stack([P[:-1,:-1],P[1:,:-1],P[1:,1:],P[:-1,1:]],axis=2)
    e = np.roll(q,-1,axis=2)-q
    en = np.roll(e,-1,axis=2)
    cross = e[...,0]*en[...,1]-e[...,1]*en[...,0]
    den = np.linalg.norm(e,axis=-1)*np.linalg.norm(en,axis=-1)
    if np.any(den<=0): return -np.inf,np.inf,0.
    # signed scaled corner Jacobian and physical radial spacing variation
    scaled = float(np.min(cross/den))
    ds = np.linalg.norm(np.diff(P,axis=0),axis=-1)
    if np.any(ds<=0): return -np.inf,np.inf,0.
    rat = ds[1:]/ds[:-1]
    growth = float(max(np.max(rat),np.max(1/rat)))
    qnext=np.roll(q,-1,axis=2)
    area=.5*np.sum(q[...,0]*qnext[...,1]-q[...,1]*qnext[...,0],axis=2)
    return scaled,growth,float(np.sum(area))


def smooth_valid(x, valid, passes=4):
    x=np.where(valid,x,0.).astype(float)
    for _ in range(passes):
        # Only smooth over detected columns. No extrapolation into shock-free regions.
        v=np.pad(valid.astype(float),1,mode='edge')
        z=np.pad(x,1,mode='edge')
        den=v[:-2]+2*v[1:-1]+v[2:]
        x=np.where(valid,(z[:-2]+2*z[1:-1]+z[2:])/np.maximum(den,1.),0.)
    return x


def detect_shock(t,L,field,K,width,min_jump,direction):
    nj,ni=t.shape
    scale=float(np.ptp(field))
    if not np.isfinite(field).all() or scale<=0: raise ValueError('invalid or constant shock sensor')
    f=(field-field.min())/scale
    s=t*L[None]
    peak=np.zeros(ni); ok=np.zeros(ni,dtype=bool)
    for i in range(ni):
        x=s[:,i]; y=f[:,i]
        g=direction*np.gradient(y,x,edge_order=2)
        g=np.convolve(np.pad(g,1,mode='edge'),[.25,.5,.25],mode='valid')
        # Exclude artificial layer interface and farfield endpoint.
        ids=np.arange(K+2,nj-2)
        if not len(ids): continue
        j=ids[np.argmax(g[ids])]
        window=max(2*width, 2*max(x[j]-x[j-1],x[j+1]-x[j]))
        a,b=x[j]-window,x[j]+window
        if a<x[K] or b>x[-1] or g[j]<=0: continue
        jump=direction*(np.interp(b,x,y)-np.interp(a,x,y))
        if jump<min_jump: continue
        peak[i]=x[j]/L[i]; ok[i]=True
    peak=smooth_valid(peak,ok)
    return peak,ok


def adapt(base,current,field,K=45,width=.002,shock_fraction=.18,layer_fraction=.18,
          relaxation=.6,min_jump=.05,direction=1,max_growth=1.5,min_jac=.15):
    nj,ni,_=base.shape
    if current.shape!=base.shape or field.shape!=(nj,ni): raise ValueError('shape mismatch')
    if not (0<=K<nj-5 and width>0 and 0<relaxation<=1 and 0<min_jump<1
            and shock_fraction>=0 and layer_fraction>=0 and shock_fraction+layer_fraction<1
            and direction in (-1,1) and max_growth>1 and 0<min_jac<1): raise ValueError('invalid adaptation controls')
    if not np.allclose(current[:K+1],base[:K+1],atol=1e-10,rtol=0): raise ValueError('preserved rows differ')
    if not np.allclose(current[:,[0,-1]],base[:,[0,-1]],atol=1e-10,rtol=0): raise ValueError('outlet rays differ')
    t0,L=ray_parameters(base,base); tc,_=ray_parameters(current,base)
    peak,ok=detect_shock(tc,L,field,K,width,min_jump,direction)
    if not ok.any(): raise ValueError('no credible shock detected outside the preserved layer')
    target=tc.copy()
    rank=np.linspace(0,1,nj-K)
    # Smooth lateral transition to the fixed outlet rays (no imposed flow symmetry).
    ids=np.arange(ni); taper=np.minimum(1.,np.minimum(ids,ni-1-ids)/max(2,.05*(ni-1)))
    taper=taper*taper*(3-2*taper)
    # Blend monitor CDFs, each normalized independently: baseline + shock + post-shock.
    for i in range(1,ni-1):
        if not ok[i]: continue
        a=t0[K,i]; b=1.; center=peak[i]
        if not a<center<b: continue
        grid=np.unique(np.r_[np.linspace(a,b,4097),t0[K:,i]])
        F0=np.interp(grid,t0[K:,i],rank)
        gaussian=np.exp(-.5*((grid-center)*L[i]/width)**2)
        Fs=np.r_[0.,np.cumsum(.5*(gaussian[:-1]+gaussian[1:])*np.diff(grid))]
        if Fs[-1]<=0: continue
        Fs/=Fs[-1]
        # Uniform physical spacing in the subsonic/shock-layer proxy, not a Mach<1 classification.
        Fl=np.clip((grid-a)/(center-a),0,1)
        F=(1-shock_fraction-layer_fraction)*F0+shock_fraction*Fs+layer_fraction*Fl
        desired=np.interp(rank,F,grid)
        target[K:,i]=t0[K:,i]+taper[i]*(desired-t0[K:,i])
    # Light lateral smoothing of displacement within detected columns only.
    disp=target-t0
    for j in range(K+1,nj-1):
        disp[j]=smooth_valid(disp[j],ok,passes=2)
    disp[:,[0,-1]]=0.; disp[:K+1]=0.; disp[-1]=0.
    target=t0+disp
    q0,g0,A0=quality(base)
    if not np.isfinite(q0) or q0<=0: raise ValueError('invalid baseline grid')
    qlim=min(min_jac,.95*q0); glim=max(max_growth,1.05*g0)
    # Backtrack the update instead of accepting inverted/skewed cells or abrupt radial grading.
    alpha=relaxation
    while alpha>=1e-4:
        t=tc+alpha*(target-tc)
        P=base[0][None]+t[:,:,None]*(base[-1]-base[0])[None]
        P[:K+1]=base[:K+1]; P[-1]=base[-1]; P[:,[0,-1]]=base[:,[0,-1]]
        q,g,A=quality(P)
        if q>=qlim and g<=glim and abs(A-A0)<=1e-9*abs(A0) and np.min(np.diff(t,axis=0))>0:
            move=float(np.max(np.linalg.norm(P-current,axis=-1)))
            if move<=1e-12: raise ValueError('adaptation produced no meaningful node motion')
            return P,{'detected_columns':int(ok.sum()),'total_columns':ni,'accepted_relaxation':alpha,
                      'max_displacement_m':move,'min_scaled_corner_jacobian':q,'max_radial_spacing_ratio':g,
                      'area_relative_change':float((A-A0)/A0),'baseline_min_scaled_corner_jacobian':q0,
                      'baseline_max_radial_spacing_ratio':g0}
        alpha*=.5
    raise ValueError('no acceptable r-adaptation step; keep last accepted mesh')


def write_mesh(path,P,lines,pi):
    path=Path(path)
    if path.exists(): raise FileExistsError(f'refusing to overwrite {path}')
    with tempfile.NamedTemporaryFile('w',dir=path.parent,prefix=path.name+'.',delete=False) as f:
        tmp=f.name
        f.writelines(lines[:pi+1])
        for k,(x,y) in enumerate(P.reshape(-1,2)): f.write(f'{x:.16e} {y:.16e} {k}\n')
        f.writelines(lines[pi+1+P.shape[0]*P.shape[1]:])
    os.replace(tmp,path)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mesh'); ap.add_argument('vtu'); ap.add_argument('out'); ap.add_argument('--base',required=True)
    ap.add_argument('--ni',type=int,required=True); ap.add_argument('--nj',type=int,required=True)
    ap.add_argument('--layers',type=int,default=45); ap.add_argument('--field',default='Mach')
    ap.add_argument('--direction',type=int,choices=[-1,1],default=1)
    ap.add_argument('--width',type=float,default=.002,help='physical shock monitor width, m')
    ap.add_argument('--shock-fraction',type=float,default=.18); ap.add_argument('--layer-fraction',type=float,default=.18)
    ap.add_argument('--relaxation',type=float,default=.6); ap.add_argument('--min-jump',type=float,default=.05)
    ap.add_argument('--max-growth',type=float,default=1.5); ap.add_argument('--min-jac',type=float,default=.15)
    a=ap.parse_args()
    from su2_mmg_adapt import read_vtu
    from adapt_checks import check_vtu_matches_mesh
    base,_,_=read_structured(a.base,a.ni,a.nj)
    P,lines,pi=read_structured(a.mesh,a.ni,a.nj)
    vp,vf=read_vtu(a.vtu)
    check_vtu_matches_mesh(P.reshape(-1,2),vp)
    if a.field not in vf: raise ValueError(f'missing field {a.field}; available {list(vf)}')
    f=np.asarray(vf[a.field],float)
    if f.shape!=(a.ni*a.nj,): raise ValueError('shock sensor must be a scalar point field')
    new,stats=adapt(base,P,f.reshape(a.nj,a.ni),a.layers,a.width,a.shock_fraction,a.layer_fraction,
                    a.relaxation,a.min_jump,a.direction,a.max_growth,a.min_jac)
    write_mesh(a.out,new,lines,pi)
    print(json.dumps(stats,indent=2)); print('wrote',a.out)

if __name__=='__main__': main()
