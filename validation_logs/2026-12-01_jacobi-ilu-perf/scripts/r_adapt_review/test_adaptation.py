import unittest
import tempfile
from pathlib import Path
import numpy as np
from structured_r_adapt import adapt,quality,read_structured,write_mesh,ray_parameters
from metric_lp import metric_from_hessian
from structured_controls import redistribute_wall,split_outer


def grid(ni=81,nj=101):
    th=np.linspace(np.deg2rad(70),np.deg2rad(290),ni)
    w=.05*np.stack([np.cos(th),np.sin(th)],axis=1)
    o=np.stack([.15*np.cos(th),.4*np.sin(th)],axis=1)
    eta=np.linspace(0,1,nj)
    s=1-np.tanh(2.5*(1-eta))/np.tanh(2.5)
    return w[None]+s[:,None,None]*(o-w)[None]

class TestAdapt(unittest.TestCase):
    def test_r(self):
        P=grid(); t,L=ray_parameters(P,P)
        center=.35+.04*np.cos(np.linspace(-np.pi,np.pi,P.shape[1]))
        f=1.5*(1+np.tanh((t-center[None])*L[None]/.002))
        Q,stats=adapt(P,P,f,K=15)
        self.assertTrue(np.array_equal(Q[:16],P[:16])); self.assertTrue(np.array_equal(Q[-1],P[-1]))
        self.assertTrue(np.array_equal(Q[:,[0,-1]],P[:,[0,-1]])); self.assertGreater(quality(Q)[0],0)
        self.assertGreater(stats['detected_columns'],0); self.assertGreater(stats['max_displacement_m'],0)
        j=P.shape[1]//2
        tt,_=ray_parameters(Q,P)
        count=lambda x: np.sum(np.abs((x[:,j]-center[j])*L[j])<.004)
        self.assertGreater(count(tt),count(t))
        self.assertAlmostEqual(stats['area_relative_change'],0,places=10)
        print('Synthetic r-adaptation:',stats,'shock band count',count(t),'->',count(tt))
        f2=1.5*(1+np.tanh((tt-center[None])*L[None]/.002))
        R,_=adapt(P,Q,f2,K=15)
        self.assertTrue(np.array_equal(R[:16],P[:16]))
    def test_wall(self):
        P=grid(); Q,stats=redistribute_wall(P,15,.5)
        self.assertTrue(np.array_equal(Q[15:],P[15:]))
        self.assertTrue(np.array_equal(Q[:,[0,-1]],P[:,[0,-1]]))
        self.assertAlmostEqual(np.linalg.norm(Q[1,40]-Q[0,40])/np.linalg.norm(P[1,40]-P[0,40]),.5,places=10)
        self.assertGreater(quality(Q)[0],0)
    def test_constant(self):
        P=grid()
        with self.assertRaises(ValueError): adapt(P,P,np.ones(P.shape[:2]),K=15)
    def test_metric(self):
        H=np.array([[[1.,0],[0,100]],[[1.,0],[0,1]],[[0.,0],[0,0]]]); v=np.full(3,.1)
        for p in [1,2,np.inf]:
            m,C=metric_from_hessian(H,v,1000,1e-3,.1,5,p)
            M=np.stack([m[:,[0,1]],m[:,[1,2]]],axis=1)
            eig=np.linalg.eigvalsh(M)
            self.assertTrue(np.all(eig>0)); self.assertLessEqual(np.max(eig[:,1]/eig[:,0]),25+1e-9)
            self.assertAlmostEqual(C/1000,1,places=5)
        with self.assertRaises(ValueError): metric_from_hessian(H,v,1,1e-3,.1,5)
    def test_io(self):
        P=grid(9,11); nj,ni,_=P.shape
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/'in.su2'; out=Path(d)/'out.su2'
            with src.open('w') as f:
                f.write(f'NDIME= 2\nNELEM= {(ni-1)*(nj-1)}\n')
                for j in range(nj-1):
                    for i in range(ni-1):
                        n=j*ni+i; f.write(f'9 {n} {n+ni} {n+ni+1} {n+1}\n')
                f.write(f'NPOIN= {ni*nj}\n')
                for i,(x,y) in enumerate(P.reshape(-1,2)): f.write(f'{x:.16e} {y:.16e} {i}\n')
                f.write('NMARK= 0\n')
            Q,lines,idx=read_structured(src,ni,nj); write_mesh(out,Q,lines,idx)
            R,_,_=read_structured(out,ni,nj); self.assertTrue(np.array_equal(Q,R))
            with self.assertRaises(FileExistsError): write_mesh(out,Q,lines,idx)
            for mode in ("forward","backward","alternating"):
                sp=Path(d)/(mode+".su2")
                ne=split_outer(src,sp,ni,nj,3,mode)
                self.assertEqual(ne,(ni-1)*(3+2*(nj-1-3)))
                self.assertEqual(src.read_text().split("NPOIN=")[1],sp.read_text().split("NPOIN=")[1])

if __name__=='__main__': unittest.main(verbosity=2)
