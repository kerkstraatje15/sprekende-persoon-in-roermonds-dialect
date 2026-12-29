import sys;AR=sys.argv[1:];sys.argv=['x','n']
exec(open('scene.py').read().split("if __name__=='__main__'")[0])
import multiprocessing as mp;cv2.setNumThreads(1)
bx=[int(v) for v in AR[0].split(',')]
with mp.Pool(4) as p: f=p.map(render,[int(float(t)*FPS) for t in AR[1:]])
f=[cv2.resize(x[bx[1]*S:bx[3]*S,bx[0]*S:bx[2]*S],None,fx=.85,fy=.85,interpolation=cv2.INTER_AREA) for x in f]
cv2.imwrite('zoom.png',np.vstack([np.hstack(f[k:k+3]) for k in range(0,len(f),3)]))
