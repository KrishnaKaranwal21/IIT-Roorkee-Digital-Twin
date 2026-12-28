"""Contact sheet of every blurred plate as it appears in the viewer photos.   blurcheck.py PREFIX OUT.jpg"""
import sys; sys.argv, a = [sys.argv[0]], sys.argv[1:]; sys.path.insert(0, "sharp")
import numpy as np, cv2, bake
ks=[k for k in bake.IDX if k.startswith(a[0]) and (bake.S/f"obj/{k}.json").exists() and (bake.S/f"depth/{k}.npy").exists()]; P=bake.plates(ks); o=[]
for k in ks:
    im=cv2.imread(str(bake.O/f"{k}.jpg"))
    for q,g in P[k]:
        c=q.mean(0)*[8192,4096]; w=max(np.ptp(q[:,0])*8192*3,70); x0,x1,y0,y1=int(c[0]-w),int(c[0]+w),int(c[1]-w*.66),int(c[1]+w*.66)
        if w>900 or x0<0 or x1>8192: continue
        o.append((np.ptp(q[:,0]),cv2.resize(im[y0:y1,x0:x1],(180,120))))
o=[x for _,x in sorted(o,key=lambda t:-t[0])][:88]; o+=[np.zeros((120,180,3),"u1")]*(-len(o)%11); cv2.imwrite(a[1],np.vstack([np.hstack(o[i:i+11]) for i in range(0,len(o),11)])); print({k:len(v) for k,v in P.items()})
