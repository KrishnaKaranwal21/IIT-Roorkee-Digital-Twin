import json,sys,glob; import numpy as np, cv2; from pathlib import Path
H=Path("."); I=json.load(open("work/sharp/index.json")); o=[]
for f in sorted(glob.glob("work/sharp/obj/*.json")):
    k=Path(f).stem; im=None
    for q in sorted(json.load(open(f))["plates"],key=lambda q:-q["score"]):
        r=np.array(q["rays"]); u=(np.arctan2(r[:,0],r[:,2])/2/np.pi+.5)*8192; v=(.5+np.arcsin(r[:,1])/np.pi)*4096
        if np.ptp(u)>2000 or np.ptp(u)<14: continue
        if im is None: im=cv2.resize(cv2.imread(I[k]["src"]),(8192,4096),interpolation=3)
        w=np.ptp(u); x0,x1=int(max(0,u.min()-w)),int(u.max()+w); y0,y1=int(v.min()-w*.7),int(v.max()+w*.7); a=im[y0:y1,x0:x1].copy()
        if a.size==0: continue
        cv2.rectangle(a,(int(u.min()-x0),int(v.min()-y0)),(int(u.max()-x0),int(v.max()-y0)),(0,0,255),1); a=cv2.resize(a,(150,100)); cv2.putText(a,f"{q['score']}",(2,10),0,.35,(0,255,255),1); o.append(a)
    if len(o)>130: break
o=o[:130]; o+= [np.zeros((100,150,3),'u1')]*(-len(o)%13); cv2.imwrite(sys.argv[1],np.vstack([np.hstack(o[i:i+13]) for i in range(0,len(o),13)]))
