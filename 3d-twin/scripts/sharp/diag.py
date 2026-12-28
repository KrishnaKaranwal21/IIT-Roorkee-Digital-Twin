import sys, time; sys.path.insert(0, "sharp")
import numpy as np, cv2, pycolmap; from splat import Splat
S = Splat("R02A"); r = pycolmap.Reconstruction("work/ds_R02A/sparse/0"); im = {i.name: i for i in r.images.values()}
rows = []
for n in ("cam0__R02A_R10.jpg", "cam2__R02A_R10.jpg", "cam4__R02A_R16.jpg"):
    T = im[n].cam_from_world(); t0 = time.time(); c, d, a = S.render(T.rotation.matrix(), T.translation, 600, 1200, 1200); print(n, round(time.time() - t0, 1), "s")
    g = cv2.imread(f"work/ds_R02A/images/{n}"); c = (c[..., ::-1].clip(0, 1) * 255).astype("u1"); la = lambda x: cv2.Laplacian(cv2.cvtColor(x, 6), cv2.CV_32F).var()
    print("sharpness photo", la(g), "twin", la(c)); q = d * 8.65; dv = cv2.applyColorMap((255 / (1 + q / 4)).astype("u1"), cv2.COLORMAP_TURBO); rows.append(np.hstack([g, c, dv]))
cv2.imwrite(sys.argv[1], cv2.resize(np.vstack(rows), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
