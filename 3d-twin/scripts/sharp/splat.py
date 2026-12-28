"""Load a trained road and render colour + depth from any viewpoint (CPU)."""
import ctypes, re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent.parent; L = ctypes.CDLL(str(H / "sharp/raster.dylib")); F = np.ctypeslib.ndpointer("f4", flags="C")
L.render.argtypes = [ctypes.c_int, F, F, F, F, F, F, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, F, F, F]
class Splat:
    def __init__(s, road):
        f = max((H / "work/splats").glob(f"{road}_*.ply"), key=lambda p: int(re.search(r"_(\d+)\.ply", p.name)[1])); b = f.read_bytes(); e = b.index(b"end_header\n") + 11
        n = [x.decode() for x in re.findall(rb"property float (\w+)", b[:e])]; a = np.frombuffer(b[e:], "<f4").reshape(-1, len(n)); a = a[np.isfinite(a).all(1)]; c = {k: a[:, i] for i, k in enumerate(n)}
        g = lambda p, k: np.stack([c[f"{p}{i}"] for i in range(k)], 1)
        q = g("rot_", 4); q = q / np.linalg.norm(q, axis=1, keepdims=True); w, x, y, z = q.T
        R = np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x), 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)
        A = R * np.exp(g("scale_", 3))[:, None]; C = A @ A.transpose(0, 2, 1)
        k = lambda v: np.ascontiguousarray(v, "f4")
        s.P, s.C, s.a, s.c = k(np.stack([c["x"], c["y"], c["z"]], 1)), k(np.stack([C[:,0,0], C[:,0,1], C[:,0,2], C[:,1,1], C[:,1,2], C[:,2,2]], 1)), k(1/(1+np.exp(-c["opacity"]))), k((.5 + .28209479 * g("f_dc_", 3)).clip(0, 1))
    def render(s, R, t, f, W, Hh):
        o, d, a = np.zeros((Hh, W, 3), "f4"), np.zeros((Hh, W), "f4"), np.zeros((Hh, W), "f4")
        R, t = np.ascontiguousarray(R, "f4"), np.ascontiguousarray(t, "f4"); e = np.linspace(0, Hh, 17).astype(int)
        with ThreadPoolExecutor(8) as x: list(x.map(lambda k: L.render(len(s.P), s.P, s.C, s.a, s.c, R, t, f, W, Hh, int(e[k]), int(e[k+1]), o, d, a), range(16)))
        return o, d, a
