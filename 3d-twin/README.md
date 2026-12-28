# 3D twin from 360° photos

**Live:** https://krishnakaranwal21.github.io/IIT-Roorkee-Digital-Twin/3d-twin/

Walk along R02-a, R10-a and R13-a (Electrical Engineering Department, IIT Roorkee) inside the real 360° photos, taken about every 5 m. Between two photos the picture morphs smoothly from one to the next.

## Run it on your computer
From this folder:
```bash
python3 -m http.server 8800
```
Then open http://127.0.0.1:8800/. three.js and the map tiles load from the internet. The first load is large (each photo is about 5 MB).

## Controls
| | |
|---|---|
| W A S D | walk; at a corner the view turns with the road |
| Shift | run |
| drag | look around, all the way up to the sky |
| T | sky |
| scroll | zoom |
| V | change the view: behind, front, eyes |
| E | stand inside the nearest 360° photo |
| L | labels on or off |
| M | map zoom |
| 1 2 3 | go to R02-a, R10-a, R13-a |
| point at a road, lamp or tree | its details |

## How it works
- `photo3d.js` draws the photos. Two neighbouring photos lie on one simple street shape, and every point moves to where the next photo has it (`assets/morph`).
- `app.js` is the walk itself: the walker, camera, map, labels and details.
- `assets/p3d` holds the 64 photos, 8192 × 4096.
- `scripts/` holds the Python steps that made these files: camera positions (COLMAP), map position and scale, plate and people search, clean-up and morphing. They need the original photos and AI models, which are not in this repository, and expect the folder layout of the original project.

## What is real and what is not
- Parked vehicles are kept, with their number plates blurred.
- People and moving vehicles are taken out. What appears in their place is painted by an AI model (LaMa): it looks likely, but it is not a photo of what is really there. Their shadows can remain.
- The picture is exact at the photo spots. In the short move between two spots, things close to the road (parked vehicles, trunks) can look doubled or slightly bent for a moment.
- There is no GPS. The position on the map rests on the junctions clicked by hand.
