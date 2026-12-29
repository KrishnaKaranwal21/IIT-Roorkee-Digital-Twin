# Sheet 8 Walk

**Live:** https://krishnakaranwal21.github.io/IIT-Roorkee-Digital-Twin/

**Survey map and 3D viewer:** https://krishnakaranwal21.github.io/IIT-Roorkee-Digital-Twin/viewer/

A third-person walk-around of the surveyed roads around the Electrical Engineering Department (R02-a, R03-c, R03-d, R10-a, R13-a). Lamp, tree and photo positions on R02-a, R10-a and R13-a come from the week-4 photos (every ~5 m). On R03-d the lamps come from the pole survey only and the trees are roughly placed from photos, so all are unverified. The tree numbers are the final ones (78 street trees, 31 more behind walls that are not counted), the same as in the 3D twin.

## Start
```bash
cd sheet8_walk && python3 serve.py
```
This opens http://127.0.0.1:8780/. Ctrl+C stops it. No install is needed: the server uses only Python's standard library. The browser loads three.js and the satellite tiles from the internet.

## Controls
| | |
|---|---|
| W A S D / arrows | walk (relative to the camera) |
| Shift | run |
| Space | jump |
| drag | turn the camera |
| scroll | zoom |
| point at a road, lamp, tree, building or ring | everything known about it |
| E on a glowing ring | stand inside the real 360° photo taken there |
| E / Esc | back to walking |
| M | minimap zoom |
| H | hide the key help |

**On a phone or tablet:** left circle to walk, Run and Jump buttons, drag to look, two fingers to zoom, tap something for its details, tap the blue button at a ring to stand inside the photo. The survey map and the 3D twin have phone views too.

## What is real and what is modelled
- **Ground:** real satellite imagery (Esri World Imagery), stitched from map tiles at load time. The detailed tiles cover about ±220 m around the site, and coarser tiles reach about ±1.4 km. Each tile's corners are converted exactly into the twin's metre grid.
- **Roads, lamps, trees, signs:** the surveyed parametric twin from `../sheet8_twin` (`outputs/stage6/sheet8_twin.glb`). Lamp and tree sizes are defaults, not measurements.
- **The real 360° photos** are glowing rings where they were taken.
  - Road views sit at the junction centres.
  - Lamp and tree photos sit beside their object. Their exact capture spot is approximate, because the photos have no GPS.
  - Verified objects open facing the object.
- **Why the week-2 photos aren't one stitched 3D world** (the week-4 photos are, in `../sheet8_recon`): they were taken 15–25 m apart, with no GPS or compass heading. Only 2 of 106 photo pairs share enough detail to be matched (`../sheet8_twin/outputs/stage4/overlap_report.md`). Each photo is therefore shown on its own, where it was taken. A reconstruction would need photos every 3–5 m along the road, or drone imagery.
- **Buildings** are OpenStreetMap outlines (117 within ±400 m), extruded with a window pattern scaled to real storeys.
  - **Heights:** from OSM storeys where tagged (20 buildings, 3.5 m per storey); everything else uses a default (10.5 m, 7 m for houses), labelled "default, not measured".
  - **The survey wins over OSM:** 4 outlines that ran into the surveyed roads are trimmed back to 0.5 m from the road edge.
  - **OSM limits:** some outlines cover whole compounds without their courtyards (e.g. the Mechanical Department), so they render as one block.
  - You can't walk through walls.

## Hover details
- **Road:** where you're pointing (band, distance from the junction, left/right offset); the survey direction; length; cross-section; what's beside the road on each side (from the PDF); its lamps and pole numbers; which lamps are verified; its trees and exclusions; and how many photos lie along it.
- **Lamp or tree:** ID, status, pole number, position (along, side, offset), the source and uncertainty of that position, the verification evidence, the roadside reason, and the tree's identity photo.

## Files
```
index.html, style.css, game.js   the walk-around (three.js)
touch.js, touch.css   phone and tablet controls (3d-twin/ has the same two files)
viewer/           survey map and 3D viewer
3d-twin/          the walk inside the real 360° photos
assets/           world.json, sheet8_twin.glb, pano/, thumbs/
serve.py          local server (stdlib only)
```
This repository holds only what the website needs to run. The scripts that made these files are not included.

## Deployment (GitHub Pages)
The live site is served from the `gh-pages` branch. To publish changes, commit to `main`, then:
```bash
git push origin main && git push origin main:gh-pages
```
It updates within about a minute. The site is fully static, with no build step.

## Deployment (Vercel, alternative)
The site is fully static: `index.html` at the repo root, with no build step. Vercel serves it as-is.
On Vercel, import this GitHub repo and keep the defaults (Framework Preset: **Other**, no build command, output directory = root). Every push to `main` redeploys.
`serve.py` is a local tool only; Vercel ignores it.
