# Development log

**To start:** double-click `RetinaCountMap_mac.command` (Mac) or `RetinaCountMap_windows.bat` (PC). The first start
sets up its own Python environment (about 3 minutes, needs internet). Your current CellCount and RetinaMap apps are not touched.

CellCount and RetinaMap combined into one app.

## Phase 0: shared core (version 0.1.0, 22 Nov 2026)

`rcmap/core/` is the data layer every step of the new app will use. There is no window yet.

| File | What it holds |
| --- | --- |
| ages.py, ages.json | Rim angle by age (Sterratt 2013 Table 1), linear interpolation, over P64 = Adult, your own rows in ~/.rcmap/ages_user.json |
| profile.py | The retina profile (retina.json): age, eye, mirror, scale, rim, channels, counts (0, 1 or more per channel), where each value came from |
| geometry.py | Outline, optic disc, dorsal/nasal mark, tears in micrometres (picture orientation, Y down); self-crossing check and 2-opt untangle |
| cells.py | The cell table (cells.csv), one row per cell for every count |
| style.py | Layered settings (app < preset < experiment < retina < view), started from RetinaMap's display_defaults.json |
| importers.py | Read CellCount `_cellcount_regions` folders, RetinaMap/Retistruct folders (with or without image.png) and MBF .asc tracings; merge a CellCount and a RetinaMap import; write a Retistruct/RetinaMap 1.x folder |
| project.py | One retina folder (`<image>_retina/`): load and save everything |

`retinamap/` (1.27) and `cellcount/` (1.3.1) are unchanged copies of the current apps; the new app reuses their analysis code.

## Phase 1: the window and the Retina step (version 0.2.0, 22 Nov 2026)

`rcmap/gui/` (Qt / PySide6). The five steps run down the left with a coloured dot each (green done, grey to do).
Only step 1 works so far; step 2 lists the counts already on the retina.

* **File ▸ New retina from a picture** (.tif, .czi, .lif, .png): makes `<picture>_retina/` beside the picture.
* **File ▸ Import**: CellCount folders, RetinaMap/Retistruct folders (with or without image.png), both folders of one
  retina together, MBF .asc and .svg tracings (marker names asked once and remembered), or many tracings at once.
  Nothing in the old folders is changed. An existing CellCount picture cache is reused, so nothing is rebuilt.
* **Retina step**: details (age, eye, scale, rim angle from the age table), channels (colour, brightness), and the
  outline, optic disc, dorsal and nasal marks and tears drawn on the full-resolution picture. Undo/Redo for every
  change. Tears snap to the outline (a point is added on a coarse outline) and are checked with Retistruct's own
  overlap rule. The dorsal mark can be moved at any time. Saves itself a few seconds after each change.
* **File ▸ Export ▸ Retistruct / RetinaMap folder**: until step 3 exists, reconstruct in RetinaMap 1.27.
* Picture speed (offscreen test, 13,914 × 12,057 px, 3 channels): first opening 2 s, reopening 0.1 s, redraw 1-9 ms,
  zoom to full sharpness about 20-100 ms. Help ▸ Picture speed shows the numbers on your computer.

Mouse: wheel zooms, trackpad two-finger scroll pans (pinch zooms), drag with Move, middle button or Space to pan,
0 fits the retina.

## 0.4.2 (1 Dec 2026)
- Step 1: changing a scale that is already set now asks "Are you sure?" (shows old and new value and how many times bigger or smaller). "Keep" puts the old value back. The box's 5-decimal rounding no longer changes the exact scale.
- Step 6: "Open selected retina" button, or double-click a retina's name, opens that retina in steps 1 to 5. Going back to step 6 reloads the experiment.

## 0.4.1 (22 Nov 2026)

- Experiment: a Flip N/T column (and button for selected rows) swaps nasal and temporal for a retina, for example
  when its eye is labelled wrongly. It applies to the maps, the region table (nasal/temporal swapped, marked
  nasal_temporal_flipped) and the cell table (angle_from_nasal_deg). Stored as "flip" in experiment.json.
- Experiment: Set group… for the selected rows; new retinas start with no group (was the parent folder's name).
- "Every retina" view is a grid that fills the figure, ordered by group, with one colour bar.
- Buttons on two rows with short labels; long tick-box labels wrap instead of being cut off (all steps).

## 0.4.0 (22 Nov 2026): Phase 4, Export and Experiment

- Step 5 Export: one page of ticks and one button, files in results/ named <retina>_<count>_<what>: summary.csv
  (cells, density on the flat-mount and the eye, quadrants, eccentricity bands), cells.csv with positions on the eye,
  ImageJ ROI zips, Summary PDF (six panels then one page each), figures with the step 3/4 settings, reconstructed
  picture, Retistruct folder. Code: gui/export_step.py, core/summary.py.
- Step 6 Experiment (experiment.json anywhere; core/experiment.py, gui/experiment_step.py): retina table with groups,
  count matching by name, maps on one shared polar grid (left eyes mirrored to the right-eye layout), every retina on
  one colour scale, group means (min retinas per point), A - B difference (cells/mm² or %), point-by-point Welch t
  with a max-|t| permutation test (family-wise corrected; exact when few retinas), eccentricity / DV / NT profiles
  (mean ± SEM across retinas), region densities per retina with Welch t / Mann-Whitney (ANOVA / Kruskal-Wallis for
  3+ groups), experiment_summary / tests / cells CSVs and a PDF of every view. Maps are cached in experiment_cache/.

## 0.3.3 (22 Nov 2026)

- Reconstruct: trackpad pinch no longer swallowed (no Qt gesture grab); matplotlib zoom/pan buttons replaced by Fit, + and −.

## 0.3.2 (22 Nov 2026)

- Reconstruct: zoom and pan like steps 1-2 (pinch / wheel zooms about the pointer, two-finger scroll or drag pans,
  double-click or 0 resets); the picture is re-drawn at full resolution for the visible part (polar and flat views).
- Rim check moved into Reconstruct (published size, your area or radius; petal map; use the estimate and reconstruct).
- Count: an imported count (no channel) asks for its channel once and opens with its cells, ready to review and edit.
- Scrolling a panel no longer changes the slider, list or number box under the pointer (click it first to use the wheel).

## 0.3.1 (22 Nov 2026): Explore controls back as in RetinaMap

- Every tab has its own controls again (sliders, ticks, colours) in a scrolling panel; settings are kept per retina.
- Reconstruct: warped picture under the points, each count's colour and size, flat-mount view with the picture.
- Heatmap and Visual field: binocular zone; Visual field has its own Tears tick; second eye from a folder or mirrored.
- Co-localisation: A+ B+, A+ B-, B+ A- can be added as counts of their own (remove with the x in step 3).
- Fixed: the reconstructed picture came out blank on retinas whose mesh has a folded triangle.

## Phase 3: Reconstruct and Explore (version 0.3.0, 22 Nov 2026)

* **Step 3 Reconstruct** folds the flat-mount onto the eye cup with RetinaMap's port of Retistruct
  (`rcmap/core/recon.py`); results match RetinaMap 1.27 exactly. The mesh is saved in
  `<retina>/reconstruction/`. The dorsal mark, eye and mirror options can change at any time afterwards:
  the sphere is only turned (the reconstruction energy does not depend on that turn), so no new
  reconstruction is needed. Changing the outline, tears, rim angle or scale marks it out of date (orange dot).
* **Step 4 Explore**: density on the eye cup and on the flat-mount, visual field, spatial statistics,
  mosaic (Voronoi tiling) and colocalisation, with one Style panel. Settings are saved with the retina;
  "Use as my defaults" stores them in `~/.rcmap/preset_style.json` for every retina.
* **Spatial statistics** (`rcmap/core/stats.py`, after Sam Budoff's spatstat analysis): window = outline with
  an optional edge margin (always reported); Besag's L(r) − r with border correction against 999 random
  patterns, pointwise and global envelopes, MAD and DCLF tests; inhomogeneous L (kernel density re-estimated
  for every random pattern) to tell a density gradient from clustering; a Poisson model of density on
  dorsal-ventral, nasal-temporal position and distance from the optic disc (% change per mm,
  likelihood-ratio test). Checked on random, clustered, regular and gradient patterns (tests/test_phase3.py);
  6% false positives at the 5% level for the position model over 200 random patterns.
  999 random patterns for a 28 000-cell count take about 2 minutes.

## Checks

`python -m pytest -q tests` (needs the staged test folders; see tests/test_core.py). 14 checks; 11 on real folders:
CellCount cells = RetinaMap group to < 0.1 µm (ND2 retina 4, 28,628 c-Fos cells); markup, tears, OD, eye and rim read correctly;
.asc import = the converted folder (area and counts); project save/load round trip; and import -> export -> reconstruct with
RetinaMap 1.27 gives every cell the same position on the eye (< 0.01°) as the original folder (ND2_4 INL and BL6 P8).
Phase 1 adds MBF SVG import and marker naming, tear overlap rules, and the fast crossing check. `tests/gui_drive.py`
and `tests/gui_speed.py` drive the window offscreen.
