# Retina Count and Map

A Mac and Windows app for flat-mount retinas. It finds and counts cells, folds the flat-mount back onto the
eye cup, and makes density maps and group comparisons. No programming is needed. It joins two earlier apps,
CellCount (cell finding) and RetinaMap (reconstruction and maps).

## The six steps

| Step | What you do there |
| --- | --- |
| 1 Retina | Enter the details and scale; draw the outline, optic disc, dorsal mark and tears |
| 2 Count | Teach the app what a cell looks like, find every cell and check the result, or bring in counts made elsewhere |
| 3 Reconstruct | Fold the flat-mount back onto the eye cup (Retistruct method) |
| 4 Explore | Heatmaps, visual field, co-localisation, tiling and spatial statistics |
| 5 Export | Tables, figures, a Summary PDF and ImageJ ROI sets |
| 6 Experiment | Many retinas in groups: maps, means, differences, tests and profiles |

Pictures can be .tif, .czi, .lif or .png. Each retina is saved in its own `<picture>_retina` folder next to the
picture. The original picture is not changed.

## User manual

Read the [user manual](docs/USER_MANUAL.md) online, or download it as a [PDF](docs/Retina_Count_and_Map_User_Manual.pdf).

## Start the app

You need Python 3.11 to 3.13 from [python.org](https://www.python.org/downloads/) (3.13 suggested).

1. Download this folder and keep it somewhere permanent.
2. Mac: double-click `RetinaCountMap_mac.command`. Windows: double-click `RetinaCountMap_windows.bat`.
3. The first start sets up the app's own Python environment (about 3 minutes, needs internet).

On a Mac, if it will not open, go to System Settings > Privacy & Security > Open Anyway.
On Windows, right-click the downloaded zip > Properties > Unblock before extracting it.

### Mac app with its own icon (optional)

Start the app once as above, then double-click `mac_app/Make Mac app.command`. It puts `Retina Count and Map.app`
two folders above this one and **replaces any app of that name there**. If the program or your pictures are
in Documents, give the app Full Disk Access in System Settings > Privacy & Security.

## Code

`rcmap/` is the combined app, `cellcount/` the cell finding and `retinamap/` the reconstruction and maps.
Run the tests with `python -m pytest -q tests`; tests that need real retina folders are skipped without them.
No retina images, data or trained cell models are included. See [CHANGELOG.md](CHANGELOG.md) for development notes.

## Licence and citation

[CC BY-NC-SA 4.0](LICENSE.txt): non-commercial use, with credit, shared under the same licence. The reconstruction
is a Python port of [Retistruct](https://github.com/davidcsterratt/retistruct). See [HOW_TO_CITE.md](HOW_TO_CITE.md). Please cite the app and:

> Sterratt DC, Lyngholm D, Willshaw DJ, Thompson ID (2013). Standard anatomical and visual space for the mouse
> retina: computational reconstruction and transformation of flattened retinae with the Retistruct package.
> PLoS Comput Biol 9(2): e1002921. https://doi.org/10.1371/journal.pcbi.1002921
