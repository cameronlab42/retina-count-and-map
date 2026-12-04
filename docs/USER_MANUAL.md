# Retina Count and Map: user manual

**Version 0.5.6 · December 2026 · Mac and Windows**

Retina Count and Map takes you from a picture of a flat-mounted retina to cell counts, maps of the cells on
the eye, and comparisons between groups of retinas. You don't need to write any code. You work through six
steps listed down the left of the window, in order.

The screenshots show one retina: a P30 C57BL/6 right eye, immunostained for tyrosine hydroxylase (TH) and
imaged as a 10x tile scan. Your window may look slightly different on a Mac or a PC, but every button has the
same name.

## Contents

1. [What the app does](#1-what-the-app-does)
2. [Installing and starting the app](#2-installing-and-starting-the-app)
3. [Step 1: Retina](#3-step-1-retina)
4. [Step 2: Count](#4-step-2-count)
5. [Step 3: Reconstruct](#5-step-3-reconstruct)
6. [Step 4: Explore](#6-step-4-explore)
7. [Step 5: Export](#7-step-5-export)
8. [Step 6: Experiment](#8-step-6-experiment)
9. [Where files are saved, common problems, citing](#9-where-files-are-saved-common-problems-citing)

---

## 1. What the app does

You work on one retina at a time and move down the steps.

| Step | What you do there |
| --- | --- |
| 1 Retina | Enter the retina's details (animal, strain, sex, age, eye, scale). Then draw the outline and mark the optic disc, the dorsal edge and the tears (cuts) on the full-size picture. |
| 2 Count | Teach the app what a cell looks like, find every cell, then check the result box by box. Or bring in counts made elsewhere (ImageJ, Neurolucida, CellCount). |
| 3 Reconstruct | Fold the flat-mount back into the shape of the eye cup, using the Retistruct method. |
| 4 Explore | Density heatmaps, the visual field, co-localisation, mosaics (tiling) and spatial statistics. |
| 5 Export | One button saves the tables, figures, a Summary PDF and ImageJ ROI sets. |
| 6 Experiment | Put many retinas into groups: every map on one colour scale, group means, differences, tests and profiles. |

Each retina has its own folder, called `<picture name>_retina`, next to the picture. The app saves
everything by itself a few seconds after each change; the top bar says, for example, *Saved 14:02*. Your
original picture, and any old CellCount or RetinaMap folders, are never changed.

A coloured dot next to each step shows where you are:

- **green**: done
- **grey**: still to do
- **orange**: out of date (for example, you moved the outline after reconstructing)
- **red**: there is a problem

Hold the pointer over a dot to see why it has that colour.

---

## 2. Installing and starting the app

### 2.1 First start (Mac or PC)

The app needs Python 3.11, 3.12 or 3.13 from [python.org](https://www.python.org/downloads/) (3.13 is
suggested). The newest Python may not yet have all the parts the app needs.

1. Put the Retina Count and Map folder somewhere you will keep it, for example in Documents.
2. **Mac:** double-click `RetinaCountMap_mac.command`. **PC:** double-click `RetinaCountMap_windows.bat`.
3. The first time, a terminal window sets up the app's own Python environment. This takes about 3 minutes
   and needs the internet. After that the app starts in a few seconds.

**If the computer will not open it**

- **Mac:** System Settings ▸ Privacy & Security ▸ Open Anyway. On older macOS, Control-click the file ▸ Open.
- **PC:** before unzipping, right-click the zip ▸ Properties ▸ Unblock. If SmartScreen appears, click
  More info ▸ Run anyway.

### 2.2 The Mac app with its own icon (optional)

On a Mac you can also start the app from **Retina Count and Map.app**. It has its own icon and can be kept in
the Dock. It always runs the latest code in the program folder, so you don't need to rebuild it after an
update.

To make it (once):

1. Start the app once with `RetinaCountMap_mac.command` (section 2.1), so its Python environment exists.
2. In the program folder, open `mac_app` and double-click **Make Mac app.command**. It builds
   *Retina Count and Map.app* two folders above the program folder (it replaces an app of the same name
   there), then opens the Full Disk Access settings.
3. In System Settings ▸ Privacy & Security ▸ Full Disk Access: if there is an old *Retina Count and Map*
   entry, select it and click **–**. Then click **+**, choose the new app and switch it on.
4. Double-click the app, or drag it to the Dock.

**Why Full Disk Access?** macOS protects the Documents folder. If the program or your pictures are in
Documents, the app needs this permission. Without it the app says *"Retina Count and Map is not allowed to
read its program folder in Documents"*. Turn it on as above, then start the app again.

Run *Make Mac app.command* again only if you move the program folder or reinstall Python. Afterwards repeat
step 3.

If the app stops with an error, the message shows the last lines of its log,
`~/Library/Logs/Retina Count and Map.log`. Send those lines when you ask for help.

### 2.3 The window

![The window before a retina is opened](images/window.jpg)

*Figure 1. The window before a retina is opened. The six steps are down the left. Once a retina is open, the
dark bar on top shows its name, age, eye, scale, rim angle and number of cells.*

- **Zoom:** mouse wheel, or pinch on a trackpad (zooms around the pointer).
- **Move around:** two-finger scroll, drag with the Move tool, the middle mouse button, or hold Space and drag.
- **0** shows the whole retina.
- Scrolling over a settings panel never changes the slider or list under the pointer. Click a control first if
  you want to use the wheel on it.
- **Edit ▸ Undo / Redo** works for every change to the outline and marks.
- **View ▸ Ctrl+1 … Ctrl+6** jumps to a step (Cmd on a Mac).
- **File ▸ Open recent** lists the last retinas you worked on.

---

## 3. Step 1: Retina

### 3.1 Start a retina

Choose one of these from the **File** menu:

- **New retina from a picture…** (.tif, .czi, .lif or .png). Use the full-size flat-mount picture. The app
  makes a `<picture>_retina` folder beside it and reads the scale and the channel (stain) names from the file
  when it can.
- **Open retina…** opens a retina folder you made before.
- **Import ▸** an old CellCount folder (`…_cellcount_regions`), a RetinaMap or Retistruct folder, both
  folders of one retina together, an MBF tracing (.asc or .svg), or many tracings at once. Marker names are
  asked once and remembered. Nothing in the old folders is changed.
- **Choose picture…** links a picture to a retina that has none (for example, an imported tracing).

![A new retina straight after File ▸ New retina from a picture](images/new_retina.jpg)

*Figure 2. A new retina straight after File ▸ New retina from a picture. The scale (0.26455 µm per pixel)
came from the file. The orange notes under the tools say what is still missing.*

### 3.2 Retina details

Fill in the **Retina details** box on the right. Hold the pointer over any box to see where its value came
from (typed, picture metadata, an imported file…).

| Field | What to enter |
| --- | --- |
| Name | A short name used in tables and figure titles (for example *TH P30*). |
| Animal, Strain, Sex | For your records. They are written into the exported tables and the experiment tables, so you can sort and filter retinas later. |
| Age | P0 to P64, or Adult (anything older than P64 counts as Adult). The age sets the rim angle from the published table (Sterratt et al. 2013). |
| Eye | Left or Right. Needed to reconstruct, and to put nasal and temporal on the correct side. |
| picture is mirrored left-right / upside down | Tick if the flat-mount was imaged from the other side or rotated, so that nasal/temporal and dorsal/ventral come out right. |
| Scale | µm per pixel of the full-size picture (in Fiji: Image ▸ Properties ▸ Pixel width). |
| Rim angle | Leave as *from age* unless you have your own value. The grey line below says which value is used and why. |
| Notes | Anything else (experiment ID, treatment…). |

### 3.3 The scale, and the "Are you sure?" check

The cells and the outline are placed on the picture using the scale, so a wrong scale makes everything stop
lining up. For example, a typo such as 2.6455 instead of 0.26455 makes the picture and the cells seem to
vanish. If a scale is already set and you change it, the app asks *"Are you sure?"*. It shows the old and
new values and how many times bigger or smaller the new one is. **Keep** puts the old value back. Only click
**Change the scale** if the old value was wrong.

The box shows 5 decimals, but the exact scale from the picture is kept: clicking in the box and out again does
not change it.

### 3.4 Outline, optic disc, dorsal mark and tears

Use the tool buttons under **Outline and marks**. The grey help box always explains the tool that is selected.

1. **Draw outline:** click around the edge of the retina. Follow each cut right into its tip, so every cut is
   a V-shaped notch. Use plenty of points (at least 100). Double-click or press Enter to close the outline.
2. **Edit outline:** drag points, Shift-click on the line to add a point, and right-click (or Option/Alt-click)
   a point to delete it. If the outline crosses itself, **Untangle outline** fixes it without losing points.
3. **Optic disc:** click its centre.
4. **Dorsal** (or **Nasal**): click the dorsal edge of the retina. You can move the dorsal mark at any time,
   even after reconstructing.
5. **Tears:** for each cut, click the tip, then the outline on one side, then the outline on the other side.
   Each click snaps to the outline. Drag a tear's point to move it. Right-click (or Alt-click) a tear to delete
   it. Esc cancels the tear you are drawing.

When everything is there, the box says **Ready to reconstruct**, with the area and the number of outline points
and tears.

![Step 1 finished](images/retina_done.jpg)

*Figure 3. Step 1 finished: the outline (yellow), four tears (red, numbered), the optic disc (OD) and the
dorsal mark (D). The TH cells found in step 2 are shown as red dots. The **Picture** box sets each channel's
name, colour and brightness. This only changes how the picture looks; counting uses the real grey values.*

![Zoomed in with the Tears tool](images/retina_tears_zoom.jpg)

*Figure 4. Zoomed in with the Tears tool. Tear 1 runs from its tip near the optic disc out to the edge.*

**"Tear X overlaps with tear Y"**: a click snapped onto another tear's edge. Zoom in and move the point, or
delete that tear and draw it again.

**Cells on the picture** (at the bottom of the panel) lists the counts already on this retina. Tick or untick
each one to show its dots, and set the dot size.

---

## 4. Step 2: Count

Counting works in five tabs at the top of the panel: **Map ▸ Train ▸ Find ▸ Review ▸ Save**. Counting needs
the microscope picture (.tif, .czi or .lif), the scale and the outline from step 1. The app only looks for
cells inside the outline.

### 4.1 Add a count

Click **Add a count…**, type the name of the cells, and choose the channel they are counted in. A channel can
have several counts (for example large and small TH cells), and a count can stay empty until you need it.

Above the tabs you also find the channels (the same list as in step 1) and **Cell outlines**: the colour and
**Thickness** (1 to 12 pt) used to draw each cell's outline in Find, Review and Save. Pick a colour that
stands out on your stain (yellow, cyan, magenta, white…). Both are remembered for next time.

### 4.2 Map

1. Leave **Tile size** at 250 µm and **Groups** on Auto, and click **Make the map**.
2. Tiles that look alike (background, noise, staining, texture, distance from the optic disc) get the same
   colour. The list says what each group is like.
3. You can leave folds or damaged patches out of the count: click the tile and press **X** (it goes dark), or
   untick **Count** for a whole group.

![Map tab](images/count_map.jpg)

*Figure 5. Map tab: 89 tiles of 400 µm in three groups, each described in the list on the right.*

### 4.3 Train

1. Click **Go to the next suggested tile** (or press **T**). The app zooms to a typical tile of a group you
   have not painted yet (white square).
2. Set **Smallest cell body**: about 3 µm for nuclei (c-Fos, DAPI) or 6 µm for cell bodies, then click
   **Apply**.
3. Paint a few whole cells with **Cell body** (key **1**) and plenty of **Background** (key **2**). Use
   **Between touching cells** (key **3**) for the gap between two cells that are drawn as one. **E** is the
   eraser, **[** and **]** change the brush size, and **Z** undoes a stroke.
4. With **Update the model after each stroke** ticked, the model's guess is shown in green. Hold **H** to see
   the bare picture.
5. Press **T** again and paint in one tile of every group. **Save…** keeps the stain model so you can reuse it
   on other retinas. Models work in µm, so they work at any magnification.

![Train tab](images/count_train.jpg)

*Figure 6. Train tab, with a stain model loaded and the paint tools on the right.*

### 4.4 Find

1. Click **Suggest settings from my training**. The app tests sizes and certainty on the cells you painted
   and offers values. Click **Yes** to use them.
2. Click **Find cells on the whole picture**. The number of cells appears in bold.
3. Look at a few places (centre, edge, dim and bright areas). Fine-tune with the sliders. Sizes, roundness and
   brightness change at once. Certainty and trim only update the area in view until you press
   **Update whole picture**.

![Find tab](images/count_find.jpg)

*Figure 7. Find tab: 592 TH cells (599 before the size and shape filters).*

![Found cells, zoomed in](images/count_find_zoom.jpg)

*Figure 8. Zoomed in around the optic disc: each cell found has a yellow outline.*

**Fine-tuning tips**

- **Faint cells missed:** lower the certainty, or paint a few of them as cells.
- **Background spots counted:** raise the certainty, the brightness or the smallest size.
- **Two cells drawn as one:** raise the certainty, or paint the gap with *Between touching cells*.
- **One cell cut in two:** lower the smallest size, or untick *Split touching cells*.
- Outlines a little too tight or too loose do not matter. Only the number of cells does.

### 4.5 Review

**Check each group** (optional): **Check groups** shows unpainted tiles of every group. Correct them, and the
app fits the certainty for each group.

**Review box by box:**

1. Choose **Every box**, **A sample spread evenly** (for example 10 % of the retina), or **Boxes I click on
   the overview**, then click **Start review**.
2. In each box: click a cell to mark it wrong (red; click again to undo). Right-click to remove a cell
   completely. Click an empty spot to add a cell (green).
3. **Space** goes to the next box, **B** goes back, **Z** undoes, **O** shows the overview, and **C** lets you
   choose boxes. The review is saved every time you change box, so you can stop and carry on later.
4. Finish and save. If you reviewed a sample, the app gives the corrected estimate for the whole retina, and
   can learn from your corrections.

**Manual cell count** runs the same box-by-box review with no cells to start with: you click every cell to
add it.

![Review tab](images/count_review.jpg)

*Figure 9. Review tab. The settings for the review are on the right; this retina's review is finished
(78 of 78 boxes done).*

### 4.6 Save

The cells are copied into the retina's cell table every time they change, so steps 3 to 6 always use the
latest count. **Save ROI zip and measurements** also writes the CellCount files: an ImageJ ROI zip with every
cell's outline, the removed cells, and a measurements table.

![Save tab](images/count_save.jpg)

*Figure 10. Save tab.*

### 4.7 Counts made elsewhere

Counts imported from a tracing, a RetinaMap folder or an ROI file show "(imported)" in the Count list. You can
use them straight away in steps 3 to 6. To review or edit one, choose it in the list: the app asks once which
channel it was counted in and loads its cells into the Review tab. **Review an ROI zip…** checks an ImageJ ROI
set box by box.

---

## 5. Step 3: Reconstruct

1. Click **Reconstruct**. It takes from a few seconds to a minute.
2. Check the numbers. **Deformation eL** below about 0.1 is good. A few flipped triangles are normal; many mean
   a tear is probably in the wrong place.
3. Look at the warped picture with the cells on it: the tissue should join smoothly across the tears.

![The reconstructed retina](images/reconstruct_polar.jpg)

*Figure 11. The reconstructed retina (polar plot) with the warped picture, the cells and gridlines every 15°.
eL 0.055 and no flipped triangles: a good reconstruction.*

- **View:** Polar plot, Flat-mount with Retistruct gridlines, or Rim check map. Zoom and move as in steps 1
  and 2. The picture is redrawn sharp for the part you are looking at.
- **Points to show:** tick each count and set its colour and size.
- **Dorsal mark:** **Move the dorsal mark…** takes you to step 1. The reconstruction and every map turn to
  match, without reconstructing again. The same goes for the eye and the mirror options.
- Changing the outline, the tears, the rim angle or the scale makes the reconstruction out of date (orange
  dot). Click **Reconstruct** again.

![Flat-mount with gridlines](images/reconstruct_flat.jpg)

*Figure 12. The flat-mount with the Retistruct gridlines, rotated so that dorsal is at the top.*

**Rim check: is peripheral retina missing?** This compares the tissue area with a complete retina (the
published average, or your own area or radius) and shows each petal's distance from the optic disc. If the edge
was trimmed, **Use the estimated rim angle and reconstruct** corrects the rim angle.

![Rim check](images/reconstruct_rim_check.jpg)

*Figure 13. Rim check map: green petals reach the expected edge, red ones look trimmed. The text panel explains
the estimate. Here the tissue is 89 % of a complete retina.*

**Save:** PNG, PDF or SVG of the current view, the reconstructed picture, or the flat-mount and reconstruction
side by side.

---

## 6. Step 4: Explore

Step 4 has five tabs. Each has its own settings in a scrolling panel on the right. The settings are kept with
the retina, so the tab looks the same next time.

### Heatmap

- **Cell group:** which count to map.
- **Density estimate:** Strain-corrected (recommended), Uncorrected, or Wholemount (as imaged).
- **Smoothing** 300 µm and **rim exclusion** 75 µm are good starting values.
- Colour scale (auto, percentile, manual), colour table, cells on top (one colour or coloured by density),
  gridlines, tear seams, binocular zone, contour lines, scale bar, title and colour bar. On the wholemount view
  the picture can go underneath.
- Save as PNG, PDF or SVG, the grid as CSV, or PNG + PDF straight into the retina's results folder.

![Heatmap on the eye](images/heatmap.jpg)

*Figure 14. TH cell density on the eye (strain-corrected), with the cells as white dots.*

![Heatmap on the wholemount](images/heatmap_wholemount.jpg)

*Figure 15. The same density on the wholemount (as imaged).*

### Visual field

Projects the retina into the animal's visual field (Sterratt et al. 2013, Fig. 6). Choose a front view or the
whole field, aimed by the optic axis or the optic disc. You can add the other eye of the same animal (or this
eye mirrored) to show the binocular zone.

![Visual field](images/visual_field.jpg)

*Figure 16. Visual field (sinusoidal projection) of this right eye.*

### Co-localisation

Pairs the cells of two counts that sit on the same cell (closest pairs first, each cell used once) within a
**Tolerance** (5 µm suits somata of 8 to 20 µm), and compares the result with chance pairs. True double-labelled
cells form a peak near 0 µm in the histogram. **A+ B+**, **A+ B−** and **B+ A−** add the result as a new count
that appears in every step (remove it with ✕ in step 3). This needs two counts, for example two stains on the
same retina.

### Tiling

Asks whether a cell type forms a regular mosaic. It shows Voronoi domains, the regularity indices NNRI and VDRI
compared with random patterns, the density recovery profile, and dendritic coverage.

![Tiling](images/tiling.jpg)

*Figure 17. Tiling: Voronoi domains of the TH cells on the reconstructed retina, with the results on the right.*

### Spatial statistics

Asks whether the pattern is clustered, regular or random, and whether there is a density gradient. It plots
Besag's L(r) − r against random patterns (left), and again allowing for the density gradient (right), and gives
the verdict in words.

![Spatial statistics](images/spatial_statistics.jpg)

*Figure 18. Spatial statistics, with the verdict in the Result box.*

Use 999 random patterns for the final result (99 is fine for a quick look). Always report the edge margin, as
it can change the answer.

---

## 7. Step 5: Export

One page of tick boxes and one **Export** button. Files go into the retina's `results` folder and are named
`<retina>_<count>_<what>`.

- **Tables:** a summary table (cells, density on the flat-mount and on the eye, quadrants, eccentricity
  bands), a cell table with each cell's position on the eye, and an ImageJ ROI set for each count.
- **Report:** a Summary PDF with the picture, the cells, the wholemount, the circle with gridlines, and both
  heatmaps.
- **Figures** exactly as set up in steps 3 and 4, as PNG, PDF and/or SVG. Also the reconstructed picture and a
  Retistruct / RetinaMap folder.

![Export](images/export.jpg)

*Figure 19. Export: the log lists every file written. **Open the results folder** shows them.*

---

## 8. Step 6: Experiment

An experiment is a small file, `experiment.json`, saved wherever you like. It lists retina folders and their
groups (for example dark vs light, or treatment vs control). Each retina must be reconstructed in step 3 first.
The retina is the unit of the analysis: each retina counts once in every test.

![Experiment step](images/experiment.jpg)

*Figure 20. The Experiment step before an experiment is opened. Once you add retinas, the table at the top
lists them, the maps appear below, and the settings are on the right.*

### 8.1 Make an experiment and add retinas

1. Click **New…** (or File ▸ New experiment…) and choose where to save the file. **Open…** opens an existing
   one. The last experiment opens by itself next time.
2. **Add retinas…** adds retina folders one by one. **Add a folder…** adds every retina folder inside a folder.
3. Give each retina its group: type in the **Group** column, or select several rows (Shift- or
   Cmd/Ctrl-click) and press **Set group…**.
4. **Use** ticks a retina in or out without removing it. **Remove** takes the selected retinas out (their
   folders are not touched).
5. **Flip N/T** swaps nasal and temporal for a retina whose eye was labelled wrongly. You can also correct the
   eye in step 1.
6. **Count used** shows which count of each retina is mapped. "auto" matches the count chosen on the right by
   name. Pick another from the list if a retina named it differently.

Everything you change is saved in the experiment file straight away.

### 8.2 Open a retina from the experiment, Reload and auto refresh

Select a retina and click **Open selected retina**, or double-click its name. It opens in steps 1 to 5, where
you can fix its outline, tears, eye, details or count. Click **6 Experiment** to come back.

Each time you come back to step 6, the app re-reads only the retinas whose files changed, and redraws the maps
by itself. There is no Analyse button: the maps redraw whenever you change a setting. **Reload** opens every
retina again (use it if you changed retina folders outside the app).

### 8.3 What to map

- **Count:** the count to map in every retina (matched by name).
- **Density on the eye**, strain-corrected (recommended) or uncorrected, with **Smoothing width**,
  **Exclude outer rim** and **Map resolution**.
- **Relative to each retina's own mean** compares the pattern rather than the number of cells (100 = that
  retina's mean).
- **Put left eyes in the right-eye layout** (on by default) mirrors left eyes so that nasal is on the right for
  every retina and both eyes can be pooled. A left eye therefore looks the same way round as a right eye; it has
  not been flipped by mistake.

### 8.4 Every retina: views and panels

Under **2. View** choose **Every retina (same colour scale)**. Then, under **Every retina: what each panel
shows**:

- **Reconstructed eye (polar map)** or **Wholemount (flat-mount)**. Wholemounts are drawn dorsal up, turned to
  match the polar view's nasal/temporal side, and all at the same µm scale so sizes can be compared.
- **Heatmap**, **Heatmap with the cells on top**, **Cells on the grid (no heatmap)**, or **Cells coloured by
  density** (in the heatmap colours).
- **Cell colour** (including a colour per group), **Cell marker size**, **Cell opacity**, and a thin white edge
  around each cell.

### 8.5 Overlapping cell groups and legend

In the cell views you can draw up to three more counts on top, each in its own colour (matched by name in every
retina): **Also show cells of … in colour …**. Tick **Legend of cell groups** to label them under the figure.

### 8.6 Layout, titles and fonts

- **Layout:** Grid that fills the figure (default), All in one row, All in one column, or Set the number of
  columns. Panels are ordered by group.
- **Titles:** group (default), retina name, group and retina name, or no titles; **Panel title size**.
- Under **3. Look**: **Font (all text)** sets the font of the whole figure (Arial, Helvetica, Calibri, Times New
  Roman…), plus the colour table, colour range, D/V/N/T labels and their size, an overall title, and the figure
  width, height and resolution used when saving.

### 8.7 Group means, differences and tests

- **Group means:** the mean map of each group. *Show points covered by at least this many retinas* hides points
  that only one retina reaches.
- **Difference between two groups:** choose Group A and Group B. A − B is shown in cells/mm² or as % of
  group B.
- **Test at every point (corrected):** a Welch t-test at every point of the eye. A black outline marks where
  p < 0.05 after correcting for testing the whole eye (max-|t| permutation test, Nichols & Holmes 2002). With
  few retinas the smallest possible p is large: 3 retinas against 3 cannot go below 0.1.

### 8.8 Profiles and regions

- **Eccentricity, Dorsal-ventral and Nasal-temporal profiles:** mean ± SEM across retinas, with each retina as a
  thin line if you want.
- **Regions per retina:** density in quadrants and eccentricity bands, one dot per retina, with Welch t /
  Mann-Whitney tests for two groups (ANOVA / Kruskal-Wallis for three or more).

**4. Results** on the right lists the retinas in each group, any that were left out and why, and the
whole-eye tests.

### 8.9 Saving figures and tables

- **Figure PNG… / PDF… / SVG…** saves the view on screen at the figure size and resolution set under
  **3. Look**. Text in SVG and PDF files stays as text, in the font you chose, so you can edit titles and
  labels in Illustrator or Inkscape.
- **Save tables (summary, tests, cells)…** writes CSV files for R or Prism, including each retina's details.
- **Save everything into the experiment's results folder** writes the tables, one PDF with every view, and one
  SVG per view into a `results` folder next to the experiment file.

---

## 9. Where files are saved, common problems, citing

### Where files are saved

| File or folder | What it holds |
| --- | --- |
| `<picture>_retina/` | One retina: `retina.json` (details, scale, eye, counts), `geometry.json` (outline, marks and tears, in µm), `cells.csv` (every cell of every count), `reconstruction/`, `style.json` (your tab settings), and `results/` (exports). |
| `<picture>_cellcount_regions/` | The counting work (model, labels, review) and the ROI zips from the Save tab. CellCount 1.3 can open it too. |
| `experiment.json`, `results/`, `experiment_cache/` | An experiment, its saved figures and tables, and stored maps so that it opens quickly. |
| `~/Library/Logs/Retina Count and Map.log` | The Mac app's log, for error reports. |

### Common problems

| Problem | What to do |
| --- | --- |
| The picture and cells vanish or do not line up | Check the Scale in step 1 (hold the pointer over it to see where the value came from). A mistyped scale is the usual cause. |
| "Counting needs the microscope picture" | Use File ▸ Choose picture… and pick the .tif, .czi or .lif. |
| The step 3 dot is orange | The outline, tears, rim angle or scale changed. Click Reconstruct again. |
| A retina is left out of the experiment | See 4. Results. Usually it is not reconstructed, or has no count with the chosen name. Pick its count in the Count used column, or open it and reconstruct. |
| A retina's nasal and temporal look swapped | Check its eye in step 1, or tick Flip N/T in the experiment table. |
| Mac app: "not allowed to read its program folder" | Full Disk Access (section 2.2): remove the old entry, add the app again, and restart it. |

### Citing

Please cite both the app and the Retistruct paper. See [HOW_TO_CITE.md](../HOW_TO_CITE.md) for the full
details and BibTeX.

- Cameron M (2026). *Retina Count and Map* (version 0.5.6). https://github.com/cameronlab42/retina-count-and-map
- Sterratt DC, Lyngholm D, Willshaw DJ, Thompson ID (2013). Standard anatomical and visual space for the mouse
  retina: computational reconstruction and transformation of flattened retinae with the Retistruct package.
  *PLoS Comput Biol* 9(2): e1002921. https://doi.org/10.1371/journal.pcbi.1002921
- For the corrected point-by-point test: Nichols TE & Holmes AP (2002). Nonparametric permutation tests for
  functional neuroimaging: a primer with examples. *Hum Brain Mapp* 15: 1–25.

Retistruct and this app are licensed under CC BY-NC-SA 4.0.
