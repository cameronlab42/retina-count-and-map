"""
RetinaMap desktop app (Tkinter + matplotlib): mark up tears, reconstruct, make heatmaps.
"""
from __future__ import annotations

import math
import os
import queue
import sys
import threading
import traceback

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from . import __version__
from .reconstruct import RetistructError, NA
from .folder import Dataset, SavedReconstruction, load_display_image, run_reconstruction
from . import density as D
from .imagej_import import build_folder, COLOURS, set_folder_scale, add_cell_group, write_datapoints
from .folder import read_datapoints
from . import figures as FG
from . import visual as VIS
from . import rimcheck as RC
from . import eyemeasure as EM
from . import settings as ST
from . import colocalise as CL
from . import tiling as TL
import re

MIRRORS = ["None", "Left-right (dorsal stays at top)", "Top-bottom (Retistruct DV flip)"]

TEAR_COLS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6", "#bcf60c",
             "#008080", "#9a6324", "#800000", "#808000", "#000075"]

HELP = """RetinaMap  (version %s)

A Python version of the Retistruct reconstruction plus the cell-density heatmap.

WORKFLOW
1. Make a folder from your ImageJ exports: File > New folder from ImageJ files...
   (contour, cell centroids or ROI sets, the flat-mount image, and the micrometres per pixel).
   Or open an existing Retistruct folder: File > Open folder...
2. Mark up tab:
   - Add tear: click the apex (the inner end of the cut), then the two points where the cut meets
     the rim. The order does not matter; the app works out which is which. Points snap to the outline.
   - Mark dorsal (or nasal): click the outline at the dorsal (or nasal) pole of the rim.
   - Set the rim angle, measured from the optic pole (degrees; 90 = hemisphere, 111.5 = adult mouse,
     the default). Retistruct's phi0 is this minus 90. Set the eye (left / right).
   - If the microscope mirrors the image, set "Image is mirrored": every wholemount view is then
     shown mirrored to match the reconstruction.
   - Save markup. The files (markup.csv, T.csv, P.csv) are the same as Retistruct's.
3. Reconstruct tab: click Reconstruct. This takes from a few seconds to a few minutes.
   The result is saved in the folder (reconstruction.npz, cells_spherical.csv).
   Grid spacing and labels are under the tick boxes. "Save wholemount + reconstruction side by
   side" saves both views in one PNG.
4. Heatmap tab: choose the method and settings, then export PNG / PDF / SVG / grid CSV.
   Methods: Strain-corrected (recommended), Uncorrected (sphere), Wholemount (as imaged).

VISUAL FIELD (Sterratt et al. 2013, Fig. 6)
Mark the optic disc on the Mark up tab ("Mark optic disc", then Save markup) if you want to aim the
eye by it. The Visual field tab projects the reconstructed retina into head-centred visual space:
the retina is inverted through the centre of the eye, its rim is put 90° from the optic axis, and
the eye is pointed along the optic axis (default 64° azimuth, 22° elevation; Fig. 6C/E) or so that
the optic disc lands at 60° azimuth, 35° elevation (Fig. 6D). Front view = orthographic projection
of the frontal field (Fig. 6C/D); Whole visual field = sinusoidal projection (Fig. 6E). Show cells
as dots, the density heatmap (Heatmap tab settings), or both. Azimuth is positive in the left visual
field; by default the left field is drawn on the right, as in Retistruct (tick the box to mirror).
The star (*) is the optic axis (the pole of the reconstruction). "Binocular zone" shades the field
seen by both eyes, assuming the other eye is this one's mirror image (52° wide at the horizon for
the default 64° axis). Its colour and opacity are set on the Heatmap tab, which can also show the
zone on the retina (circle and wholemount heatmaps).

TWO EYES (optional; one eye is the usual case)
Visual field tab, "Second eye": tick "Add the other eye of the same animal" and choose the other eye's
folder (it must be reconstructed, with its Eye set to the other side). Both eyes are aimed with the
same settings, each in its own side of the head, and drawn on one plot with one colour scale (where
both see, the heatmap shows the mean, the sum, or the first eye). The binocular zone then uses the
real second eye instead of the mirror image, on the Heatmap tab too, and the cell CSV gets an "eye"
column. "This eye mirrored" uses a mirror image of the open eye as a stand-in, for testing.
Opening another folder switches the second eye off again.

TILING (tab 6): is a cell type a regular mosaic, and do its dendrites tile the retina?
Tick one or more cell groups (each is analysed on its own), choose the reconstructed retina (true areas
on the eye; tear gaps are not counted) or the wholemount, enter the expected dendritic field diameter and
click Analyse tiling. Voronoi: each cell's domain = the patch of retina closer to it than to any other cell
of its group; domains cut by the margin or a tear (grey) are left out. NNRI (nearest-neighbour regularity
index) and VDRI (Voronoi domain regularity index) = mean / SD; random patterns give about 1.9, regular
mosaics 3 or more; each is compared with random patterns of the same number of cells in the same tissue.
Density recovery profile (Rodieck 1991): density at each distance from a cell; a dip near 0 = exclusion
zone (effective radius; packing factor 0-1 compared with a perfect hexagonal mosaic). Coverage factor =
density x dendritic field area: about 1 = tiling without overlap, higher = overlap. The Coverage view shows
how many fields cover each point. Save all results writes the figures, CSVs and a report.

SETTINGS
"Default folder..." (top bar, or File menu): Open folder and New folder start there.
File > Save current display settings as defaults: the Reconstruct, Heatmap and Visual field settings
(and the Mark up tab's show options) are used every time RetinaMap starts. Rim angles, eye, mirror,
the cell group and the second eye are not included because they belong to each retina. File > Reset
display settings goes back to the ones that came with this copy of the app. Saving also writes them
into the app (retinamap/display_defaults.json), so copies made from this folder start with them.

RECONSTRUCT TAB: POINTS, GRID, TITLE
"Points to show" lists every cell group (with its cell count, n=; the ✕ deletes the group) with a tick box, its own marker size ("auto" = the Marker size
slider) and colour, so any combination can be shown together; All / None tick or clear them all.
"Grid colour" sets one colour for the grid (auto = the usual colours). The Title box starts as the
folder's name without the words retistruct / retinamap (also on the Heatmap and Visual field tabs when a
folder is opened) and can be edited; clear it for no title. Titles are not part of the saved defaults.
The left panel scrolls.

HEATMAP DOTS COLOURED BY DENSITY (Heatmap tab, Overlays)
Tick "Show cells" and "Colour cells by local density": each cell dot takes the colour of the density map at
its position (same colour table and colour range as the heatmap), densest cells on top, as in Puller et al.
Untick "Show the heatmap behind the cells" for dots only, or keep the heatmap for dots on the map (the dots
then have an outline so they stay visible; change it with "Dot outline"). Works in all three density views.

CO-LOCALISATION (tab 5)
For two markers counted separately on the same image (e.g. c-Fos and dipRGCs). Choose Marker A and
Marker B and a tolerance, then "Find co-localised cells". Cells closer than the tolerance are paired
one-to-one, closest pairs first, so a cell is never counted twice. Only cells inside the outline are
used. The summary gives A+B, A only, B only and the %% of each marker that is positive for the other.
Tolerance: keep it under half the smallest soma diameter (5 µm for 8-20 µm somata) so touching
neighbours are not paired. The histogram shows the distance from every A cell to its nearest B cell;
true double-labelled cells form a peak near 0. The red line is chance: the whole B pattern is moved by
30-100 µm many times and re-paired, which gives the number of pairs expected by coincidence. A
"suggested tolerance" appears when the observed counts fall to chance level. Tick "Correct a constant
shift" only when A and B were drawn on different images. "Add as a cell group" has three buttons: A+ B+
(the paired cells), A+ B- (A cells with no B partner) and B+ A- (B cells with no A partner); each adds
the cells as a new group for the Reconstruct, Heatmap and Visual field tabs (until the folder is
reopened); "Save cell list" writes every cell with its status (A+B, A only, B only) and pair distance.
"Save ROI.zip of the pairs" writes an ImageJ ROI zip with a circle on the A cell and one on the B cell
of every pair (named 001_A, 001_B, ... so pairs sit together) for checking on the raw image: drag the zip
onto ImageJ, then ROI Manager > Show All.
Chance rule of thumb: real co-localisation = more than 3 SD above the chance mean (p < 0.01); within
2 SD it cannot be told from chance. False matches (chance pairs as a %% of your pairs): under 5%% fine,
5-10%% acceptable (state it, or report observed minus chance), over 10%% lower the tolerance.

CHOOSE THE PICTURE
File > Choose picture...: show another picture of the folder, e.g. another channel or all channels
overlaid in colour. CellCount puts one picture per channel and an overlay in the folder's 'pictures'
folder; any picture of the same framing can be added there. The choice is kept for the folder; the
reconstruction and the cells are not changed.

REPLACE THE PICTURE
File > Replace picture (image.png)...: swap the folder's picture for another image of the same
flat-mount (another channel, a brighter export). It must have the same pixel grid as the contour and
cells; a scaled copy of the same framing is resized to fit, a different shape is refused. The
reconstruction is kept; the views and the reconstructed picture use the new image.

MISSING PERIPHERY (Rim check, Reconstruct tab)
The reconstruction fits the eye's size to the tissue, so it cannot see that peripheral retina was cut
away. Rim check takes the eye's size (published adult mouse average, 16.17 ± 2.53 mm² complete
retina, or your own area or radius) and estimates the rim angle the tissue reaches and the width of
the missing band. With the optic disc marked it also measures the distance from the disc to each
stretch of retinal margin and flags petals that look trimmed. "Use the estimated rim angle" sets the
rim angle to what the tissue reaches and the "Full eye rim angle" (Mark up tab) to the whole eye's,
which the visual field and binocular zone then use, and reconstructs.

EYE MEASUREMENTS (calipers)
"Eye measurements..." (top bar) stores this eye's two equatorial diameters (dorsal-ventral and
nasal-temporal), optional axial length, animal ID, strain, sex, age and whether the retina is
complete, in eye.json in the folder and as one row in the lab tally CSV (File > Choose eye
measurements tally file to move it). Calipers measure the outside of the eye and the flat-mount
shrinks differently, so complete retinas set a lab factor = retinal radius from the flat-mount /
caliper radius (same strain and age when there are 3 or more). For complete retinas set the
whole eye's rim angle (111.5 for adult mouse). Rim check's "Measured eye" option then uses
caliper radius x lab factor (or a factor you type) as this eye's size.

PICTURE ONLY (no cells)
Make the folder with the contour, the image and the micrometres per pixel, and no cell files.
Mark up and reconstruct as usual. The polar view on the Reconstruct tab shows the picture warped
onto the reconstructed retina ("Picture" tick box). "Save reconstructed picture (PNG)..." saves it
at full resolution, transparent outside the retina. The Summary PDF then has four panels.

Mouse: use the toolbar under each plot to zoom (magnifier) and pan (cross arrows); click the
toolbar button again to go back to clicking points. Home resets the view.

CITATION
Please cite Retistruct when you use this app:
Sterratt DC, Lyngholm D, Willshaw DJ, Thompson ID (2013) Standard anatomical and visual space for the
mouse retina: computational reconstruction and transformation of flattened retinae with the Retistruct
package. PLoS Comput Biol 9(2): e1002921. https://doi.org/10.1371/journal.pcbi.1002921

LICENCE
This app is a port of Retistruct (David Sterratt, CC BY-NC-SA 4.0) and is shared under the same licence:
non-commercial use, with attribution, and changes shared under the same terms. See LICENSE.txt.
"""


def folder_title(folder):
    """The folder's name without the words retistruct / retinamap, for plot titles
    (retinamap_3438 -> 3438, Ret1_Opn4_GCL_retistruct -> Ret1_Opn4_GCL)."""
    base = os.path.basename(os.path.normpath(folder))
    t = re.sub(r"(?i)retistruct|retinamap", "", base)
    t = re.sub(r"([_\-\s])[_\-\s]+", r"\1", t).strip("_- ")
    return t or base


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("RetinaMap - retina reconstruction and density heatmaps")
        self.geometry("1350x880")
        self.minsize(1000, 680)
        self.q = queue.Queue()
        self.ds = None
        self.rec = None
        self.img = None
        self.mode = tk.StringVar(value="tear")
        self.pending = []
        self.busy = False
        self._dm = None
        self._dm_key = None
        self._sliders = {}   # tk variable name -> ttk.Scale, so saved defaults can move the slider too
        self._e2 = None      # second eye for the Visual field tab: dict(folder, rec, od, ds) when loaded
        self._build_menu()
        self._build_ui()
        self._apply_display_defaults()
        self.after(100, self._poll)

    # ------------------------------------------------------------------ layout
    def _build_menu(self):
        m = tk.Menu(self)
        f = tk.Menu(m, tearoff=0)
        f.add_command(label="New folder from ImageJ files...", command=self.new_from_imagej)
        f.add_command(label="Open folder...", command=self.open_folder)
        f.add_separator()
        f.add_command(label="Change µm per pixel...", command=self.change_scale)
        f.add_command(label="Choose picture...", command=self.choose_picture)
        f.add_command(label="Replace picture (image.png)...", command=self.replace_image)
        f.add_command(label="Add cells (another ROI set)...", command=self.add_cells)
        f.add_command(label="Eye measurements (calipers)...", command=self.eye_measurements)
        f.add_command(label="Choose eye measurements tally file...", command=self.choose_tally)
        f.add_command(label="Summary PDF...", command=self.summary_pdf)
        f.add_separator()
        f.add_command(label="Default folder for Open / New...", command=self.choose_default_folder)
        f.add_command(label="Save current display settings as defaults", command=self.save_display_defaults)
        f.add_command(label="Reset display settings to the app's defaults", command=self.reset_display_defaults)
        f.add_separator()
        f.add_command(label="Quit", command=self.destroy)
        m.add_cascade(label="File", menu=f)
        h = tk.Menu(m, tearoff=0)
        h.add_command(label="How to use / citation", command=lambda: self.nb.select(self.tab_help))
        m.add_cascade(label="Help", menu=h)
        self.config(menu=m)

    def _build_ui(self):
        top = ttk.Frame(self, padding=(8, 6))
        top.pack(fill="x")
        ttk.Button(top, text="New folder from ImageJ files...", command=self.new_from_imagej).pack(side="left")
        ttk.Button(top, text="Open folder...", command=self.open_folder).pack(side="left", padx=6)
        ttk.Button(top, text="Change µm/px...", command=self.change_scale).pack(side="left", padx=(12, 0))
        ttk.Button(top, text="Add cells...", command=self.add_cells).pack(side="left", padx=6)
        ttk.Button(top, text="Eye measurements...", command=self.eye_measurements).pack(side="left")
        ttk.Button(top, text="Default folder...", command=self.choose_default_folder).pack(side="right")
        self.folder_lbl = ttk.Label(top, text="No folder open", foreground="#555")
        self.folder_lbl.pack(side="left", padx=10)
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True)
        self.tab_mark = ttk.Frame(self.nb)
        self.tab_rec = ttk.Frame(self.nb)
        self.tab_heat = ttk.Frame(self.nb)
        self.tab_vis = ttk.Frame(self.nb)
        self.tab_col = ttk.Frame(self.nb)
        self.tab_tile = ttk.Frame(self.nb)
        self.tab_help = ttk.Frame(self.nb)
        self.nb.add(self.tab_mark, text="  1. Mark up  ")
        self.nb.add(self.tab_rec, text="  2. Reconstruct  ")
        self.nb.add(self.tab_heat, text="  3. Heatmap  ")
        self.nb.add(self.tab_vis, text="  4. Visual field  ")
        self.nb.add(self.tab_col, text="  5. Co-localisation  ")
        self.nb.add(self.tab_tile, text="  6. Tiling  ")
        self.nb.add(self.tab_help, text="  Help  ")
        self._build_markup_tab()
        self._build_reconstruct_tab()
        self._build_heatmap_tab()
        self._build_visual_tab()
        self._build_coloc_tab()
        self._build_tiling_tab()
        txt = tk.Text(self.tab_help, wrap="word", padx=14, pady=10, font=("TkDefaultFont", 11))
        txt.insert("1.0", HELP % __version__)
        txt.config(state="disabled")
        txt.pack(fill="both", expand=True)
        self.status = ttk.Label(self, text="", anchor="w", padding=(8, 3))
        self.status.pack(fill="x", side="bottom")

    def _plot_area(self, parent):
        frame = ttk.Frame(parent)
        fig = Figure(figsize=(7, 6), dpi=100)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        tb = NavigationToolbar2Tk(canvas, frame, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        return frame, fig, canvas, tb

    # ---- mark up tab
    def _build_markup_tab(self):
        left = ttk.Frame(self.tab_mark, padding=8, width=300)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        pf, self.fig_m, self.can_m, self.tb_m = self._plot_area(self.tab_mark)
        pf.pack(side="left", fill="both", expand=True)
        self.can_m.mpl_connect("button_press_event", self._on_click_markup)

        ttk.Label(left, text="Click mode", font=("TkDefaultFont", 11, "bold")).pack(anchor="w")
        for val, lab in (("tear", "Add tear (3 clicks)"), ("delete", "Delete tear (click near it)"),
                         ("dorsal", "Mark dorsal pole"), ("nasal", "Mark nasal pole"),
                         ("od", "Mark optic disc (click its centre)")):
            ttk.Radiobutton(left, text=lab, value=val, variable=self.mode,
                            command=self._mode_changed).pack(anchor="w", pady=1)
        self.hint = ttk.Label(left, text="", wraplength=280, foreground="#1a5fb4")
        self.hint.pack(anchor="w", pady=(6, 8))
        ttk.Separator(left).pack(fill="x", pady=6)
        g = ttk.Frame(left)
        g.pack(fill="x")
        ttk.Label(g, text="Rim angle from pole (deg)").grid(row=0, column=0, sticky="w")
        self.phi0_var = tk.DoubleVar(value=111.5)
        sb = ttk.Spinbox(g, from_=60, to=179, increment=0.5, textvariable=self.phi0_var, width=7,
                         command=self._markup_changed)
        sb.grid(row=0, column=1, padx=4)
        sb.bind("<FocusOut>", lambda e: self._markup_changed())
        sb.bind("<Return>", lambda e: self._markup_changed())
        self.phi0_note = ttk.Label(g, text="", foreground="#555")
        self.phi0_note.grid(row=2, column=0, columnspan=2, sticky="w")
        ttk.Label(g, text="Full eye rim angle (deg)").grid(row=3, column=0, sticky="w")
        self.rimfull_var = tk.StringVar(value="")
        rf = ttk.Entry(g, textvariable=self.rimfull_var, width=7)
        rf.grid(row=3, column=1, padx=4)
        rf.bind("<FocusOut>", lambda e: self._markup_changed())
        rf.bind("<Return>", lambda e: self._markup_changed())
        ttk.Label(g, text="Leave blank unless peripheral retina is missing: then set the rim angle to what the "
                          "tissue reaches (see Rim check on the Reconstruct tab) and this to the whole eye's "
                          "(111.5). Used for the visual field and binocular zone.", wraplength=280,
                  foreground="#555").grid(row=4, column=0, columnspan=2, sticky="w")
        ttk.Label(g, text="Eye").grid(row=1, column=0, sticky="w", pady=4)
        self.side_var = tk.StringVar(value="Right")
        cb = ttk.Combobox(g, values=["Right", "Left"], textvariable=self.side_var, width=7, state="readonly")
        cb.grid(row=1, column=1, padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self._markup_changed())
        ttk.Label(left, text="Image is mirrored (e.g. by the microscope):").pack(anchor="w", pady=(6, 0))
        self.mirror_var = tk.StringVar(value=MIRRORS[0])
        mc = ttk.Combobox(left, values=MIRRORS, textvariable=self.mirror_var, state="readonly", width=34)
        mc.pack(anchor="w", pady=2)
        mc.bind("<<ComboboxSelected>>", lambda e: self._markup_changed())
        ttk.Label(left, text="The mirror is applied to every wholemount view, the reconstruction and heatmaps; "
                             "reconstruct again after changing it.", wraplength=280, foreground="#555").pack(anchor="w")
        ttk.Separator(left).pack(fill="x", pady=6)
        self.show_cells_m = tk.BooleanVar(value=True)
        ttk.Checkbutton(left, text="Show cells", variable=self.show_cells_m,
                        command=self.draw_markup).pack(anchor="w")
        self.show_img_m = tk.BooleanVar(value=True)
        ttk.Checkbutton(left, text="Show image", variable=self.show_img_m,
                        command=self.draw_markup).pack(anchor="w")
        self.show_pts_m = tk.BooleanVar(value=False)
        ttk.Checkbutton(left, text="Show outline points", variable=self.show_pts_m,
                        command=self.draw_markup).pack(anchor="w")
        ttk.Separator(left).pack(fill="x", pady=6)
        ttk.Button(left, text="Undo last tear", command=self.undo_tear).pack(fill="x", pady=2)
        ttk.Button(left, text="Clear current clicks", command=self.clear_pending).pack(fill="x", pady=2)
        ttk.Button(left, text="Save markup", command=self.save_markup).pack(fill="x", pady=(10, 2))
        self.tear_info = ttk.Label(left, text="", wraplength=280, justify="left")
        self.tear_info.pack(anchor="w", pady=8)
        self._mode_changed()

    # ---- reconstruct tab
    def _build_reconstruct_tab(self):
        outer = ttk.Frame(self.tab_rec, width=345)
        outer.pack(side="left", fill="y")
        outer.pack_propagate(False)
        cnv = tk.Canvas(outer, highlightthickness=0, width=330)
        sbr = ttk.Scrollbar(outer, orient="vertical", command=cnv.yview)
        left = ttk.Frame(cnv, padding=8)
        left.bind("<Configure>", lambda e: cnv.configure(scrollregion=cnv.bbox("all")))
        cnv.create_window((0, 0), window=left, anchor="nw", width=325)
        cnv.configure(yscrollcommand=sbr.set)
        cnv.pack(side="left", fill="both", expand=True)
        sbr.pack(side="right", fill="y")
        cnv.bind_all("<MouseWheel>", lambda e: cnv.yview_scroll(int(-1 * (e.delta / 120)) if abs(e.delta) >= 120 else
                                                                (-1 if e.delta > 0 else 1), "units")
                     if self._under(e, outer) else None, add="+")
        cnv.bind_all("<Button-4>", lambda e: cnv.yview_scroll(-1, "units") if self._under(e, outer) else None, add="+")
        cnv.bind_all("<Button-5>", lambda e: cnv.yview_scroll(1, "units") if self._under(e, outer) else None, add="+")
        self.rv_cnv, self.rv_left = cnv, left
        pf, self.fig_r, self.can_r, self.tb_r = self._plot_area(self.tab_rec)
        pf.pack(side="left", fill="both", expand=True)
        self.rec_btn = ttk.Button(left, text="Reconstruct", command=self.reconstruct)
        self.rec_btn.pack(fill="x")
        self.stop_flag = False
        ttk.Button(left, text="Stop", command=self._stop).pack(fill="x", pady=4)
        self.pbar = ttk.Progressbar(left, maximum=1.0)
        self.pbar.pack(fill="x", pady=4)
        self.rec_summary = ttk.Label(left, text="", wraplength=310, justify="left")
        self.rec_summary.pack(anchor="w", pady=6)
        self.rv_grid = tk.BooleanVar(value=True)
        self.rv_cells = tk.BooleanVar(value=True)
        self.rv_tears = tk.BooleanVar(value=True)
        self.rv_mesh = tk.BooleanVar(value=False)
        self.rv_view = tk.StringVar(value="polar")
        ttk.Label(left, text="View").pack(anchor="w")
        for v, l in (("polar", "Polar plot (reconstructed retina)"), ("flat", "Flat-mount with Retistruct gridlines")):
            ttk.Radiobutton(left, text=l, value=v, variable=self.rv_view, command=self.draw_recon).pack(anchor="w")
        self.rv_img = tk.BooleanVar(value=True)
        self.rv_sb = tk.BooleanVar(value=True)
        self.rv_dup = tk.BooleanVar(value=True)
        for var, lab in ((self.rv_grid, "Gridlines"), (self.rv_cells, "Cells"), (self.rv_tears, "Tears (polar view)"),
                         (self.rv_mesh, "Mesh"), (self.rv_img, "Picture (warped in polar view)"),
                         (self.rv_sb, "Scale bar (flat-mount view)"),
                         (self.rv_dup, "Flat-mount: rotate so dorsal is at the top")):
            ttk.Checkbutton(left, text=lab, variable=var, command=self.draw_recon).pack(anchor="w")
        self.rv_glab = tk.BooleanVar(value=True)
        gf = ttk.Frame(left)
        gf.pack(fill="x")
        ttk.Checkbutton(gf, text="Grid labels (30°, 60°...)", variable=self.rv_glab,
                        command=self.draw_recon).pack(side="left")
        self.rv_gstep = tk.StringVar(value="15")
        gs = ttk.Combobox(gf, textvariable=self.rv_gstep, values=["10", "15", "20", "30", "45"], width=4)
        gs.pack(side="right")
        ttk.Label(gf, text="spacing (°)").pack(side="right", padx=3)
        gs.bind("<<ComboboxSelected>>", lambda e: self.draw_recon())
        gs.bind("<Return>", lambda e: self.draw_recon())
        self.rv_gcol = tk.StringVar(value="auto")
        gcf = ttk.Frame(left)
        gcf.pack(fill="x", pady=1)
        ttk.Label(gcf, text="Grid colour").pack(side="left")
        gcc = ttk.Combobox(gcf, textvariable=self.rv_gcol, width=9,
                           values=["auto", "white", "black", "grey", "red", "blue", "cyan", "yellow", "magenta",
                                   "orange", "lime"])
        gcc.pack(side="right")
        gcc.bind("<<ComboboxSelected>>", lambda e: self.draw_recon())
        gcc.bind("<Return>", lambda e: self.draw_recon())
        self.rv_title = tk.StringVar(value="")
        tf = ttk.Frame(left)
        tf.pack(fill="x", pady=1)
        ttk.Label(tf, text="Title").pack(side="left")
        te = ttk.Entry(tf, textvariable=self.rv_title, width=24)
        te.pack(side="right")
        te.bind("<Return>", lambda e: self.draw_recon())
        te.bind("<FocusOut>", lambda e: self.draw_recon())
        self.rv_num = {}

        def rscale(name, text, lo, hi, val, step):
            f = ttk.Frame(left)
            f.pack(fill="x")
            ttk.Label(f, text=text, width=19).pack(side="left")
            v = tk.DoubleVar(value=val)
            self.rv_num[name] = v
            lab = ttk.Label(f, text="%g" % val, width=5, anchor="e")
            sc = ttk.Scale(f, from_=lo, to=hi, orient="horizontal",
                           command=lambda x, v=v, lab=lab, st=step: (v.set(round(float(x) / st) * st),
                                                                     lab.config(text="%g" % v.get())))
            sc.set(val)
            self._sliders[str(v)] = sc
            sc.pack(side="left", fill="x", expand=True)
            lab.pack(side="left")
            sc.bind("<ButtonRelease-1>", lambda e: self.draw_recon())

        rscale("cell_size", "Marker size", 0.5, 10, 2.5, 0.5)
        rscale("cell_alpha", "Marker opacity", 0.1, 1, 0.8, 0.05)
        rscale("tear_lw", "Tear line width", 0.5, 6, 2.0, 0.5)
        rscale("grid_alpha", "Grid opacity", 0.05, 1, 0.5, 0.05)
        rscale("label_size", "N/D/T/V label size", 6, 30, 13, 1)
        rscale("sb_fs", "Scale bar text size", 5, 30, 10, 1)
        rscale("sb_lw", "Scale bar thickness", 1, 10, 3, 0.5)
        hf = ttk.Frame(left)
        hf.pack(fill="x", pady=(6, 0))
        ttk.Label(hf, text="Points to show: tick, size, colour").pack(side="left")
        ttk.Button(hf, text="None", width=5, command=lambda: self._rv_all(False)).pack(side="right")
        ttk.Button(hf, text="All", width=4, command=lambda: self._rv_all(True)).pack(side="right", padx=2)
        self.rv_gframe = ttk.Frame(left)
        self.rv_gframe.pack(fill="x")
        self.rv_gvars = {}
        self.rv_gnames = None
        sf = ttk.Frame(left)
        sf.pack(fill="x", pady=(8, 2), after=self.rec_summary)
        ttk.Label(sf, text="Save plot:").pack(side="left")
        for ext in ("png", "pdf", "svg"):
            ttk.Button(sf, text=ext.upper(), width=5,
                       command=lambda e=ext: self._save_fig(self.fig_r, "reconstruction_" + self.rv_view.get(), e)
                       ).pack(side="left", padx=2)
        ttk.Button(left, text="Summary PDF...", command=self.summary_pdf).pack(fill="x", pady=2, after=sf)
        ttk.Button(left, text="Rim check (missing periphery?)...", command=self.rim_check).pack(fill="x", pady=2, after=sf)
        self.warp_btn = ttk.Button(left, text="Save reconstructed picture (PNG)...", command=self.save_warped)
        self.warp_btn.pack(fill="x", pady=2, after=sf)
        ttk.Button(left, text="Save wholemount + reconstruction side by side (PNG)...",
                   command=self.save_pair).pack(fill="x", pady=2, after=sf)
        self._warp = None
        ttk.Label(left, text="Log").pack(anchor="w", pady=(10, 0))
        self.log = tk.Text(left, height=6, wrap="word", font=("TkFixedFont", 9), width=36)
        self.log.pack(fill="x")

    # ---- heatmap tab
    def _build_heatmap_tab(self):
        outer = ttk.Frame(self.tab_heat, width=360)
        outer.pack(side="left", fill="y")
        outer.pack_propagate(False)
        cnv = tk.Canvas(outer, highlightthickness=0, width=345)
        sb = ttk.Scrollbar(outer, orient="vertical", command=cnv.yview)
        left = ttk.Frame(cnv, padding=8)
        left.bind("<Configure>", lambda e: cnv.configure(scrollregion=cnv.bbox("all")))
        cnv.create_window((0, 0), window=left, anchor="nw")
        cnv.configure(yscrollcommand=sb.set)
        cnv.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        def _wheel(e):
            cnv.yview_scroll(int(-1 * (e.delta / 120)) if abs(e.delta) >= 120 else (-1 if e.delta > 0 else 1), "units")
        cnv.bind_all("<MouseWheel>", lambda e: _wheel(e) if self._under(e, outer) else None)
        cnv.bind_all("<Button-4>", lambda e: cnv.yview_scroll(-1, "units") if self._under(e, outer) else None)
        cnv.bind_all("<Button-5>", lambda e: cnv.yview_scroll(1, "units") if self._under(e, outer) else None)

        pf, self.fig_h, self.can_h, self.tb_h = self._plot_area(self.tab_heat)
        pf.pack(side="left", fill="both", expand=True)
        V = self.hv = {}

        def sec(t):
            ttk.Label(left, text=t, font=("TkDefaultFont", 10, "bold")).pack(anchor="w", pady=(10, 2))

        def var(name, val):
            v = tk.BooleanVar(value=val) if isinstance(val, bool) else (
                tk.DoubleVar(value=val) if isinstance(val, float) else (
                    tk.IntVar(value=val) if isinstance(val, int) else tk.StringVar(value=val)))
            V[name] = v
            return v

        def check(name, text, val, compute=False):
            ttk.Checkbutton(left, text=text, variable=var(name, val),
                            command=self._heat_compute if compute else self._heat_redraw).pack(anchor="w")

        def scale(name, text, lo, hi, val, step, compute=True):
            f = ttk.Frame(left)
            f.pack(fill="x")
            ttk.Label(f, text=text).pack(anchor="w")
            v = var(name, val)
            lab = ttk.Label(f, text=str(val), width=6)
            s = ttk.Scale(f, from_=lo, to=hi, orient="horizontal",
                          command=lambda x, v=v, lab=lab, st=step: (v.set(round(float(x) / st) * st if isinstance(v, tk.DoubleVar) else int(round(float(x) / st) * st)),
                                                                    lab.config(text=("%g" % v.get()))))
            s.set(val)
            self._sliders[str(v)] = s
            s.pack(side="left", fill="x", expand=True)
            lab.pack(side="left")
            s.bind("<ButtonRelease-1>", lambda e: self._heat_compute() if compute else self._heat_redraw())

        def combo(name, text, values, val, compute=False, width=14):
            f = ttk.Frame(left)
            f.pack(fill="x", pady=1)
            ttk.Label(f, text=text).pack(side="left")
            c = ttk.Combobox(f, values=values, textvariable=var(name, val), state="readonly", width=width)
            c.pack(side="right")
            c.bind("<<ComboboxSelected>>", lambda e: self._heat_compute() if compute else self._heat_redraw())
            return c

        def entry(name, text, val, width=10):
            f = ttk.Frame(left)
            f.pack(fill="x", pady=1)
            ttk.Label(f, text=text).pack(side="left")
            e = ttk.Entry(f, textvariable=var(name, val), width=width)
            e.pack(side="right")
            e.bind("<Return>", lambda ev: self._heat_redraw())
            e.bind("<FocusOut>", lambda ev: self._heat_redraw())

        sec("1. Data")
        self.group_combo = combo("group", "Cell group", [], "", compute=True)
        # the Visual field tab follows the Heatmap tab's cell group when it is changed here (it can still be
        # changed there afterwards; its footnote names the group and density method it is showing)
        self.group_combo.bind("<<ComboboxSelected>>", lambda e: self._sync_vis_group(), add="+")
        sec("2. Density estimate")
        f = ttk.Frame(left)
        f.pack(fill="x")
        var("method", "strain")
        for val, lab in (("strain", "Strain-corrected (recommended)"), ("sphere", "Uncorrected (on the sphere)"),
                         ("flat", "Wholemount (flat-mount, as imaged)")):
            ttk.Radiobutton(f, text=lab, value=val, variable=V["method"], command=self._heat_compute).pack(anchor="w")
        scale("bw", "Smoothing width (µm)", 50, 1000, 300, 10)
        scale("rim", "Exclude outer rim (µm)", 0, 300, 75, 5)
        scale("grid", "Map resolution (pixels)", 60, 300, 160, 10)
        sec("3. Colour scale")
        var("scale_mode", "auto")
        f = ttk.Frame(left)
        f.pack(fill="x")
        for val, lab in (("auto", "Auto"), ("pct", "Percentile"), ("manual", "Manual")):
            ttk.Radiobutton(f, text=lab, value=val, variable=V["scale_mode"], command=self._heat_redraw).pack(side="left")
        entry("pmin", "Low percentile", "0")
        entry("pmax", "High percentile", "99")
        entry("vmin", "Manual min (cells/mm²)", "")
        entry("vmax", "Manual max (cells/mm²)", "")
        ttk.Button(left, text="Fill manual min/max from data", command=self._fill_range).pack(anchor="w", pady=2)
        check("logscale", "Logarithmic scale", False)
        sec("4. Colour table (LUT)")
        combo("lut", "LUT", D.LUTS, "inferno")
        check("rev", "Reverse", False)
        scale("nlev", "Colour steps", 4, 256, 100, 1, compute=False)
        sec("5. Overlays")
        check("points", "Show cells", True)
        check("pt_by_density", "Colour cells by local density (same colour table)", False)
        check("heat_show", "Show the heatmap behind the cells", True)
        c_edge = combo("pt_edge", "Dot outline (density dots)", ["white", "black", "grey", "none"], "white")
        scale("pt_size", "Cell size", 0.5, 8, 2.0, 0.5, compute=False)
        scale("pt_alpha", "Cell opacity", 0.1, 1, 0.6, 0.05, compute=False)
        c_col = combo("pt_col", "Cell colour (single colour)",
                      ["white", "black", "cyan", "lime", "red", "magenta", "yellow", "grey"], "white")

        def _dens_state(*_):                       # one colour OR colour by density, never both
            on = bool(V["pt_by_density"].get())
            c_col.config(state="disabled" if on else "readonly")
            c_edge.config(state="readonly" if on else "disabled")
        V["pt_by_density"].trace_add("write", _dens_state)
        _dens_state()
        check("outline", "Outline", True)
        check("poles", "N / D / T / V labels", True)
        scale("label_size", "N / D / T / V label size", 6, 30, 11.0, 1, compute=False)
        check("grid_on", "Gridlines (polar views)", False)
        combo("grid_step", "Grid spacing (deg)", ["10", "15", "20", "30", "45"], "30", width=6)
        check("grid_labels", "Grid labels (30°, 60°...)", True)
        scale("grid_alpha", "Grid opacity", 0.05, 1, 0.3, 0.05, compute=False)
        combo("grid_col", "Grid colour", ["grey", "white", "black", "cyan", "red", "yellow"], "grey")
        check("seams", "Tear seams", False)
        combo("seam_col", "Seam colour", ["red", "white", "black", "cyan", "yellow", "magenta"], "red")
        check("bino", "Binocular zone", False)
        combo("bino_col", "Binocular zone colour", ["cyan", "white", "lime", "teal", "magenta", "yellow", "blue",
                                                     "red", "black", "grey"], "cyan")
        scale("bino_alpha", "Binocular zone opacity (0 = outline only)", 0, 1, 0.3, 0.05, compute=False)
        ttk.Label(left, text="The binocular zone uses the eye's aim set on the Visual field tab (optic axis or "
                             "optic disc); the other eye is assumed to be its mirror image. Colour and opacity also "
                             "apply to the Visual field plots.", wraplength=310, foreground="#555").pack(anchor="w")
        scale("contours", "Contour lines (0 = off)", 0, 20, 0, 1, compute=False)
        check("scalebar", "Scale bar", True)
        scale("sb_len", "Scale bar length (x)", 0.5, 2.0, 1.0, 0.1, compute=False)
        scale("sb_lw", "Scale bar thickness", 1, 10, 3.0, 0.5, compute=False)
        scale("sb_fs", "Scale bar text size", 5, 30, 10.0, 1, compute=False)
        ttk.Label(left, text="Wholemount view only:", foreground="#555").pack(anchor="w", pady=(6, 0))
        check("underlay", "Show the flat-mount image underneath", False)
        scale("heat_alpha", "Heatmap opacity over image", 0.1, 1, 0.75, 0.05, compute=False)
        check("dorsal_up", "Rotate so dorsal is at the top", True, compute=True)
        check("rimline", "Edge of counted area", True)
        sec("6. Labels and background")
        entry("title", "Title", "Cell density", width=20)
        entry("cb_label", "Colour-bar label", "cells/mm²", width=14)
        check("colorbar", "Show colour bar", True)
        combo("bg", "Background", ["white", "black", "transparent"], "white")
        sec("7. Export")
        entry("w", "Width (inches)", "8")
        entry("h", "Height (inches)", "6.7")
        entry("dpi", "PNG dpi", "300")
        for ext in ("png", "pdf", "svg"):
            ttk.Button(left, text="Save %s..." % ext.upper(), command=lambda e=ext: self._export(e)).pack(fill="x", pady=1)
        ttk.Button(left, text="Save grid CSV...", command=self._export_grid).pack(fill="x", pady=1)
        ttk.Button(left, text="Save PNG + PDF into the folder", command=self._export_here).pack(fill="x", pady=(6, 1))
        ttk.Button(left, text="Summary PDF (all six views)...", command=self.summary_pdf).pack(fill="x", pady=(6, 1))
        self.stats = ttk.Label(left, text="", wraplength=320, justify="left", font=("TkFixedFont", 9))
        self.stats.pack(anchor="w", pady=10)

    @staticmethod
    def _under(e, widget):
        w = e.widget
        while w is not None:
            if w == widget:
                return True
            w = getattr(w, "master", None)
        return False

    # ------------------------------------------------------------------ messaging
    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self.log.insert("end", payload + "\n")
                    self.log.see("end")
                elif kind == "progress":
                    frac, msg = payload
                    self.pbar["value"] = frac
                    self.set_status(msg)
                elif kind == "call":
                    payload()
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def set_status(self, msg):
        self.status.config(text=msg)

    def error(self, msg):
        messagebox.showerror("RetinaMap", msg, parent=self)

    # ------------------------------------------------------------------ editing an open folder
    def _after_folder_edit(self, folder, removed, what):
        self.open_folder(folder)
        ol = self.ds.ol if self.ds else None
        ready = ol is not None and ol.i0_name is not None
        if removed and ready:
            if messagebox.askyesno("RetinaMap", "%s\n\nThe saved reconstruction was cleared because it depends on "
                                   "this. Reconstruct now?" % what, parent=self):
                self.nb.select(self.tab_rec)
                self.reconstruct()
                return
        messagebox.showinfo("RetinaMap", what + ("\n\nClick Reconstruct to update the results." if removed else ""),
                            parent=self)

    def change_scale(self):
        if not self.ds or self.busy:
            self.error("Open a folder first.") if not self.ds else None
            return
        cur = self.ds.scale
        v = simpledialog.askfloat("Change µm per pixel",
                                  "Micrometres per pixel of this folder's image and coordinates\n"
                                  "(ImageJ: Image > Properties > Pixel width of the image the ROIs were made on;\n"
                                  "if you saved a smaller copy of the image, multiply by the downscale factor).",
                                  initialvalue=cur if cur else None, minvalue=1e-6, parent=self)
        if v is None or (cur and abs(v - cur) < 1e-12):
            return
        folder = self.ds.folder
        from .imagej_import import folder_scale_warning
        w_ = folder_scale_warning(folder, v)
        if w_ and not messagebox.askyesno("RetinaMap", w_ + "\n\nUse %.6g anyway?" % v, parent=self):
            return
        try:
            removed = set_folder_scale(folder, v)
        except Exception as e:
            self.error("Could not change the scale:\n%s" % e)
            return
        self._after_folder_edit(folder, removed, "Scale changed from %s to %.6g µm/px." %
                                ("%.6g" % cur if cur else "none", v))

    def choose_picture(self):
        """Pick which picture of the folder is shown (image.png, or one in pictures/, e.g. another channel
        or all channels overlaid, as written by CellCount). The reconstruction does not change."""
        if not self.ds or self.busy:
            self.error("Open a folder first.") if not self.ds else None
            return
        from .folder import list_pictures, picture_choice, set_picture_choice
        folder = self.ds.folder
        pics = list_pictures(folder)
        if not pics:
            self.error("This folder has no picture. Add one with File > Replace picture (image.png).")
            return
        if len(pics) == 1:
            messagebox.showinfo("RetinaMap", "This folder has only one picture (%s).\n\nOther pictures of the same "
                                "flat-mount can be put in its 'pictures' folder (CellCount puts one per channel and "
                                "an overlay of all channels there)." % pics[0], parent=self)
            return
        dlg = tk.Toplevel(self)
        dlg.title("Choose picture")
        dlg.transient(self)
        ttk.Label(dlg, text="Picture shown in the views, figures and the reconstructed picture\n"
                            "(the reconstruction and the cells are not changed):",
                  justify="left").pack(anchor="w", padx=12, pady=(10, 6))
        var = tk.StringVar(value=picture_choice(folder))

        def nice(rel):
            if rel == "image.png":
                return "Main picture (image.png)"
            return os.path.splitext(os.path.basename(rel))[0]
        for rel in pics:
            ttk.Radiobutton(dlg, variable=var, value=rel, text=nice(rel)).pack(anchor="w", padx=20)

        def ok():
            set_picture_choice(folder, var.get())
            dlg.destroy()
            self._warp = None
            self.img = load_display_image(folder)
            self.draw_markup()
            self.draw_recon()
            self._heat_redraw()
            self.set_status("Picture: %s" % nice(var.get()))
        r = ttk.Frame(dlg)
        r.pack(fill="x", padx=12, pady=10)
        ttk.Button(r, text="Show", command=ok).pack(side="right")
        ttk.Button(r, text="Cancel", command=dlg.destroy).pack(side="right", padx=6)
        dlg.grab_set()

    def replace_image(self):
        """Swap the folder's picture (image.png) for another image of the same flat-mount, e.g. another
        channel or a brighter export. It must match the pixel grid the contour and cells were drawn on."""
        if not self.ds or self.busy:
            self.error("Open a folder first.") if not self.ds else None
            return
        from PIL import Image
        from .folder import image_size
        from .imagej_import import convert_image
        Image.MAX_IMAGE_PIXELS = None
        folder = self.ds.folder
        p = filedialog.askopenfilename(parent=self, title="New picture for this retina",
                                       initialdir=os.path.dirname(folder),
                                       filetypes=[("Images", "*.png *.jpg *.jpeg *.tif *.tiff"), ("All", "*")])
        if not p:
            return
        try:
            with Image.open(p) as im:
                nw, nh = im.size
        except Exception as e:
            self.error("Could not read that image:\n%s" % e)
            return
        old = image_size(folder)
        raw = self.ds.outline_raw
        resize_to = None
        if old is not None:
            ow, oh = old
            if (nw, nh) != (ow, oh):
                if abs(nw / nh - ow / oh) > 0.01 * (ow / oh):
                    self.error("The new image is %d x %d pixels but the current one is %d x %d, a different shape. "
                               "Use an image of the same flat-mount at the same framing (same size, or a scaled "
                               "copy of it)." % (nw, nh, ow, oh))
                    return
                if not messagebox.askyesno("RetinaMap", "The new image is %d x %d pixels; the current one (which the "
                                           "contour and cells match) is %d x %d.\n\nResize the new image to %d x %d?"
                                           % (nw, nh, ow, oh, ow, oh), parent=self):
                    return
                resize_to = (ow, oh)
        else:
            if raw[:, 0].max() > nw * 1.02 or raw[:, 1].max() > nh * 1.02:
                self.error("The outline reaches beyond this image (%d x %d pixels). Use the full-size image the "
                           "ROIs were drawn on." % (nw, nh))
                return
        if not messagebox.askyesno("RetinaMap", "Replace the picture of this folder with\n%s?\n\nThe current "
                                   "image.png will be overwritten." % p, parent=self):
            return
        dst = os.path.join(folder, "image.png")
        tmp = os.path.join(folder, ".image_new.png")
        try:
            convert_image(p, tmp, 1.0)
            if resize_to is not None:
                with Image.open(tmp) as im:
                    im2 = im.resize(resize_to, Image.LANCZOS)
                im2.save(tmp, "PNG")
            os.replace(tmp, dst)
            from .folder import set_picture_choice
            set_picture_choice(folder, "image.png")       # show the new picture
        except Exception as e:
            try:
                os.remove(tmp)
            except OSError:
                pass
            self.error("Could not replace the picture:\n%s" % e)
            return
        self._warp = None
        if old is None:
            # Y is flipped about the image height, so a first picture changes the coordinates: reconstruct again
            removed = []
            for f in ("reconstruction.npz", "cells_spherical.csv"):
                fp = os.path.join(folder, f)
                if os.path.exists(fp):
                    os.remove(fp)
                    removed.append(f)
            self._after_folder_edit(folder, removed, "Picture added (%d x %d pixels)." % (nw, nh))
            return
        self.img = load_display_image(folder)
        self.draw_markup()
        self.draw_recon()
        self._heat_redraw()
        self.set_status("Picture replaced: %s" % p)
        messagebox.showinfo("RetinaMap", "Picture replaced. The reconstruction is unchanged (same pixel grid); "
                            "the views and the reconstructed picture now use the new image.", parent=self)

    def add_cells(self):
        if not self.ds or self.busy:
            self.error("Open a folder first.") if not self.ds else None
            return
        AddCellsDialog(self)

    def eye_measurements(self):
        if not self.ds:
            self.error("Open a folder first.")
            return
        EyeDialog(self)

    def choose_tally(self, parent=None):
        cur = EM.tally_path()
        p = filedialog.asksaveasfilename(
            parent=parent or self, title="Eye measurements tally (CSV, shared by all retinas)",
            defaultextension=".csv", filetypes=[("CSV", "*.csv")], confirmoverwrite=False,
            initialdir=os.path.dirname(cur) if cur else None,
            initialfile=os.path.basename(cur) if cur else EM.TALLY_NAME)
        if p:
            EM.set_tally_path(p)
            self.set_status("Eye measurements tally: %s" % p)
        return p

    # ------------------------------------------------------------------ app settings
    def choose_default_folder(self):
        cur = ST.start_dir()
        p = filedialog.askdirectory(parent=self, title="Default folder: Open folder and New folder start here",
                                    initialdir=cur, mustexist=True)
        if not p:
            return
        if ST.update(default_folder=p):
            self.set_status("Default folder: %s" % p)
            messagebox.showinfo("RetinaMap", "Open folder and New folder will now start in:\n%s" % p, parent=self)
        else:
            self.error("Could not save the setting in %s" % ST.SETTINGS)

    def _display_vars(self):
        """Display settings that are not specific to one retina: name -> tk variable. Left out on purpose:
        rim angles, eye, mirror, the cell group and the second eye (they belong to the retina or the session)."""
        d = {}
        for k in ("show_cells_m", "show_img_m", "show_pts_m"):
            d["mark." + k] = getattr(self, k)
        for k in ("rv_view", "rv_grid", "rv_cells", "rv_tears", "rv_mesh", "rv_img", "rv_sb", "rv_dup", "rv_glab", "rv_gstep",
                  "rv_gcol"):
            d["rec." + k] = getattr(self, k)
        for k, v in self.rv_num.items():
            d["rec.num." + k] = v
        for k, v in self.hv.items():
            if k not in ("group", "title"):
                d["heat." + k] = v
        for k, v in self.vv.items():
            if k not in ("group", "title", "e2_on", "e2_src", "e2_group"):
                d["vis." + k] = v
        return d

    def _apply_display_defaults(self):
        ST.migrate_display_defaults()
        saved = ST.display_defaults()
        if not saved:
            return
        for name, var in self._display_vars().items():
            if name not in saved:
                continue
            try:
                val = saved[name]
                sl = self._sliders.get(str(var))
                if sl is not None:
                    sl.set(val)   # moves the slider; its command sets the variable and the label
                var.set(val)
            except (tk.TclError, ValueError, TypeError):
                pass

    def save_display_defaults(self):
        vals = {}
        for name, var in self._display_vars().items():
            try:
                vals[name] = var.get()
            except tk.TclError:
                pass
        if ST.update(display_defaults=vals):
            ST.save_app_display_defaults(vals)  # also the app's own defaults, for copies made from this folder
            self.set_status("Display settings saved as the defaults (%d settings)" % len(vals))
            messagebox.showinfo("RetinaMap", "The current display settings (Reconstruct, Heatmap and Visual field "
                                "tabs, and the Mark up tab's show options) are now the defaults every time "
                                "RetinaMap starts.\n\nNot included, because they belong to each retina: rim "
                                "angles, eye, mirror, cell group and the second eye.\n\nSaved in %s" % ST.SETTINGS,
                                parent=self)
        else:
            self.error("Could not save the settings in %s" % ST.SETTINGS)

    def reset_display_defaults(self):
        if not ST.user_display_defaults():
            messagebox.showinfo("RetinaMap", "This app's own display defaults are already in use.", parent=self)
            return
        if not messagebox.askyesno("RetinaMap", "Forget your saved display defaults and use the ones that came "
                                   "with this copy of RetinaMap? This takes effect the next time it starts.",
                                   parent=self):
            return
        ST.update(display_defaults=None)
        self.set_status("Saved display defaults removed; restart RetinaMap to use the app's own")

    # ------------------------------------------------------------------ folders
    def open_folder(self, folder=None):
        folder = folder or filedialog.askdirectory(title="Choose a Retistruct folder (with outline.csv)",
                                                   initialdir=ST.start_dir())
        if not folder:
            return
        try:
            msgs = []
            ds = Dataset(folder, report=lambda m: msgs.append(m))
        except Exception as e:
            self.error("Could not open this folder:\n\n%s" % e)
            return
        self.ds = ds
        self.folder_lbl.config(text=folder)
        self.img = load_display_image(folder)
        self.phi0_var.set(round(math.degrees(ds.ol.phi0) + 90, 2))
        self.side_var.set(ds.ol.side)
        self.mirror_var.set(MIRRORS[1] if ds.ol.LRflip else (MIRRORS[2] if ds.ol.DVflip else MIRRORS[0]))
        self.rimfull_var.set("%g" % ds.rim_full if ds.rim_full else "")
        self.phi0_note.config(text="(= Retistruct phi0 %.4g°)" % math.degrees(ds.ol.phi0),
                              foreground="#555")
        self.pending = []
        self.rec = None
        self._dm = None
        self._dm_key = None
        t = folder_title(folder)       # titles follow the folder name (still editable afterwards)
        self.rv_title.set(t)
        self.vv["title"].set(t)
        self.hv["title"].set("%s - Cell density" % t)
        self._coloc_reset()
        self._tile_reset()
        if self._e2 is not None or self.vv["e2_on"].get():
            self._e2 = None
            self.vv["e2_on"].set(False)
            self.vv["e2_src"].set("folder")
            self.e2_lbl.config(text="No folder chosen")
        f = os.path.join(folder, "reconstruction.npz")
        if os.path.exists(f):
            try:
                self.rec = SavedReconstruction.load(f, folder)
            except Exception as e:
                self.rec = None
                msgs.append("Could not read the saved reconstruction (%s); reconstruct again." % e)
        self.log.delete("1.0", "end")
        for m in msgs:
            self.log.insert("end", m + "\n")
        self.draw_markup(reset_view=True)
        self.draw_recon()
        self._sync_rim_full()
        self._update_groups()
        self._heat_compute()
        warn = [m for m in msgs if m.lower().startswith("warning")]
        self.set_status("Opened %s%s" % (folder, (" - " + warn[0]) if warn else ""))
        if not ds.markup_loaded:
            self.nb.select(self.tab_mark)

    def new_from_imagej(self):
        ImportDialog(self)

    # ------------------------------------------------------------------ mark up
    def _mode_changed(self):
        self.pending = []
        hints = {"tear": "Click the apex of the tear (its inner end), then the two points where the cut meets the "
                         "rim. The order does not matter.",
                 "delete": "Click near the apex of the tear to delete.",
                 "dorsal": "Click the outline at the dorsal pole.",
                 "nasal": "Click the outline at the nasal pole.",
                 "od": "Click the centre of the optic disc. Click again to move it. It is used to aim the eye "
                       "in the Visual field tab and does not change the reconstruction."}
        self.hint.config(text=hints[self.mode.get()])
        self.draw_markup()

    def _markup_changed(self):
        if not self.ds:
            return
        try:
            v = float(self.phi0_var.get())
            if 60 <= v < 180:
                self.ds.ol.phi0 = math.radians(v - 90)
                self.phi0_note.config(text="(= Retistruct phi0 %.4g°)" % (v - 90), foreground="#555")
            else:
                self.phi0_note.config(text="Must be between 60 and 180 (111.5 = adult mouse)", foreground="#c01c28")
        except (tk.TclError, ValueError):
            pass
        self.ds.ol.side = self.side_var.get()
        try:
            t = self.rimfull_var.get().strip()
            v = float(t) if t else None
            self.ds.rim_full = v if (v is not None and 90 <= v < 180) else None
        except ValueError:
            self.ds.rim_full = None
        self._sync_rim_full()
        m = self.mirror_var.get()
        self.ds.ol.LRflip = m == MIRRORS[1]
        self.ds.ol.DVflip = m == MIRRORS[2]
        self.draw_markup()

    def _nearest_outline_point(self, x, y):
        ol = self.ds.ol
        b = np.where(ol.gf != NA)[0]
        d = (ol.P[b, 0] - x) ** 2 + (ol.P[b, 1] - y) ** 2
        return int(b[np.argmin(d)])

    def _on_click_markup(self, ev):
        if not self.ds or ev.inaxes is None or ev.button != 1:
            return
        if self.tb_m.mode:  # zoom / pan active
            return
        x, y = ev.xdata, ev.ydata
        ol = self.ds.ol
        mode = self.mode.get()
        try:
            if mode == "tear":
                i = self._nearest_outline_point(x, y)
                if i in self.pending:
                    return
                self.pending.append(i)
                if len(self.pending) == 3:
                    pts = self.pending
                    self.pending = []
                    ol.add_tear(pts)
                    self.set_status("Tear %d added" % len(ol.tears))
            elif mode == "delete":
                if not ol.tears:
                    return
                d = [np.min(np.sum((ol.P[list(t)] - [x, y]) ** 2, axis=1)) for t in ol.tears]
                k = int(np.argmin(d))
                ol.remove_tear(k)
                self.set_status("Tear %d deleted" % (k + 1))
            elif mode == "od":
                span = max(np.ptp(ol.P[:, 0]), np.ptp(ol.P[:, 1]))
                r = 0.01 * span
                th = np.linspace(0, 2 * math.pi, 17)[:-1]
                self.ds.od = np.c_[x + r * np.cos(th), y + r * np.sin(th)]
                self.set_status("Optic disc marked - click Save markup to keep it")
                self._vis_redraw_later()
            elif mode in ("dorsal", "nasal"):
                i = self._nearest_outline_point(x, y)
                ol.set_fixed_point(i, "Dorsal" if mode == "dorsal" else "Nasal")
                self.set_status("%s pole set" % ol.i0_name)
        except RetistructError as e:
            self.pending = []
            self.error("That tear is not valid:\n\n%s\n\nTip: a tear's points must not lie on another tear, "
                       "except that a tear may sit entirely inside one side of a bigger tear. Zoom in for "
                       "accurate clicks, or delete the other tear and redraw it." % e)
        self.draw_markup()

    def undo_tear(self):
        if self.ds and self.ds.ol.tears:
            self.ds.ol.remove_tear(len(self.ds.ol.tears) - 1)
            self.draw_markup()

    def clear_pending(self):
        self.pending = []
        self.draw_markup()

    def save_markup(self):
        if not self.ds:
            return
        self._markup_changed()
        if self.ds.ol.i0_name is None:
            if not messagebox.askyesno("RetinaMap", "No dorsal or nasal pole is marked yet. Save anyway?"):
                return
        try:
            self.ds.save_markup()
            self.set_status("Markup saved in %s" % self.ds.folder)
        except Exception as e:
            self.error("Could not save the markup:\n%s" % e)

    def draw_markup(self, reset_view=False):
        fig = self.fig_m
        ax = fig.axes[0] if fig.axes else None
        lims = None
        if ax is not None and not reset_view:
            lims = (ax.get_xlim(), ax.get_ylim())
        fig.clear()
        ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
        ax.set_aspect("equal")
        ax.axis("off")
        if not self.ds:
            ax.text(0.5, 0.5, "Open a folder, or make one from your ImageJ files\n(buttons at the top)",
                    ha="center", va="center", transform=ax.transAxes, fontsize=13, color="#666")
            self.can_m.draw_idle()
            return
        ds = self.ds
        ol = ds.ol
        sc = 1.0
        if self.img is not None and self.show_img_m.get():
            arr, W, H = self.img
            ax.imshow(arr, extent=[0, W, ds.offset - H, ds.offset], origin="upper",
                      cmap="gray" if arr.ndim == 2 else None, interpolation="bilinear")
        b = np.where(ol.gf != NA)[0]
        s = b
        dd = ol.gf[s]
        xs = np.c_[ol.P[s, 0], ol.P[dd, 0], np.full(len(s), np.nan)].ravel()
        ys = np.c_[ol.P[s, 1], ol.P[dd, 1], np.full(len(s), np.nan)].ravel()
        ax.plot(xs, ys, color="#ffcc00" if (self.img is not None and self.show_img_m.get()) else "black", lw=1.2)
        if self.show_pts_m.get():
            ax.plot(ol.P[b, 0], ol.P[b, 1], ".", color="#888", ms=3)
        if self.show_cells_m.get():
            for name, col, pts in ds.groups:
                if len(pts):
                    ax.plot(pts[:, 0], pts[:, 1], ".", color=_mplcol(col), ms=2, alpha=0.7)
        span = max(np.ptp(ol.P[:, 0]), np.ptp(ol.P[:, 1]))
        for k, (V0, VB, VF) in enumerate(ol.tears):
            c = TEAR_COLS[k % len(TEAR_COLS)]
            P = ol.P
            ax.plot([P[V0, 0], P[VF, 0]], [P[V0, 1], P[VF, 1]], color=c, lw=1.5)
            ax.plot([P[V0, 0], P[VB, 0]], [P[V0, 1], P[VB, 1]], color=c, lw=1.5)
            ax.plot([P[VF, 0], P[VB, 0]], [P[VF, 1], P[VB, 1]], color=c, lw=1, ls="--")
            ax.plot(P[[V0, VB, VF], 0], P[[V0, VB, VF], 1], "+", color=c, ms=9, mew=2)
            ax.text(P[V0, 0] + 0.015 * span, P[V0, 1], str(k + 1), color=c, fontweight="bold", fontsize=12)
        for i in self.pending:
            ax.plot(ol.P[i, 0], ol.P[i, 1], "o", mfc="none", mec="#00c8ff", ms=12, mew=2)
        if ds.od is not None and len(ds.od):
            c = np.mean(ds.od, axis=0)
            ax.plot(c[0], c[1], "o", mfc="none", mec="#e000e0", ms=14, mew=2.5)
            ax.plot(c[0], c[1], "+", color="#e000e0", ms=10, mew=2)
            ax.text(c[0] + 0.02 * span, c[1] + 0.02 * span, "OD", color="#e000e0", fontweight="bold", fontsize=13)
        if ol.i0_name:
            ax.plot(ol.P[ol.i0, 0], ol.P[ol.i0, 1], "s", color="#00a000", ms=10)
            ax.text(ol.P[ol.i0, 0] + 0.02 * span, ol.P[ol.i0, 1] + 0.02 * span, ol.i0_name[0], color="#00a000",
                    fontweight="bold", fontsize=14)
        if ds.scale:
            FG._scalebar_px(ax, ol.P, ds.scale, mirror=ol)
        if lims and not reset_view:
            xl, yl = sorted(lims[0]), sorted(lims[1])
        else:
            pad = 0.06 * span
            xl = [ol.P[:, 0].min() - pad, ol.P[:, 0].max() + pad]
            yl = [ol.P[:, 1].min() - pad, ol.P[:, 1].max() + pad]
        # the mirror setting shows the wholemount mirrored (clicks still land on the right points)
        ax.set_xlim(*(xl[::-1] if ol.LRflip else xl))
        ax.set_ylim(*(yl[::-1] if ol.DVflip else yl))
        self.can_m.draw_idle()
        self.tb_m.update() if reset_view else None
        lines = ["Tears: %d" % len(ol.tears)]
        lines.append("Pole: %s" % (ol.i0_name or "not marked"))
        lines.append("Optic disc: %s" % ("marked" if ds.od is not None and len(ds.od) else "not marked"))
        lines.append("Rim: %.4g° from pole   Eye: %s%s" % (math.degrees(ol.phi0) + 90, ol.side, "   mirrored L-R" if ol.LRflip else ("   DV flipped" if ol.DVflip else "")))
        lines.append("Cells: " + ", ".join("%s %d" % (n, len(p)) for n, _, p in ds.groups))
        lines.append("Scale: %s" % ("%.4g µm/px" % ds.scale if ds.scale else "MISSING (add scale.csv)"))
        self.tear_info.config(text="\n".join(lines))

    # ------------------------------------------------------------------ reconstruct
    def _stop(self):
        self.stop_flag = True

    def reconstruct(self):
        if not self.ds or self.busy:
            return
        self._markup_changed()
        ol = self.ds.ol
        try:
            v = float(self.phi0_var.get())
        except (tk.TclError, ValueError):
            v = float("nan")
        if not 60 <= v < 180:
            self.error("The rim angle from the pole must be between 60 and 180 degrees (111.5 for adult mouse; "
                       "below 90 only if much of the periphery is missing).")
            return
        if ol.i0_name is None:
            self.error("Mark the dorsal or nasal pole first (Mark up tab).")
            return
        try:
            self.ds.save_markup()
        except Exception as e:
            self.error("Could not save the markup:\n%s" % e)
            return
        self.busy = True
        self.stop_flag = False
        self.rec_btn.config(state="disabled")
        self.log.delete("1.0", "end")
        folder = self.ds.folder

        def work():
            try:
                ds, r, saved = run_reconstruction(
                    folder, report=lambda m: self.q.put(("log", m)),
                    progress=lambda f, m: self.q.put(("progress", (f, m))),
                    should_stop=lambda: self.stop_flag)
                self.q.put(("call", lambda: self._recon_done(saved)))
            except Exception as e:
                tb = traceback.format_exc()
                self.q.put(("log", tb))
                self.q.put(("call", lambda e=e: self._recon_failed(e)))

        threading.Thread(target=work, daemon=True).start()

    def rim_check(self):
        if self.rec is None or self.ds is None:
            self.error("Reconstruct the retina first (tab 2).")
            return
        if not self.rec.scale:
            self.error("This folder has no scale (µm per pixel); set it with Change µm/px first.")
            return
        RimCheckDialog(self)

    def _sync_rim_full(self):
        """Give the reconstruction the whole eye's rim (for visual space) from the Mark up setting."""
        if self.rec is not None:
            rf = getattr(self.ds, "rim_full", None) if self.ds else None
            self.rec.phi0_full = math.radians(rf - 90) if rf else None

    def _recon_done(self, saved):
        self.busy = False
        self.rec_btn.config(state="normal")
        self.rec = saved
        self._sync_rim_full()
        self._dm_key = None
        self.draw_recon()
        self._update_groups()
        self._heat_compute()
        self.set_status("Reconstruction finished and saved in the folder")

    def _recon_failed(self, e):
        self.busy = False
        self.rec_btn.config(state="normal")
        self.pbar["value"] = 0
        if str(e) != "Stopped":
            self.error("The reconstruction failed:\n\n%s" % e)
        self.set_status("Reconstruction stopped" if str(e) == "Stopped" else "Reconstruction failed")

    def draw_recon(self):
        fig = self.fig_r
        fig.clear()
        ax = fig.add_axes([0.03, 0.03, 0.94, 0.94])
        ax.set_aspect("equal")
        ax.axis("off")
        rec = self.rec
        if rec is None:
            ax.text(0.5, 0.5, "No reconstruction yet.\nMark up the retina, then click Reconstruct.",
                    ha="center", va="center", transform=ax.transAxes, fontsize=13, color="#666")
            self.rec_summary.config(text="")
            self.can_r.draw_idle()
            return
        self._rv_group_rows()
        N = {k: float(v.get()) for k, v in self.rv_num.items()}
        _, groups, colours = self._recon_kw()
        sizes = self._rv_sizes()
        gcol = self._rv_gridcol()
        title = self.rv_title.get().strip() or None
        fig.clear()
        if self.rv_view.get() == "polar":
            warped = self._warped() if self.rv_img.get() else None
            FG.draw_recon_polar(fig, rec, self.rv_grid.get(), self.rv_cells.get(), self.rv_tears.get(),
                                self.rv_mesh.get(), title=title, groups=groups, cell_size=N["cell_size"],
                                cell_alpha=N["cell_alpha"], colours=colours, tear_lw=N["tear_lw"],
                                label_size=N["label_size"], grid_alpha=N["grid_alpha"], sb=False,
                                warped=warped, grid_step=self._rv_step(), grid_labels=self.rv_glab.get(),
                                sizes=sizes, grid_col=gcol)
        else:
            FG.draw_recon_flat(fig, rec, self.img if self.rv_img.get() else None, self.rv_grid.get(),
                               self.rv_cells.get(), self.rv_mesh.get(), title=title, groups=groups,
                               cell_size=N["cell_size"], cell_alpha=N["cell_alpha"], colours=colours,
                               grid_alpha=N["grid_alpha"], sb=self.rv_sb.get(), sb_fs=N["sb_fs"],
                               sb_lw=N["sb_lw"], grid_step=self._rv_step(), sizes=sizes, grid_col=gcol,
                               dorsal_up=self.rv_dup.get())
        self.rec_summary.config(text="Deformation eL: %.4f\nFlipped triangles: %d\nRim: %.4g° from pole   radius: %.0f %s\n%s"
                                % (math.sqrt(rec.E_l), rec.nflip, math.degrees(rec.phi0) + 90, rec.R,
                                   "µm" if rec.scale else "px",
                                   "\n".join(self._count_line(g) for g in rec.groups)
                                   + ("\nTotal on the retina: %d" % sum(self._n_in(g) for g in rec.groups if not g.get("derived"))
                                      if len([g for g in rec.groups if not g.get("derived")]) > 1 else "")))
        self.can_r.draw_idle()

    def _recon_kw(self):
        N = {k: float(v.get()) for k, v in self.rv_num.items()}
        groups = [n for n, st in self.rv_gvars.items() if st[0].get()]
        colours = {n: st[1].get() for n, st in self.rv_gvars.items()}
        return N, groups, colours

    def _rv_sizes(self):
        """{group: marker size} for the groups with their own size (blank / 'auto' = the global Marker size)."""
        out = {}
        for n, st in self.rv_gvars.items():
            try:
                v = float(str(st[2].get()).strip())
                if v > 0:
                    out[n] = v
            except ValueError:
                pass
        return out

    def _rv_gridcol(self):
        c = self.rv_gcol.get().strip()
        return None if not c or c.lower() == "auto" else c

    def _rv_all(self, on):
        for st in self.rv_gvars.values():
            st[0].set(on)
        if self.rec is not None:
            self.draw_recon()

    def save_pair(self):
        """PNG with the wholemount (left) and the reconstructed retina (right), using the Reconstruct tab's
        display settings."""
        if self.rec is None or self.ds is None:
            self.error("Reconstruct the retina first.")
            return
        base = os.path.basename(os.path.normpath(self.ds.folder))
        p = filedialog.asksaveasfilename(defaultextension=".png", initialdir=self.ds.folder,
                                         initialfile="wholemount_and_reconstruction_%s.png" % base,
                                         filetypes=[("PNG", "*.png")])
        if not p:
            return
        try:
            self._rv_group_rows()
            N, groups, colours = self._recon_kw()
            sizes, gcol = self._rv_sizes(), self._rv_gridcol()
            ttl = self.rv_title.get().strip()
            rec = self.rec
            fig = Figure(figsize=(16, 8))
            fig.patch.set_facecolor("white")
            left, right = fig.subfigures(1, 2, wspace=0.02)
            FG.draw_recon_flat(left, rec, self.img if self.rv_img.get() else None, self.rv_grid.get(),
                               self.rv_cells.get(), self.rv_mesh.get(), title=(ttl + " - wholemount") if ttl else None,
                               groups=groups, cell_size=N["cell_size"],
                               cell_alpha=N["cell_alpha"], colours=colours, grid_alpha=N["grid_alpha"],
                               sb=self.rv_sb.get(), sb_fs=N["sb_fs"], sb_lw=N["sb_lw"], grid_step=self._rv_step(),
                               sizes=sizes, grid_col=gcol, dorsal_up=self.rv_dup.get())
            FG.draw_recon_polar(right, rec, self.rv_grid.get(), self.rv_cells.get(), self.rv_tears.get(),
                                self.rv_mesh.get(), title=(ttl + " - reconstruction") if ttl else None,
                                groups=groups, cell_size=N["cell_size"],
                                cell_alpha=N["cell_alpha"], colours=colours, tear_lw=N["tear_lw"],
                                label_size=N["label_size"], grid_alpha=N["grid_alpha"],
                                warped=self._warped() if self.rv_img.get() else None,
                                grid_step=self._rv_step(), grid_labels=self.rv_glab.get(), sizes=sizes, grid_col=gcol)
            fig.savefig(p, dpi=200, facecolor="white")
            self.set_status("Saved %s" % p)
        except Exception as e:
            traceback.print_exc()
            self.error("Could not save the picture:\n%s" % e)

    def _rv_step(self):
        try:
            v = float(self.rv_gstep.get())
            return v if 2 <= v <= 90 else 15.0
        except (ValueError, tk.TclError):
            return 15.0

    def _warped(self):
        """The picture warped onto the reconstruction (cached for the current reconstruction)."""
        if self.rec is None or self.img is None:
            return None
        key = (id(self.rec), id(self.img))
        if self._warp is None or self._warp[0] != key:
            self._warp = (key, FG.warp_image_polar(self.rec, self.img, 1400))
        return self._warp[1]

    def save_warped(self):
        if self.rec is None or self.ds is None:
            self.error("Reconstruct the retina first.")
            return
        if self.img is None:
            self.error("This folder has no picture (image.png). Add one with File > Replace picture (image.png).")
            return
        base = os.path.basename(os.path.normpath(self.ds.folder))
        p = filedialog.asksaveasfilename(defaultextension=".png", initialdir=self.ds.folder,
                                         initialfile="reconstructed_picture_%s.png" % base,
                                         filetypes=[("PNG", "*.png")])
        if not p:
            return
        rec, folder = self.rec, self.ds.folder
        self.set_status("Warping the full-resolution picture...")

        def work():
            try:
                n = FG.save_warped_image(p, rec, FG.load_full_image(folder))
                self.q.put(("call", lambda: self.set_status("Saved %s (%d x %d px, transparent outside the retina)"
                                                            % (p, n, n))))
            except Exception as e:
                tb = traceback.format_exc()
                self.q.put(("call", lambda e=e, tb=tb: (print(tb), self.error("Could not save the picture:\n%s" % e))))

        threading.Thread(target=work, daemon=True).start()

    # ---- visual field tab (Sterratt et al. 2013, Fig. 6)
    def _build_visual_tab(self):
        outer = ttk.Frame(self.tab_vis, width=345)
        outer.pack(side="left", fill="y")
        outer.pack_propagate(False)
        cnv = tk.Canvas(outer, highlightthickness=0, width=330)
        sb = ttk.Scrollbar(outer, orient="vertical", command=cnv.yview)
        left = ttk.Frame(cnv, padding=8)
        left.bind("<Configure>", lambda e: cnv.configure(scrollregion=cnv.bbox("all")))
        cnv.create_window((0, 0), window=left, anchor="nw")
        cnv.configure(yscrollcommand=sb.set)
        cnv.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        cnv.bind_all("<MouseWheel>", lambda e: cnv.yview_scroll(int(-1 * (e.delta / 120)) if abs(e.delta) >= 120 else
                                                                (-1 if e.delta > 0 else 1), "units")
                     if self._under(e, outer) else None, add="+")
        cnv.bind_all("<Button-4>", lambda e: cnv.yview_scroll(-1, "units") if self._under(e, outer) else None, add="+")
        cnv.bind_all("<Button-5>", lambda e: cnv.yview_scroll(1, "units") if self._under(e, outer) else None, add="+")
        pf, self.fig_v, self.can_v, self.tb_v = self._plot_area(self.tab_vis)
        pf.pack(side="left", fill="both", expand=True)
        W = self.vv = {}
        self._vis_dm = None
        self._vis_dm_key = None
        self._vis_token = None
        self._vis_dirty = True
        redraw = lambda *a: self._vis_redraw()

        def sec(t):
            ttk.Label(left, text=t, font=("TkDefaultFont", 10, "bold")).pack(anchor="w", pady=(10, 2))

        def radio(name, val, choices):
            W[name] = tk.StringVar(value=val)
            for v, t in choices:
                ttk.Radiobutton(left, text=t, value=v, variable=W[name], command=redraw).pack(anchor="w")

        def check(name, text, val):
            W[name] = tk.BooleanVar(value=val)
            ttk.Checkbutton(left, text=text, variable=W[name], command=redraw).pack(anchor="w")

        def entry(name, text, val, width=7):
            f = ttk.Frame(left)
            f.pack(fill="x", pady=1)
            ttk.Label(f, text=text).pack(side="left")
            W[name] = tk.StringVar(value=val)
            e = ttk.Entry(f, textvariable=W[name], width=width)
            e.pack(side="right")
            e.bind("<Return>", redraw)
            e.bind("<FocusOut>", redraw)

        def combo(name, text, values, val, width=12):
            f = ttk.Frame(left)
            f.pack(fill="x", pady=1)
            ttk.Label(f, text=text).pack(side="left")
            W[name] = tk.StringVar(value=val)
            c = ttk.Combobox(f, values=values, textvariable=W[name], state="readonly", width=width)
            c.pack(side="right")
            c.bind("<<ComboboxSelected>>", redraw)
            return c

        ttk.Label(left, text="The retina projected into visual space, as in Sterratt et al. 2013, Fig. 6.",
                  wraplength=310, foreground="#555").pack(anchor="w")
        sec("1. View")
        radio("projection", "ortho", (("ortho", "Front view (orthographic, Fig. 6C/D)"),
                                      ("sinus", "Whole visual field (sinusoidal, Fig. 6E)")))
        entry("centre_el", "Front view: centre elevation (°)", "0")
        sec("2. Aim the eye by")
        radio("aim", "axis", (("axis", "Optic axis (Fig. 6C and E)"), ("od", "Optic disc (Fig. 6D)")))
        entry("axis_az", "Optic axis azimuth (°)", "%g" % VIS.AXIS_DEFAULT[0])
        entry("axis_el", "Optic axis elevation (°)", "%g" % VIS.AXIS_DEFAULT[1])
        entry("od_az", "Optic disc azimuth (°)", "%g" % VIS.OD_DEFAULT[0])
        entry("od_el", "Optic disc elevation (°)", "%g" % VIS.OD_DEFAULT[1])
        ttk.Label(left, text="Azimuths are entered as positive numbers; the sign is set by the eye (left eye in "
                             "the left visual field). The optic disc is marked on the Mark up tab.",
                  wraplength=310, foreground="#555").pack(anchor="w")
        sec("3. Second eye (optional)")
        check("e2_on", "Add the other eye of the same animal", False)
        W["e2_src"] = tk.StringVar(value="folder")
        ttk.Radiobutton(left, text="Its own folder (reconstructed)", value="folder", variable=W["e2_src"],
                        command=self._e2_src_changed).pack(anchor="w")
        ttk.Radiobutton(left, text="This eye mirrored (for testing)", value="mirror", variable=W["e2_src"],
                        command=self._e2_src_changed).pack(anchor="w")
        ttk.Button(left, text="Choose the other eye's folder...", command=self._e2_choose).pack(fill="x", pady=2)
        self.e2_lbl = ttk.Label(left, text="No folder chosen", wraplength=310, foreground="#555")
        self.e2_lbl.pack(anchor="w")
        self.e2_group_combo = combo("e2_group", "Its cell group", [], "")
        combo("eye2_col", "Its dot colour", ["lime", "cyan", "white", "black", "orange", "magenta", "yellow", "red",
                                             "blue"], VIS.VIS_DEFAULTS["eye2_col"])
        combo("overlap", "Heatmap where both see", ["mean", "sum", "first eye on top"], "mean", width=14)
        ttk.Label(left, text="Both eyes are aimed with the settings above (each in its own side of the head), "
                             "share one colour scale, and the binocular zone uses the real second eye. Leave this "
                             "off for the usual one-eye plot.", wraplength=310, foreground="#555").pack(anchor="w")
        sec("4. Cells")
        self.vis_group_combo = combo("group", "Cell group", [], "")
        combo("show", "Show", ["Dots and heatmap", "Dots only", "Heatmap only"], "Dots and heatmap", width=16)
        combo("pt_col", "Dot colour", ["group colour", "white", "black", "cyan", "lime", "red", "magenta", "yellow"],
              "group colour")
        entry("pt_size", "Dot size", "2.5")
        entry("pt_alpha", "Dot opacity (0-1)", "0.85")
        ttk.Label(left, text="The heatmap uses the Heatmap tab's method (strain-corrected or uncorrected), "
                             "smoothing, rim exclusion and colour settings. Densities are per mm² of retina.",
                  wraplength=310, foreground="#555").pack(anchor="w")
        sec("5. Overlays")
        check("grid", "Grid", True)
        combo("grid_step", "Grid spacing (°)", ["10", "15", "20", "30", "45"], "15", width=6)
        check("grid_labels", "Grid labels (30°, 60°...)", True)
        check("rim", "Edge of the eye's field (retinal rim)", True)
        check("tears", "Tears", True)
        check("labels", "N / D / T / V labels", True)
        check("pole", "Optic axis (*)", True)
        check("od_marker", "Optic disc", True)
        check("binocular", "Binocular zone (colour and opacity: Heatmap tab)", False)
        ttk.Label(left, text="Binocular zone: where this eye's field overlaps the other eye's. With one eye, the "
                             "other is assumed to be its mirror image (same optic-axis elevation, opposite azimuth).",
                  wraplength=310, foreground="#555").pack(anchor="w")
        check("side_labels", "Left / right field labels", True)
        check("left_on_left", "Left visual field on the left (as seen by the animal)", False)
        check("colorbar", "Colour bar", True)
        combo("bg", "Background", ["white", "black", "transparent"], "white")
        entry("title", "Title", "", width=18)
        sec("6. Export")
        entry("w", "Width (inches)", "9")
        entry("h", "Height (inches)", "6.5")
        entry("dpi", "PNG dpi", "300")
        for ext in ("png", "pdf", "svg"):
            ttk.Button(left, text="Save %s..." % ext.upper(), command=lambda e=ext: self._vis_export(e)).pack(fill="x", pady=1)
        ttk.Button(left, text="Save cell coordinates (CSV)...", command=self._vis_csv).pack(fill="x", pady=(6, 1))
        self.vis_info = ttk.Label(left, text="", wraplength=310, justify="left", foreground="#555")
        self.vis_info.pack(anchor="w", pady=8)
        self.nb.bind("<<NotebookTabChanged>>", lambda e: self._vis_redraw() if self._vis_visible() else None, add="+")

    def _vis_visible(self):
        try:
            return self.nb.select() == str(self.tab_vis)
        except tk.TclError:
            return False

    def _vis_redraw_later(self):
        self._vis_dirty = True
        if self._vis_visible():
            self._vis_redraw()

    def _vis_opts(self):
        W = self.vv

        def num(name, default):
            try:
                return float(str(W[name].get()).strip())
            except (ValueError, tk.TclError):
                return default

        show = {"Dots only": "dots", "Heatmap only": "heat"}.get(W["show"].get(), "both")
        pc = W["pt_col"].get()
        return dict(projection=W["projection"].get(), aim=W["aim"].get(), centre_el=num("centre_el", 0.0),
                    axis_az=num("axis_az", VIS.AXIS_DEFAULT[0]), axis_el=num("axis_el", VIS.AXIS_DEFAULT[1]),
                    od_az=num("od_az", VIS.OD_DEFAULT[0]), od_el=num("od_el", VIS.OD_DEFAULT[1]), show=show,
                    pt_col=None if pc == "group colour" else pc, pt_size=num("pt_size", 2.5),
                    pt_alpha=min(max(num("pt_alpha", 0.85), 0.0), 1.0), grid=W["grid"].get(),
                    grid_step=num("grid_step", 15.0), grid_labels=W["grid_labels"].get(), rim=W["rim"].get(),
                    tears=W["tears"].get(),
                    labels=W["labels"].get(), pole=W["pole"].get(), od_marker=W["od_marker"].get(),
                    side_labels=W["side_labels"].get(), left_on_left=W["left_on_left"].get(),
                    binocular=W["binocular"].get(), bino_col=self.hv["bino_col"].get(),
                    bino_alpha=float(self.hv["bino_alpha"].get()),
                    colorbar=W["colorbar"].get(), bg=W["bg"].get(), title=W["title"].get(),
                    eye2_col=W["eye2_col"].get(),
                    dens_note="%s, %g µm smoothing" % ("uncorrected" if self.hv["method"].get() == "sphere"
                                                       else "strain-corrected", self._num_or(self.hv["bw"], 300)),
                    overlap={"first eye on top": "first"}.get(W["overlap"].get(), W["overlap"].get()))

    # ---- second eye
    def _e2_src_changed(self):
        if self.vv["e2_src"].get() == "mirror":
            self.vv["e2_on"].set(True)
        self._e2_label()
        self._vis_redraw()

    def _e2_label(self):
        if self.vv["e2_src"].get() == "mirror":
            self.e2_lbl.config(text="Mirror image of this eye (a stand-in for the other eye)")
        elif self._e2 is not None:
            self.e2_lbl.config(text="%s eye: %s" % (self._e2["rec"].side, self._e2["folder"]))
        else:
            self.e2_lbl.config(text="No folder chosen")

    def _e2_choose(self):
        start = os.path.dirname(self.ds.folder) if self.ds else ST.start_dir()
        p = filedialog.askdirectory(parent=self, title="The other eye's RetinaMap folder (reconstructed)",
                                    initialdir=start, mustexist=True)
        if not p:
            return
        self._e2_load(p)

    def _e2_load(self, folder):
        f = os.path.join(folder, "reconstruction.npz")
        if not os.path.exists(f):
            self.error("That folder has no reconstruction yet. Open it, reconstruct it, then choose it here.")
            return False
        try:
            ds2 = Dataset(folder, report=lambda m: None)
            rec2 = SavedReconstruction.load(f, folder)
        except Exception as e:
            self.error("Could not read the other eye's folder:\n\n%s" % e)
            return False
        rf = getattr(ds2, "rim_full", None)
        rec2.phi0_full = math.radians(rf - 90) if rf else None
        od2 = None
        if ds2.od is not None and len(ds2.od):
            try:
                od2 = VIS.od_retina(rec2, ds2.od)
            except Exception:
                od2 = None
        self._e2 = dict(folder=folder, rec=rec2, od=od2)
        self._vis_dm2, self._vis_dm2_key, self._vis_token2 = None, None, None
        names = [g["name"] for g in rec2.groups]
        self.e2_group_combo.config(values=names)
        cur = self.vv["group"].get()
        self.vv["e2_group"].set(cur if cur in names else (names[0] if names else ""))
        self.vv["e2_src"].set("folder")
        self.vv["e2_on"].set(True)
        self._e2_label()
        if self.rec is not None and rec2.side == self.rec.side:
            messagebox.showwarning("RetinaMap", "Both folders are set as %s eyes. If this is the other eye, set "
                                   "its Eye on the Mark up tab of its folder, save the markup and reconstruct it."
                                   % rec2.side, parent=self)
        self._vis_redraw()
        return True

    def _e2_active(self):
        """The second eye as a dict(rec, gi, od, label, mirror) or None (one-eye plot, the usual case)."""
        if self.rec is None or not self.vv["e2_on"].get():
            return None
        if self.vv["e2_src"].get() == "mirror":
            r2 = VIS.mirror_eye(self.rec)
            return dict(rec=r2, gi=self._vis_group(), od=VIS.mirror_od(self._vis_od()), label="mirror image of this eye",
                        mirror=True)
        if self._e2 is None:
            return None
        r2 = self._e2["rec"]
        names = [g["name"] for g in r2.groups]
        n = self.vv["e2_group"].get()
        return dict(rec=r2, gi=names.index(n) if n in names else 0, od=self._e2["od"],
                    label=os.path.basename(self._e2["folder"].rstrip("/\\")), mirror=False)

    def _other_axis(self):
        """The second eye's optic axis (el, az) for the binocular zone, or None (mirror-image assumption)."""
        e2 = self._e2_active()
        if e2 is None:
            return None
        try:
            e, a, _ = VIS.eye_axis(e2["rec"], self._vis_opts(), e2["od"])
            return e, a
        except Exception:
            return None

    def _vis_dm2_needed(self, o, e2, dm1):
        """Density map of the second eye (same method and smoothing), or None while computing."""
        if e2["mirror"]:
            return VIS.mirror_dm(dm1)
        rec2 = e2["rec"]
        if not rec2.groups or not len(rec2.groups[e2["gi"]]["phi"]) or rec2.scale is None:
            return False
        V = self.hv
        try:
            bw, rim, grid = int(V["bw"].get()), int(V["rim"].get()), int(V["grid"].get())
        except (ValueError, tk.TclError):
            bw, rim, grid = 300, 75, 160
        method = "sphere" if V["method"].get() == "sphere" else "strain"
        key = (e2["gi"], method, bw, rim, grid, id(rec2))
        if getattr(self, "_vis_dm2_key", None) == key:
            return self._vis_dm2
        if getattr(self, "_vis_token2", None) == key:
            return None
        self._vis_token2 = key
        self.set_status("Computing density for the second eye...")
        gi = e2["gi"]

        def work():
            try:
                dm = (D.strain_corrected_map(rec2, gi, bw, grid, rim) if method == "strain"
                      else D.sphere_map(rec2, gi, bw, grid, rim))
                self.q.put(("call", lambda: self._vis_dm2_done(key, dm)))
            except Exception as e:
                tb = traceback.format_exc()
                self.q.put(("call", lambda e=e, tb=tb: (self.set_status("Density failed: %s" % e), print(tb))))

        threading.Thread(target=work, daemon=True).start()
        return None

    def _vis_dm2_done(self, key, dm):
        if key != getattr(self, "_vis_token2", None):
            return
        self._vis_dm2, self._vis_dm2_key, self._vis_token2 = dm, key, None
        self.set_status("Density computed (second eye)")
        self._vis_redraw()

    @staticmethod
    def _num_or(var, default):
        try:
            return float(var.get())
        except (ValueError, tk.TclError):
            return default

    def _sync_vis_group(self):
        if hasattr(self, "vv") and self.rec is not None:
            n = self.hv["group"].get()
            if n in [g["name"] for g in self.rec.groups] and self.vv["group"].get() != n:
                self.vv["group"].set(n)
                self._vis_redraw_later()

    def _vis_od(self):
        if self.ds is None or self.rec is None or self.ds.od is None or not len(self.ds.od):
            return None
        try:
            return VIS.od_retina(self.rec, self.ds.od)
        except Exception:
            return None

    def _vis_group(self):
        names = [g["name"] for g in self.rec.groups] if self.rec else []
        n = self.vv["group"].get()
        return names.index(n) if n in names else 0

    def _vis_dm_needed(self, o):
        """The polar density map for the heatmap, or None while it is being computed."""
        rec = self.rec
        gi = self._vis_group()
        V = self.hv
        try:
            bw, rim, grid = int(V["bw"].get()), int(V["rim"].get()), int(V["grid"].get())
        except (ValueError, tk.TclError):
            bw, rim, grid = 300, 75, 160
        method = "sphere" if V["method"].get() == "sphere" else "strain"
        key = (gi, method, bw, rim, grid, id(rec))
        if self._vis_dm_key == key:
            return self._vis_dm
        hk = self._dm_key
        names = [g["name"] for g in rec.groups]
        if (hk is not None and self._dm is not None and hk[1] == method and hk[0] == names[gi]
                and (hk[2], hk[3], hk[4], hk[6]) == (bw, rim, grid, id(rec))):
            self._vis_dm, self._vis_dm_key = self._dm, key
            return self._dm
        if self._vis_token == key:
            return None
        self._vis_token = key
        self.set_status("Computing density for the visual field plot...")

        def work():
            try:
                if method == "strain":
                    dm = D.strain_corrected_map(rec, gi, bw, grid, rim)
                else:
                    dm = D.sphere_map(rec, gi, bw, grid, rim)
                self.q.put(("call", lambda: self._vis_dm_done(key, dm)))
            except Exception as e:
                tb = traceback.format_exc()
                self.q.put(("call", lambda e=e, tb=tb: (self.set_status("Density failed: %s" % e), print(tb))))

        threading.Thread(target=work, daemon=True).start()
        return None

    def _vis_dm_done(self, key, dm):
        if key != self._vis_token:
            return
        self._vis_dm, self._vis_dm_key = dm, key
        self._vis_token = None
        self.set_status("Density computed")
        self._vis_redraw()

    def _vis_draw(self, fig, o, dm, e2=None, dm2=None):
        rec = self.rec
        gi = self._vis_group()
        heat_o = self._opts()
        o = dict(o)
        if o["bg"] == "transparent" and fig is self.fig_v:
            o["bg"] = "white"
        eye2 = None
        if e2 is not None:
            eye2 = dict(e2, dm=dm2 if (o["show"] != "dots" and dm2 is not False) else None)
        VIS.draw_visual(fig, rec, o, gi, dm if o["show"] != "dots" else None, heat_o, od=self._vis_od(), eye2=eye2)

    def _vis_redraw(self):
        if not hasattr(self, "fig_v"):
            return
        self._sync_rim_full()
        self._vis_dirty = False
        fig = self.fig_v
        fig.clear()
        msg = None
        if self.rec is None:
            msg = "No reconstruction yet. Reconstruct first (tab 2)."
        o = self._vis_opts()
        dm = None
        if msg is None and o["show"] != "dots":
            if not any(len(g["phi"]) for g in self.rec.groups):
                msg = "This folder has no cells, so there is nothing to plot in visual space."
            elif self.rec.scale is None:
                msg = "This folder has no scale (µm per pixel), so there is no heatmap. Choose 'Dots only'."
            else:
                dm = self._vis_dm_needed(o)
                if dm is None:
                    msg = "Computing the density..."
        if msg is None and o["aim"] == "od" and self._vis_od() is None:
            msg = ("Mark the optic disc on the Mark up tab (Mark optic disc, then Save markup) to aim the eye "
                   "by the optic disc.")
        if msg is None and not self.rec.groups and o["show"] == "dots":
            msg = "This folder has no cells."
        e2 = self._e2_active() if msg is None else None
        dm2 = None
        if e2 is not None:
            if o["aim"] == "od" and e2["od"] is None:
                msg = ("The second eye has no optic disc marked. Mark it in its folder, or aim by the optic axis.")
            elif o["show"] != "dots":
                dm2 = self._vis_dm2_needed(o, e2, dm)
                if dm2 is None:
                    msg = "Computing the density of the second eye..."
        if msg:
            fig.text(0.5, 0.5, msg, ha="center", va="center", fontsize=13, color="#666", wrap=True)
            self.can_v.draw_idle()
            self.vis_info.config(text="")
            return
        try:
            self._vis_draw(fig, o, dm, e2, dm2)
            gi = self._vis_group()
            el, az = VIS.cells_visual(self.rec, gi, o, self._vis_od())
            ok = np.isfinite(el)
            sgn = VIS.eye_sign(self.rec.side)
            contra = np.sum(ok & (sgn * az < 0))
            ax_el, ax_az, _ = VIS.eye_axis(self.rec, o, self._vis_od())
            other = None
            if e2 is not None:
                e2el, e2az, _ = VIS.eye_axis(e2["rec"], o, e2["od"])
                other = (e2el, e2az)
            nb = int(np.sum(VIS.in_binocular(np.radians(el[ok]), np.radians(az[ok]), ax_el, ax_az, other)))
            txt = ("%s: %d cells. %d (%.0f%%) lie across the vertical midline, in the other eye's half of the "
                   "visual field. %d (%.0f%%) are in the binocular zone (%.0f° wide at the horizon)."
                   % (self.rec.groups[gi]["name"], ok.sum(), contra, 100.0 * contra / max(ok.sum(), 1), nb,
                      100.0 * nb / max(ok.sum(), 1), VIS.binocular_width(ax_el, ax_az, other=other)))
            if e2 is not None:
                r2 = e2["rec"]
                el2, az2 = VIS.cells_visual(r2, e2["gi"], o, e2["od"])
                ok2 = np.isfinite(el2)
                nb2 = int(np.sum(VIS.in_binocular(np.radians(el2[ok2]), np.radians(az2[ok2]), other[0], other[1],
                                                  (ax_el, ax_az))))
                txt = ("First eye (%s) - " % self.rec.side) + txt + (
                    "\n\nSecond eye (%s, %s) - %s: %d cells, %d (%.0f%%) in the binocular zone."
                    % (r2.side, e2["label"], r2.groups[e2["gi"]]["name"], ok2.sum(), nb2,
                       100.0 * nb2 / max(ok2.sum(), 1)))
                if r2.side == self.rec.side:
                    txt += "\n\nWarning: both eyes are set as %s eyes." % r2.side
            self.vis_info.config(text=txt)
        except Exception as e:
            traceback.print_exc()
            fig.clear()
            fig.text(0.5, 0.5, "Could not draw:\n%s" % e, ha="center", va="center", fontsize=12, color="#a00")
        self.can_v.draw_idle()

    def _vis_size(self):
        try:
            return float(self.vv["w"].get()), float(self.vv["h"].get()), float(self.vv["dpi"].get())
        except ValueError:
            return 9.0, 6.5, 300.0

    def _vis_export(self, ext):
        if self.rec is None:
            return
        o = self._vis_opts()
        dm = None
        if o["show"] != "dots":
            dm = self._vis_dm_needed(o)
            if dm is None:
                self.error("The density is still being computed; try again in a moment.")
                return
        e2 = self._e2_active()
        dm2 = None
        if e2 is not None and o["show"] != "dots":
            dm2 = self._vis_dm2_needed(o, e2, dm)
            if dm2 is None:
                self.error("The second eye's density is still being computed; try again in a moment.")
                return
        p = filedialog.asksaveasfilename(defaultextension="." + ext,
                                         initialfile="visual_field_%s%s.%s" % (o["projection"],
                                                                                "_two_eyes" if e2 else "", ext),
                                         initialdir=self.ds.folder if self.ds else None,
                                         filetypes=[(ext.upper(), "*." + ext)])
        if not p:
            return
        w, h, dpi = self._vis_size()
        fig = Figure(figsize=(w, h))
        try:
            self._vis_draw(fig, o, dm, e2, dm2)
            fig.savefig(p, dpi=dpi, transparent=o["bg"] == "transparent")
            self.set_status("Saved %s" % p)
        except Exception as e:
            self.error("Could not save:\n%s" % e)

    def _vis_csv(self):
        if self.rec is None:
            return
        o = self._vis_opts()
        p = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="cells_visual_field.csv",
                                         initialdir=self.ds.folder if self.ds else None)
        if not p:
            return
        try:
            note = VIS.write_cells_csv(p, self.rec, o, self._vis_od(), eye2=self._e2_active())
            self.set_status("Saved %s (%s)" % (p, note))
        except Exception as e:
            self.error("Could not save:\n%s" % e)

    @staticmethod
    def _n_in(g):
        """Cells of an ROI set that lie on the reconstructed retina (inside the outline)."""
        return int(np.sum(np.isfinite(g["phi"])))

    def _count_line(self, g):
        n, tot = self._n_in(g), len(g["phi"])
        return "%s: %d cells on the retina" % (g["name"], n) + (
            " (%d in the ROI set, %d outside the outline)" % (tot, tot - n) if tot != n else "")

    def _rv_group_rows(self):
        """One row per cell group in the Reconstruct tab: tick, count, size and colour."""
        names = [(g["name"], self._n_in(g)) for g in self.rec.groups] if self.rec else []
        if names == self.rv_gnames:
            return
        self.rv_gnames = names
        for w in self.rv_gframe.winfo_children():
            w.destroy()
        old = self.rv_gvars
        self.rv_gvars = {}
        cols = ["red", "green", "blue", "orange", "magenta", "cyan", "yellow", "purple", "brown", "black", "white",
                "grey", "lime"]
        sizes = ["auto", "1", "1.5", "2", "2.5", "3", "4", "5", "6", "8", "10", "14"]
        for g in self.rec.groups:
            sv = tk.BooleanVar(value=old[g["name"]][0].get() if g["name"] in old else True)
            cv = tk.StringVar(value=old[g["name"]][1].get() if g["name"] in old else g["colour"])
            zv = tk.StringVar(value=old[g["name"]][2].get() if g["name"] in old else "auto")
            self.rv_gvars[g["name"]] = (sv, cv, zv)
            f = ttk.Frame(self.rv_gframe)
            f.pack(fill="x")
            ttk.Checkbutton(f, text="%s  (n=%d)" % (g["name"], self._n_in(g)), variable=sv,
                            command=self.draw_recon).pack(side="left")
            ttk.Button(f, text="✕", width=2, command=lambda n=g["name"]: self.delete_group(n)).pack(side="right")
            c = ttk.Combobox(f, values=cols, textvariable=cv, width=9)
            c.pack(side="right")
            c.bind("<<ComboboxSelected>>", lambda e: self.draw_recon())
            c.bind("<Return>", lambda e: self.draw_recon())
            z = ttk.Combobox(f, values=sizes, textvariable=zv, width=5)
            z.pack(side="right", padx=3)
            z.bind("<<ComboboxSelected>>", lambda e: self.draw_recon())
            z.bind("<Return>", lambda e: self.draw_recon())

    def _rv_show_groups(self):
        """Scroll the Reconstruct tab's left panel to the cell group list."""
        try:
            self.update_idletasks()
            tot = max(self.rv_left.winfo_height(), 1)
            y = self.rv_gframe.winfo_rooty() - self.rv_left.winfo_rooty()
            self.rv_cnv.yview_moveto(max(0.0, (y - 40) / tot))
        except Exception:
            pass

    def delete_group(self, name):
        """Delete a cell group. A group made on the Co-localisation tab is only removed from this session.
        A group from the folder is removed from datapoints.csv and from the saved reconstruction (the
        reconstruction itself stays valid; the original ROI files are not touched)."""
        if self.rec is None or self.ds is None:
            return
        names = [g["name"] for g in self.rec.groups]
        if name not in names:
            return
        g = self.rec.groups[names.index(name)]
        derived = bool(g.get("derived"))
        if derived:
            if not messagebox.askyesno("Delete group", "Remove the group %s (%d cells)?\n\nIt was made on the "
                                       "Co-localisation tab and is not saved in the folder." % (name, len(g["phi"]))):
                return
        else:
            if len(self.rec.groups) - sum(1 for x in self.rec.groups if x.get("derived")) <= 1:
                messagebox.showinfo("Delete group", "This is the only cell group in the folder, so it cannot be deleted.")
                return
            if not messagebox.askyesno(
                    "Delete group", "Permanently delete the group %s (%d cells) from this folder?\n\n"
                    "It is removed from datapoints.csv and from the saved reconstruction. Your original ROI files "
                    "are not touched, and you can add the cells again later with 'Add cells...'.\n\n"
                    "This cannot be undone." % (name, len(g["phi"])), icon="warning"):
                return
            try:
                keep = [x for x in read_datapoints(self.ds.folder) if x[0] != name]
                write_datapoints(self.ds.folder, keep)
            except Exception as e:
                messagebox.showerror("Delete group", "Could not rewrite datapoints.csv: %s" % e)
                return
            self.ds.groups = [x for x in self.ds.groups if x[0] != name]
        self.rec.groups = [x for x in self.rec.groups if x["name"] != name]
        if not derived:
            f = os.path.join(self.ds.folder, "reconstruction.npz")
            if os.path.exists(f):
                try:
                    full = self.rec.groups
                    self.rec.groups = [x for x in full if not x.get("derived")]
                    try:
                        self.rec.save(f)
                        self.rec.export_csv(os.path.join(self.ds.folder, "cells_spherical.csv"))
                    finally:
                        self.rec.groups = full
                except Exception as e:
                    messagebox.showwarning("Delete group", "The group was removed from datapoints.csv, but the "
                                           "saved reconstruction could not be updated (%s). Reconstruct again." % e)
        self.rv_gnames = None
        if not derived:
            self.draw_markup()
        self.draw_recon()
        self._update_groups()
        self._heat_compute()
        if self._col is not None and name in (self._col["nameA"], self._col["nameB"]):
            self._coloc_reset()
        if self._tile is not None and name in [p["name"] for p in self._tile["pops"]]:
            self._tile_reset()
        self.set_status("Deleted group %s." % name)

    # ------------------------------------------------------------------ tiling (mosaic analysis)
    def _build_tiling_tab(self):
        left = ttk.Frame(self.tab_tile, padding=8, width=345)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        pf, self.fig_t, self.can_t, self.tb_t = self._plot_area(self.tab_tile)
        pf.pack(side="left", fill="both", expand=True)
        self.tlv = dict(view=tk.StringVar(value="sphere"), field=tk.StringVar(value="300"),
                        n=tk.StringVar(value="99"), title=tk.StringVar(value=""), together=tk.BooleanVar(value=False),
                        show=tk.StringVar(value="voronoi"))
        self.tile_gvars = {}
        ttk.Label(left, text="Is a cell type a regular mosaic, and do its dendrites tile the retina? Voronoi "
                             "domains, NNRI / VDRI against random patterns, density recovery profile and coverage.",
                  foreground="#555", wraplength=320, justify="left").pack(anchor="w")
        ttk.Label(left, text="Cell groups (analysed separately):").pack(anchor="w", pady=(8, 0))
        self.tile_gframe = ttk.Frame(left)
        self.tile_gframe.pack(fill="x")
        ttk.Checkbutton(left, text="Also analyse the ticked groups together", variable=self.tlv["together"]).pack(
            anchor="w", pady=(2, 0))
        ttk.Label(left, text="Work on:").pack(anchor="w", pady=(6, 0))
        ttk.Radiobutton(left, text="Reconstructed retina (true areas on the eye)", value="sphere",
                        variable=self.tlv["view"]).pack(anchor="w")
        ttk.Radiobutton(left, text="Wholemount (as imaged)", value="flat", variable=self.tlv["view"]).pack(anchor="w")
        g = ttk.Frame(left)
        g.pack(fill="x", pady=(6, 0))
        ttk.Label(g, text="Dendritic field diameter (µm)").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(g, textvariable=self.tlv["field"], width=8).grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(g, text="Random patterns").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Entry(g, textvariable=self.tlv["n"], width=8).grid(row=1, column=1, sticky="w", padx=4)
        ttk.Label(g, text="Title").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Entry(g, textvariable=self.tlv["title"], width=22).grid(row=2, column=1, sticky="we", padx=4)
        ttk.Button(left, text="Analyse tiling", command=self.run_tiling).pack(fill="x", pady=(8, 2))
        sf = ttk.Frame(left)
        sf.pack(fill="x", pady=(4, 0))
        ttk.Label(sf, text="Show:").pack(side="left")
        for txt, v in (("Voronoi", "voronoi"), ("Coverage", "coverage"), ("Statistics", "stats")):
            ttk.Radiobutton(sf, text=txt, value=v, variable=self.tlv["show"], command=self._tile_draw).pack(
                side="left", padx=2)
        bf = ttk.Frame(left)
        bf.pack(fill="x", pady=(4, 0))
        ttk.Button(bf, text="Save figure...", command=self.tile_fig).pack(side="left", fill="x", expand=True)
        ttk.Button(bf, text="Save all results...", command=self.tile_save_all).pack(side="left", fill="x",
                                                                                     expand=True, padx=(4, 0))
        ttk.Label(left, text="Random patterns give NNRI and VDRI of about 1.9; regular mosaics 3 or more. Coverage "
                             "about 1 = dendrites tile without overlap. Grey domains (cut by the margin or a tear) "
                             "are left out. More in Help.",
                  foreground="#555", wraplength=320, justify="left").pack(anchor="w", pady=(6, 0))
        self.tile_summary = ttk.Label(left, text="", justify="left", wraplength=325, font=("TkDefaultFont", 10))
        self.tile_summary.pack(anchor="w", pady=6)
        self._tile = None
        self._tile_blank()

    def _tile_blank(self, msg="Reconstruct the retina, tick one or more cell groups\nand click 'Analyse tiling'."):
        self.fig_t.clf()
        ax = self.fig_t.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=13, color="#666", transform=ax.transAxes)
        self.can_t.draw_idle()

    def _tile_groups(self):
        names = [g["name"] for g in self.rec.groups] if self.rec else []
        old = {n: v.get() for n, v in self.tile_gvars.items()}
        for w in self.tile_gframe.winfo_children():
            w.destroy()
        self.tile_gvars = {}
        for i, n in enumerate(names):
            g = self.rec.groups[i]
            nin = int(np.isfinite(np.asarray(g["phi"], float)).sum())
            v = tk.BooleanVar(value=old.get(n, False))
            self.tile_gvars[n] = v
            ttk.Checkbutton(self.tile_gframe, text="%s  (n=%d)" % (n, nin), variable=v).grid(
                row=i // 2, column=i % 2, sticky="w", padx=(0, 8))
        if names and not any(v.get() for v in self.tile_gvars.values()):
            self.tile_gvars[names[0]].set(True)

    def _tile_reset(self):
        self._tile = None
        if hasattr(self, "tile_summary"):
            self.tile_summary.config(text="")
            if self.ds is not None:
                self.tlv["title"].set("%s - Tiling" % folder_title(self.ds.folder))
            self._tile_blank()

    def run_tiling(self):
        if self.rec is None:
            messagebox.showinfo("Tiling", "Reconstruct the retina first (Reconstruct tab).")
            return
        names = [g["name"] for g in self.rec.groups]
        chosen = [n for n in names if n in self.tile_gvars and self.tile_gvars[n].get()]
        if not chosen:
            messagebox.showinfo("Tiling", "Tick at least one cell group.")
            return
        if len(chosen) > 4:
            messagebox.showinfo("Tiling", "Tick at most four groups.")
            return
        try:
            field = float(self.tlv["field"].get())
            n = int(float(self.tlv["n"].get() or 0))
            assert field > 0 and n >= 0
        except (ValueError, AssertionError):
            messagebox.showerror("Tiling", "Field diameter must be a positive number and random patterns a whole number.")
            return
        groups = [self.rec.groups[names.index(c)] for c in chosen]
        self.config(cursor="watch")

        def prog(msg):
            self.set_status(msg)
            self.update_idletasks()
        try:
            res = TL.analyse(self.rec, groups, view=self.tlv["view"].get(), field_um=field, n_random=n,
                             progress=prog, combined=self.tlv["together"].get())
        except Exception as e:
            self.config(cursor="")
            messagebox.showerror("Tiling", "The analysis failed: %s" % e)
            return
        finally:
            self.config(cursor="")
        self._tile = res
        lines = TL.summary_lines(res)
        if not self.rec.scale:
            lines.append("\nNo scale.csv: distances are in pixels.")
        self.tile_summary.config(text="\n".join(lines))
        self._tile_draw()
        self.set_status("Tiling done (%s)." % ", ".join(chosen))

    def _tile_draw(self):
        if self._tile is None:
            return
        TL.DRAWERS[self.tlv["show"].get()](self.fig_t, self._tile, title=self.tlv["title"].get().strip() or None)
        self.can_t.draw_idle()

    def tile_fig(self):
        if self._tile is None:
            messagebox.showinfo("Tiling", "Analyse tiling first.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".png", initialdir=self.ds.folder,
                                         initialfile="tiling_%s_%s.png" % (self.tlv["show"].get(), self._tile["view"]),
                                         filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if p:
            self.fig_t.savefig(p, dpi=300, facecolor="white")
            self.set_status("Saved " + p)

    def tile_save_all(self):
        if self._tile is None:
            messagebox.showinfo("Tiling", "Analyse tiling first.")
            return
        d = filedialog.askdirectory(initialdir=self.ds.folder, title="Folder for the tiling results "
                                    "(a 'Tiling' folder inside the retina folder is suggested)")
        if not d:
            return
        if os.path.normpath(d) == os.path.normpath(self.ds.folder):
            d = os.path.join(d, "Tiling")
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            out = TL.save_all(self._tile, d, title=self.tlv["title"].get().strip() or None)
        finally:
            self.config(cursor="")
        self.set_status("Saved %d files to %s" % (len(out), d))

    # ------------------------------------------------------------------ co-localisation
    def _build_coloc_tab(self):
        left = ttk.Frame(self.tab_col, padding=8, width=345)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        pf, self.fig_c, self.can_c, self.tb_c = self._plot_area(self.tab_col)
        pf.pack(side="left", fill="both", expand=True)
        self.cv = dict(a=tk.StringVar(), b=tk.StringVar(), tol=tk.StringVar(value="5"),
                       shift=tk.BooleanVar(value=False), n=tk.StringVar(value="200"),
                       title=tk.StringVar(value=""))
        ttk.Label(left, text="Pairs the cells of two ROI sets that sit on the same cell (closest pairs "
                             "first, each cell used once). Uses cells inside the outline of the reconstruction.",
                  foreground="#555", wraplength=320, justify="left").pack(anchor="w")
        g = ttk.Frame(left)
        g.pack(fill="x", pady=(8, 0))
        for r, (lab, key) in enumerate((("Marker A", "a"), ("Marker B", "b"))):
            ttk.Label(g, text=lab).grid(row=r, column=0, sticky="w", pady=2)
            c = ttk.Combobox(g, textvariable=self.cv[key], state="readonly", width=24)
            c.grid(row=r, column=1, sticky="we", padx=4, pady=2)
            setattr(self, "col_combo_" + key, c)
        ttk.Label(g, text="Tolerance (µm)").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Entry(g, textvariable=self.cv["tol"], width=8).grid(row=2, column=1, sticky="w", padx=4)
        ttk.Label(g, text="Chance repeats").grid(row=3, column=0, sticky="w", pady=2)
        ttk.Entry(g, textvariable=self.cv["n"], width=8).grid(row=3, column=1, sticky="w", padx=4)
        ttk.Label(g, text="Title").grid(row=4, column=0, sticky="w", pady=2)
        ttk.Entry(g, textvariable=self.cv["title"], width=26).grid(row=4, column=1, sticky="we", padx=4)
        ttk.Checkbutton(left, text="Correct a constant shift between A and B\n(only if they were drawn on "
                                   "different images)", variable=self.cv["shift"]).pack(anchor="w", pady=(6, 0))
        ttk.Button(left, text="Find co-localised cells", command=self.run_coloc).pack(fill="x", pady=(8, 2))
        self.col_summary = ttk.Label(left, text="", justify="left", wraplength=320)
        self.col_summary.pack(anchor="w", pady=6)
        ttk.Label(left, text="Add as a cell group:").pack(anchor="w", pady=(4, 0))
        bf = ttk.Frame(left)
        bf.pack(fill="x")
        for i, (txt, k) in enumerate((("A+ B+", "pair"), ("A+ B-", "A"), ("B+ A-", "B"))):
            ttk.Button(bf, text=txt, width=8, command=lambda k=k: self.coloc_add_group(k)).grid(
                row=0, column=i, sticky="we", padx=1, pady=2)
            bf.columnconfigure(i, weight=1)
        ttk.Button(left, text="Save cell list (CSV)...", command=self.coloc_csv).pack(fill="x", pady=2)
        ttk.Button(left, text="Save ROI.zip of the pairs (for ImageJ)...", command=self.coloc_roi).pack(fill="x", pady=2)
        ttk.Button(left, text="Save figure...", command=self.coloc_fig).pack(fill="x", pady=2)
        ttk.Label(left, text="Tolerance: under half the smallest soma diameter keeps touching neighbours "
                             "apart (5 µm for 8-20 µm somata). Check the histogram: true doubles form a peak "
                             "near 0, chance pairs follow the red line. The A+B group can be used on the "
                             "Reconstruct, Heatmap and Visual field tabs until the folder is closed.",
                  foreground="#555", wraplength=320, justify="left").pack(anchor="w", pady=(10, 0))
        self._col = None
        self._coloc_blank()

    def _coloc_blank(self, msg="Reconstruct the retina, choose two markers and click\n"
                               "'Find co-localised cells'."):
        self.fig_c.clf()
        ax = self.fig_c.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=13, color="#666", transform=ax.transAxes)
        self.can_c.draw_idle()

    def _coloc_groups(self):
        names = [g["name"] for g in self.rec.groups] if self.rec else []
        self.col_combo_a.config(values=names)
        self.col_combo_b.config(values=names)
        if names and self.cv["a"].get() not in names:
            self.cv["a"].set(names[0])
        if names and self.cv["b"].get() not in names:
            self.cv["b"].set(names[1] if len(names) > 1 else names[0])

    def _coloc_reset(self):
        self._col = None
        self.col_summary.config(text="")
        if self.ds is not None:
            self.cv["title"].set("%s - Co-localisation" % folder_title(self.ds.folder))
        self._coloc_blank()

    def run_coloc(self):
        if self.rec is None:
            messagebox.showinfo("Co-localisation", "Reconstruct the retina first (Reconstruct tab).")
            return
        names = [g["name"] for g in self.rec.groups]
        a, b = self.cv["a"].get(), self.cv["b"].get()
        if a not in names or b not in names or a == b:
            messagebox.showinfo("Co-localisation", "Choose two different cell groups.")
            return
        try:
            tol = float(self.cv["tol"].get())
            n = int(float(self.cv["n"].get() or 0))
            assert tol > 0 and n >= 0
        except (ValueError, AssertionError):
            messagebox.showerror("Co-localisation", "Tolerance must be a positive number and repeats a whole number.")
            return
        ga, gb = self.rec.groups[names.index(a)], self.rec.groups[names.index(b)]
        self.set_status("Pairing %s with %s..." % (a, b))
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            r = CL.colocalise(self.rec, ga, gb, tol_um=tol, correct_shift=self.cv["shift"].get(), n_chance=n)
        finally:
            self.config(cursor="")
        self._col = r
        lines = CL.summary_lines(r)
        if not self.rec.scale:
            lines.append("No scale.csv: distances are in pixels.")
        self.col_summary.config(text="\n".join(lines))
        CL.draw(self.fig_c, r, self.rec, title=self.cv["title"].get().strip() or None,
                colours=(ga["colour"], gb["colour"], "#00c853"))
        self.can_c.draw_idle()
        self.set_status("%s + %s: %d co-localised cells" % (a, b, r["n_pair"]))

    def coloc_add_group(self, kind="pair"):
        """kind: "pair" (A+B+), "A" (A+ B-) or "B" (B+ A-): add that set as a new cell group."""
        r = self._col
        if r is None or self.rec is None:
            messagebox.showinfo("Co-localisation", "Find co-localised cells first.")
            return
        names = [g["name"] for g in self.rec.groups]
        if r["nameA"] not in names or r["nameB"] not in names:
            return
        ga, gb = self.rec.groups[names.index(r["nameA"])], self.rec.groups[names.index(r["nameB"])]
        used = {st[1].get().lower() for st in self.rv_gvars.values()} | {x["colour"].lower() for x in self.rec.groups}
        col = next((c for c in ("lime", "cyan", "magenta", "orange", "yellow", "purple", "brown", "red", "blue", "green")
                    if c not in used), "lime")
        if kind == "A":
            g = CL.only_group(r, ga, "A", colour=col)
        elif kind == "B":
            g = CL.only_group(r, gb, "B", colour=col)
        else:
            g = CL.pair_group(r, ga, colour=col)
        if g["name"] in names:
            self.rec.groups[names.index(g["name"])] = g
        else:
            self.rec.groups.append(g)
        self.draw_recon()
        self._update_groups()
        self.nb.select(self.tab_rec)
        self._rv_show_groups()
        self.set_status("Added group %s (%d cells) to the Reconstruct tab list (delete it with the ✕). It lasts "
                        "until the folder is reopened; save the cell list to keep it." % (g["name"], len(g["phi"])))

    def coloc_csv(self):
        r = self._col
        if r is None:
            messagebox.showinfo("Co-localisation", "Find co-localised cells first.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", initialdir=self.ds.folder,
                                         initialfile="colocalisation_%s_%s.csv" % (r["nameA"], r["nameB"]),
                                         filetypes=[("CSV", "*.csv")])
        if p:
            CL.write_csv(r, p, self.rec.offset)
            self.set_status("Saved " + p)

    def coloc_roi(self):
        r = self._col
        if r is None:
            messagebox.showinfo("Co-localisation", "Find co-localised cells first.")
            return
        if not r["n_pair"]:
            messagebox.showinfo("Co-localisation", "There are no pairs to export.")
            return
        mult = simpledialog.askfloat(
            "ROI.zip", "Coordinates are written in this folder's picture pixels.\n\nIf the picture in the folder is a "
            "downscaled copy of the full-size image, enter the downscale factor (e.g. 4 for a 0.25x copy) so the ROIs "
            "fit the full-size image in ImageJ. Otherwise leave it at 1.", initialvalue=1.0, minvalue=0.01,
            maxvalue=1000, parent=self)
        if mult is None:
            return
        p = filedialog.asksaveasfilename(defaultextension=".zip", initialdir=self.ds.folder,
                                         initialfile="colocalised_%s_%s_ROIs.zip" % (r["nameA"], r["nameB"]),
                                         filetypes=[("ImageJ ROI zip", "*.zip")])
        if not p:
            return
        names = [g["name"] for g in self.rec.groups]
        cols = tuple(self.rec.groups[names.index(n)]["colour"] if n in names else c
                     for n, c in ((r["nameA"], "#0000ff"), (r["nameB"], "#ff0000")))
        cols = tuple(c if isinstance(c, str) and c.startswith("#") else d for c, d in zip(cols, ("#0000ff", "#ff0000")))
        n = CL.write_roi_zip(r, p, self.rec.offset, colours=cols, px_mult=mult)
        self.set_status("Saved %d ROIs (%d pairs, %s and %s) to %s. In ImageJ: drag onto the image, ROI Manager > "
                        "Show All." % (n, r["n_pair"], r["nameA"], r["nameB"], p))

    def coloc_fig(self):
        if self._col is None:
            messagebox.showinfo("Co-localisation", "Find co-localised cells first.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".png", initialdir=self.ds.folder,
                                         initialfile="colocalisation_%s_%s.png" % (self._col["nameA"], self._col["nameB"]),
                                         filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if p:
            self.fig_c.savefig(p, dpi=300, facecolor="white")
            self.set_status("Saved " + p)

    # ------------------------------------------------------------------ heatmap
    def _update_groups(self):
        names = [g["name"] for g in self.rec.groups] if self.rec else []
        if hasattr(self, "col_combo_a"):
            self._coloc_groups()
        if hasattr(self, "tile_gframe"):
            self._tile_groups()
        self.group_combo.config(values=names)
        if names and self.hv["group"].get() not in names:
            self.hv["group"].set(names[0])
        if hasattr(self, "vis_group_combo"):
            self.vis_group_combo.config(values=names)
            if names and self.vv["group"].get() not in names:
                self.vv["group"].set(names[0])
            self._vis_dm_key = None
            self._vis_redraw_later()
        if self.rec and max([len(g["phi"]) for g in self.rec.groups] + [0]) > 5000:
            self.hv["points"].set(False)  # thousands of dots hide the heatmap; tick "Show cells" to see them

    def _opts(self):
        V = self.hv

        def num(name, default=None):
            try:
                s = str(V[name].get()).strip()
                return float(s) if s else default
            except (ValueError, tk.TclError):
                return default

        return dict(scale_mode=V["scale_mode"].get(), pmin=num("pmin", 0), pmax=num("pmax", 99),
                    vmin=num("vmin"), vmax=num("vmax"), logscale=V["logscale"].get(), lut=V["lut"].get(),
                    rev=V["rev"].get(), nlev=int(V["nlev"].get()), points=V["points"].get(),
                    pt_size=float(V["pt_size"].get()), pt_alpha=float(V["pt_alpha"].get()), pt_col=V["pt_col"].get(),
                    pt_by_density=V["pt_by_density"].get(), heat_show=V["heat_show"].get(), pt_edge=V["pt_edge"].get(),
                    outline=V["outline"].get(), poles=V["poles"].get(), grid=V["grid_on"].get(),
                    grid_step=float(V["grid_step"].get()), grid_col=V["grid_col"].get(), seams=V["seams"].get(),
                    grid_labels=V["grid_labels"].get(),
                    seam_col=V["seam_col"].get(), contours=int(V["contours"].get()), title=V["title"].get(),
                    cb_label=V["cb_label"].get(), colorbar=V["colorbar"].get(), bg=V["bg"].get(),
                    scalebar=V["scalebar"].get(), rimline=V["rimline"].get(),
                    grid_alpha=float(V["grid_alpha"].get()), label_size=float(V["label_size"].get()),
                    sb_len=float(V["sb_len"].get()), sb_lw=float(V["sb_lw"].get()), sb_fs=float(V["sb_fs"].get()),
                    heat_alpha=float(V["heat_alpha"].get()), bino_col=V["bino_col"].get(),
                    bino_alpha=float(V["bino_alpha"].get()))

    def _heat_key(self):
        V = self.hv
        return (V["group"].get(), V["method"].get(), int(V["bw"].get()), int(V["rim"].get()), int(V["grid"].get()),
                bool(V["dorsal_up"].get()), id(self.rec))

    def _heat_compute(self):
        if self.rec is None:
            self._heat_placeholder("No reconstruction yet. Reconstruct first (tab 2).")
            return
        names = [g["name"] for g in self.rec.groups]
        if not names:
            self._heat_placeholder("This folder has no cells (datapoints.csv), so there is no heatmap.\n"
                                   "The reconstructed picture is on the Reconstruct tab (polar view).")
            return
        if self.rec.scale is None:
            self._heat_placeholder("No scale (µm per pixel) for this folder: add scale.csv, then reconstruct again.")
            return
        key = self._heat_key()
        if key == self._dm_key and self._dm is not None:
            self._heat_redraw()
            return
        gi = names.index(self.hv["group"].get()) if self.hv["group"].get() in names else 0
        method, bw, rim, grid, dup = key[1], key[2], key[3], key[4], key[5]
        rec = self.rec
        self.set_status("Computing density...")
        self._heat_token = key

        def work():
            try:
                if method == "strain":
                    dm = D.strain_corrected_map(rec, gi, bw, grid, rim)
                elif method == "sphere":
                    dm = D.sphere_map(rec, gi, bw, grid, rim)
                else:
                    fn, M, dorsal = D.flat_transform(rec, dup, bool(getattr(rec, "LRflip", False)),
                                                    bool(getattr(rec, "DVflip", False)))
                    dm = D.flat_density_map(rec, gi, bw, grid, rim, rotate=fn)
                    dm["dorsal"] = dorsal
                    dm["rot"] = M if fn is not None else None
                self.q.put(("call", lambda: self._heat_done(key, dm)))
            except Exception as e:
                tb = traceback.format_exc()
                self.q.put(("call", lambda e=e, tb=tb: (self.set_status("Density failed: %s" % e), print(tb))))

        threading.Thread(target=work, daemon=True).start()

    def _heat_done(self, key, dm):
        if key != self._heat_token:
            return
        self._dm = dm
        self._dm_key = key
        self.set_status("Density computed")
        self._heat_redraw()

    def _heat_placeholder(self, msg):
        self.fig_h.clear()
        self.fig_h.text(0.5, 0.5, msg, ha="center", va="center", fontsize=13, color="#666")
        self.can_h.draw_idle()
        self.stats.config(text="")

    def _underlay(self):
        if self.img is None or self.rec is None or self.rec.scale is None:
            return None
        arr, W, H = self.img
        sc = self.rec.scale
        ext = [0, W * sc, (self.rec.offset - H) * sc, self.rec.offset * sc]
        return (arr, ext, self._dm.get("rot"))

    def _draw_heat(self, fig):
        o = self._opts()
        if self._dm["kind"] == "flat" and self.hv["underlay"].get():
            o["underlay"] = self._underlay()
        if o["bg"] == "transparent" and fig is self.fig_h:
            o["bg"] = "white"
        if self.hv["bino"].get():
            try:
                ax_el, ax_az, _ = VIS.eye_axis(self.rec, self._vis_opts(), self._vis_od())
                other = self._other_axis()
                if self._dm["kind"] == "polar":
                    o["bino_mask"] = VIS.polar_zone_fn(self.rec, ax_el, ax_az, other)
                else:
                    o["bino_mask"] = VIS.flat_zone_fn(self.rec, ax_el, ax_az, self._dm.get("rot"), other=other)
            except Exception as e:
                self.set_status("Binocular zone not drawn: %s" % e)
        return D.draw_map(fig, self._dm, self.rec, o)

    def _heat_redraw(self):
        if self._dm is None:
            return
        try:
            self._draw_heat(self.fig_h)
        except Exception as e:
            traceback.print_exc()
            self.set_status("Drawing failed: %s" % e)
        self.can_h.draw_idle()
        dm = self._dm
        st = D.density_stats(dm)
        meth = {"strain": "strain-corrected", "sphere": "uncorrected (sphere)", "flat": "wholemount (flat)"}[self._dm_key[1]]
        self.stats.config(text="Method: %s\nCells used: %d of %d (%d excluded)\nAnalysed area: %.2f mm²\n"
                               "Mean density: %.0f cells/mm²\nSmoothed: min %.0f | median %.0f | max %.0f"
                               % (meth, dm["n_in"], dm["n_total"], dm["n_total"] - dm["n_in"], dm["area_mm2"],
                                  st["mean"], st["min"], st["median"], st["max"]))

    def _fill_range(self):
        if self._dm is None:
            return
        zz = self._dm["z"][np.isfinite(self._dm["z"])]
        if zz.size:
            self.hv["vmin"].set(str(int(round(zz.min()))))
            self.hv["vmax"].set(str(int(round(zz.max()))))
            self.hv["scale_mode"].set("manual")
            self._heat_redraw()

    def _export_fig(self, path):
        try:
            w = float(self.hv["w"].get())
            h = float(self.hv["h"].get())
            dpi = float(self.hv["dpi"].get())
        except ValueError:
            w, h, dpi = 8, 6.7, 300
        fig = Figure(figsize=(w, h))
        self._draw_heat(fig)
        transparent = self.hv["bg"].get() == "transparent"
        fig.savefig(path, dpi=dpi, transparent=transparent)

    def _export(self, ext):
        if self._dm is None:
            return
        meth = self._dm_key[1]
        p = filedialog.asksaveasfilename(defaultextension="." + ext, initialfile="density_heatmap_%s.%s" % (meth, ext),
                                         initialdir=self.ds.folder if self.ds else None,
                                         filetypes=[(ext.upper(), "*." + ext)])
        if p:
            self._export_fig(p)
            self.set_status("Saved %s" % p)

    def _export_here(self):
        if self._dm is None or self.rec is None:
            return
        meth = self._dm_key[1]
        for ext in ("png", "pdf"):
            self._export_fig(os.path.join(self.rec.folder, "density_heatmap_%s.%s" % (meth, ext)))
        self.set_status("Saved density_heatmap_%s.png and .pdf in %s" % (meth, self.rec.folder))

    def _export_grid(self):
        if self._dm is None:
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="density_grid.csv",
                                         initialdir=self.ds.folder if self.ds else None)
        if p:
            D.grid_csv(self._dm, p)
            self.set_status("Saved %s" % p)

    def _save_fig(self, fig, base, ext="png"):
        p = filedialog.asksaveasfilename(defaultextension="." + ext, initialfile="%s.%s" % (base, ext),
                                         initialdir=self.ds.folder if self.ds else None,
                                         filetypes=[(ext.upper(), "*." + ext)])
        if p:
            fig.savefig(p, dpi=300)
            self.set_status("Saved %s" % p)

    def summary_pdf(self):
        if self.rec is None or self.ds is None:
            self.error("Reconstruct the retina first (tab 2).")
            return
        has_cells = any(len(g["phi"]) for g in self.rec.groups)
        if has_cells and self.rec.scale is None:
            self.error("This folder has no scale (µm per pixel); set it with Change µm/px first.")
            return
        if not has_cells:
            self._image_summary()
            return
        SummaryDialog(self)

    def _image_summary(self):
        """Summary PDF for a folder with no cells: picture, wholemount grid and the reconstructed picture."""
        ds, rec = self.ds, self.rec
        base = os.path.basename(os.path.normpath(ds.folder))
        p = filedialog.asksaveasfilename(defaultextension=".pdf", initialdir=ds.folder,
                                         initialfile="summary_%s.pdf" % base, filetypes=[("PDF", "*.pdf")])
        if not p:
            return
        self.set_status("Making the summary PDF...")
        img = load_display_image(ds.folder, 3000)

        def work():
            try:
                FG.write_summary_pdf(p, ds, rec, img, [], "", report=lambda m: self.q.put(("call", lambda m=m: self.set_status(m))))
                self.q.put(("call", lambda: self.set_status("Saved %s" % p)))
            except Exception as e:
                tb = traceback.format_exc()
                self.q.put(("call", lambda e=e, tb=tb: (print(tb), self.error("Could not make the summary PDF:\n%s" % e))))

        threading.Thread(target=work, daemon=True).start()


def app_folder_dir(app):
    """Start folder for picking files for the open retina: the folder above it, else the default folder."""
    return os.path.dirname(app.ds.folder) if getattr(app, "ds", None) is not None else ST.start_dir()


def _mplcol(c):
    import matplotlib.colors as mc
    c = str(c).strip()
    if mc.is_color_like(c):
        return c
    c2 = c.lower().rstrip("0123456789")
    return c2 if mc.is_color_like(c2) else "orange"


class ImportDialog(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("New folder from ImageJ files")
        self.transient(app)
        pad = dict(padx=6, pady=4)
        frm = ttk.Frame(self, padding=10)
        frm.pack(fill="both", expand=True)
        self.out = tk.StringVar()
        self.contour = tk.StringVar()
        self.image = tk.StringVar()
        self.umpx = tk.StringVar()
        self.units = tk.StringVar(value="auto")
        self.down = tk.StringVar(value="1")
        r = 0

        def row(label, var, cmd, hint=""):
            nonlocal r
            ttk.Label(frm, text=label).grid(row=r, column=0, sticky="w", **pad)
            ttk.Entry(frm, textvariable=var, width=52).grid(row=r, column=1, sticky="we", **pad)
            if cmd:
                ttk.Button(frm, text="Choose...", command=cmd).grid(row=r, column=2, **pad)
            r += 1
            if hint:
                ttk.Label(frm, text=hint, foreground="#666", wraplength=470).grid(row=r, column=1, sticky="w", padx=6)
                r += 1

        row("New folder", self.out, self._pick_out, "An empty folder (it will be created) for this retina.")
        row("Contour", self.contour, lambda: self._pick(self.contour, [("ROI or XY file", "*.roi *.zip *.txt *.csv *.xls"), ("All", "*")]),
            "The tissue outline: a .roi file, or the text file from Analyze > Tools > Save XY Coordinates.")
        row("Image (optional)", self.image, lambda: self._pick(self.image, [("Images", "*.png *.jpg *.jpeg *.tif *.tiff"), ("All", "*")]),
            "The flat-mount picture, same size as the image the ROIs were made on. Needed to reconstruct the picture; "
            "cells are optional if you only want the picture.")
        row("µm per pixel", self.umpx, None, "Image > Properties > Pixel width of the ORIGINAL image (e.g. 0.6240).")
        ttk.Label(frm, text="CSV coordinates are in").grid(row=r, column=0, sticky="w", **pad)
        f = ttk.Frame(frm)
        f.grid(row=r, column=1, sticky="w")
        ttk.Radiobutton(f, text="work it out (recommended)", value="auto", variable=self.units).pack(side="left")
        ttk.Radiobutton(f, text="pixels", value="px", variable=self.units).pack(side="left", padx=8)
        ttk.Radiobutton(f, text="micrometres", value="um", variable=self.units).pack(side="left")
        r += 1
        row("Image downscale factor", self.down, None,
            "1 if the image is full size. If you saved a smaller copy (e.g. Image > Scale 0.25), enter 4.")
        ttk.Label(frm, text="Cell files").grid(row=r, column=0, sticky="nw", **pad)
        self.tree = ttk.Treeview(frm, columns=("file", "group", "colour"), show="headings", height=5)
        for c, w in (("file", 300), ("group", 100), ("colour", 70)):
            self.tree.heading(c, text=c.capitalize())
            self.tree.column(c, width=w)
        self.tree.grid(row=r, column=1, sticky="we", **pad)
        bf = ttk.Frame(frm)
        bf.grid(row=r, column=2, sticky="n")
        ttk.Button(bf, text="Add...", command=self._add_cells).pack(fill="x", pady=2)
        ttk.Button(bf, text="Remove", command=lambda: [self.tree.delete(i) for i in self.tree.selection()]).pack(fill="x")
        r += 1
        ttk.Label(frm, text="Results CSV (X, Y columns from Measure > Centroid) or an ROI set (.zip). One file per "
                            "cell type.", foreground="#666", wraplength=470).grid(row=r, column=1, sticky="w", padx=6)
        r += 1
        frm.columnconfigure(1, weight=1)
        b = ttk.Frame(frm)
        b.grid(row=r, column=1, sticky="e", pady=14)
        ttk.Button(b, text="Cancel", command=self.destroy).pack(side="right", padx=4)
        ttk.Button(b, text="Create folder and open it", command=self._create).pack(side="right")

    def _start(self):
        """Where the next file / folder picker opens: the default folder until one field has been filled,
        then the folder of the most recent pick (this dialog only; a new dialog starts at the default again)."""
        d = getattr(self, "last_dir", None)
        return d if d and os.path.isdir(d) else ST.start_dir()

    def _pick(self, var, types):
        p = filedialog.askopenfilename(parent=self, filetypes=types, initialdir=self._start())
        if p:
            var.set(p)
            self.last_dir = os.path.dirname(p)

    def _pick_out(self):
        p = filedialog.askdirectory(parent=self, title="Choose or create the folder for this retina",
                                    initialdir=self._start())
        if p:
            self.out.set(p)
            self.last_dir = p

    def _add_cells(self):
        p = filedialog.askopenfilename(parent=self, filetypes=[("Cells", "*.csv *.txt *.xls *.zip *.roi"), ("All", "*")],
                                       initialdir=self._start())
        if not p:
            return
        self.last_dir = os.path.dirname(p)
        default = os.path.splitext(os.path.basename(p))[0].replace(" ", "_")
        name = simpledialog.askstring("Group name", "Name for this group of cells:", initialvalue=default, parent=self)
        if not name:
            return
        col = COLOURS[len(self.tree.get_children()) % len(COLOURS)]
        self.tree.insert("", "end", values=(p, name, col))

    def _create(self):
        try:
            umpx = float(self.umpx.get())
            down = float(self.down.get() or 1)
        except ValueError:
            messagebox.showerror("RetinaMap", "µm per pixel and downscale factor must be numbers", parent=self)
            return
        out = self.out.get().strip()
        if not out or not self.contour.get().strip():
            messagebox.showerror("RetinaMap", "Choose the new folder and the contour file", parent=self)
            return
        cells = [tuple(self.tree.item(i, "values")) for i in self.tree.get_children()]
        if not cells:
            if not self.image.get().strip():
                messagebox.showerror("RetinaMap", "Add cell files, or choose the image to reconstruct a picture "
                                     "without cells.", parent=self)
                return
            if not messagebox.askyesno("RetinaMap", "No cell files added. Make an image-only folder (the picture "
                                       "is reconstructed, no heatmap)?", parent=self):
                return
        if os.path.exists(os.path.join(out, "outline.csv")):
            if not messagebox.askyesno("RetinaMap", "This folder already has an outline.csv. Replace the outline, "
                                       "cells and scale (and clear the old markup)?", parent=self):
                return
        try:
            res = build_folder(out, self.contour.get().strip(), cells, umpx, self.image.get().strip() or None,
                               coords_in_um=self.units.get(), image_downscale=down, overwrite_markup=True)
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("RetinaMap", "Could not make the folder:\n\n%s" % e, parent=self)
            return
        msg = "Folder made: %d outline points; %s; scale %.4g µm/px." % (
            res["n_outline"], ", ".join("%s %d cells" % g for g in res["groups"]) or "no cells", res["scale"])
        if res["warnings"]:
            msg += "\n\nPlease check:\n- " + "\n- ".join(res["warnings"])
        messagebox.showinfo("RetinaMap", msg, parent=self)
        self.destroy()
        self.app.open_folder(out)


class AddCellsDialog(tk.Toplevel):
    """Add another set of cells (ROI set or Results CSV) to the open folder."""

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("Add cells to this folder")
        self.transient(app)
        pad = dict(padx=6, pady=4)
        frm = ttk.Frame(self, padding=10)
        frm.pack(fill="both", expand=True)
        existing = [g[0] for g in app.ds.groups]
        self.path = tk.StringVar()
        self.name = tk.StringVar()
        self.colour = tk.StringVar(value=[c for c in COLOURS if c not in [g[1] for g in app.ds.groups]][0]
                                   if len(app.ds.groups) < len(COLOURS) else COLOURS[0])
        self.units = tk.StringVar(value="auto")
        self.down = tk.StringVar(value="1")
        ttk.Label(frm, text="Cell file").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(frm, textvariable=self.path, width=48).grid(row=0, column=1, sticky="we", **pad)
        ttk.Button(frm, text="Choose...", command=self._pick).grid(row=0, column=2, **pad)
        ttk.Label(frm, text="ROI set (.zip / .roi) from the ROI Manager, or a Results CSV with X and Y.",
                  foreground="#666", wraplength=420).grid(row=1, column=1, sticky="w", padx=6)
        ttk.Label(frm, text="Group name").grid(row=2, column=0, sticky="w", **pad)
        ttk.Entry(frm, textvariable=self.name, width=20).grid(row=2, column=1, sticky="w", **pad)
        ttk.Label(frm, text="Already in this folder: %s" % (", ".join(existing) or "none"),
                  foreground="#666").grid(row=3, column=1, sticky="w", padx=6)
        ttk.Label(frm, text="Colour").grid(row=4, column=0, sticky="w", **pad)
        ttk.Combobox(frm, values=COLOURS, textvariable=self.colour, width=12).grid(row=4, column=1, sticky="w", **pad)
        ttk.Label(frm, text="CSV coordinates are in").grid(row=5, column=0, sticky="w", **pad)
        f = ttk.Frame(frm)
        f.grid(row=5, column=1, sticky="w")
        for t, v in (("work it out", "auto"), ("pixels", "px"), ("micrometres", "um")):
            ttk.Radiobutton(f, text=t, value=v, variable=self.units).pack(side="left", padx=(0, 8))
        ttk.Label(frm, text="Image downscale factor").grid(row=6, column=0, sticky="w", **pad)
        ttk.Entry(frm, textvariable=self.down, width=6).grid(row=6, column=1, sticky="w", **pad)
        ttk.Label(frm, text="The same factor you used when making the folder (1 if the image is full size).",
                  foreground="#666", wraplength=420).grid(row=7, column=1, sticky="w", padx=6)
        b = ttk.Frame(frm)
        b.grid(row=8, column=1, sticky="e", pady=12)
        ttk.Button(b, text="Cancel", command=self.destroy).pack(side="right", padx=4)
        ttk.Button(b, text="Add cells", command=self._add).pack(side="right")

    def _pick(self):
        p = filedialog.askopenfilename(parent=self, filetypes=[("Cells", "*.zip *.roi *.csv *.txt *.xls"), ("All", "*")],
                                       initialdir=app_folder_dir(self.app))
        if p:
            self.path.set(p)
            if not self.name.get().strip():
                self.name.set(os.path.splitext(os.path.basename(p))[0].replace(" ", "_"))

    def _add(self):
        p = self.path.get().strip()
        if not p or not os.path.exists(p):
            messagebox.showerror("RetinaMap", "Choose the cell file", parent=self)
            return
        try:
            down = float(self.down.get() or 1)
        except ValueError:
            messagebox.showerror("RetinaMap", "The downscale factor must be a number", parent=self)
            return
        name = self.name.get().strip()
        replace = False
        if name in [g[0] for g in self.app.ds.groups]:
            if not messagebox.askyesno("RetinaMap", "There is already a group called %s. Replace its cells?" % name,
                                       parent=self):
                return
            replace = True
        folder = self.app.ds.folder
        try:
            res = add_cell_group(folder, p, name, self.colour.get().strip(), self.units.get(), down, replace)
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("RetinaMap", "Could not add the cells:\n\n%s" % e, parent=self)
            return
        msg = "Added %d %s cells (%d inside the outline)." % (res["n"], res["name"], res["n_inside"])
        if res["warnings"]:
            msg += "\n\nPlease check:\n- " + "\n- ".join(res["warnings"])
        self.destroy()
        self.app._after_folder_edit(folder, res["removed"], msg)


class EyeDialog(tk.Toplevel):
    """Caliper measurements for this retina's eye; saved in eye.json and as a row in the lab tally CSV."""

    LABELS = [("animal_id", "Animal ID"), ("strain", "Strain"), ("sex", "Sex"), ("age", "Age (e.g. P14, 12 wk)"),
              ("fixed", "Eye state when measured"), ("measured_when", "Date measured"),
              ("diam_dv_mm", "Equatorial diameter, dorsal-ventral (mm)"),
              ("diam_nt_mm", "Equatorial diameter, nasal-temporal (mm)"),
              ("axial_mm", "Axial length, cornea to back (mm, optional)"),
              ("complete", "Retina complete (no periphery lost)?"), ("notes", "Notes")]
    CHOICES = {"sex": ["", "F", "M"], "fixed": ["fixed (PFA)", "fresh (unfixed)"],
               "complete": ["", "yes", "no", "unsure"]}

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        ds = app.ds
        self.title("Eye measurements: %s" % os.path.basename(os.path.normpath(ds.folder)))
        self.transient(app)
        frm = ttk.Frame(self, padding=10)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, text="Measure the eye with calipers before dissecting it, the same way every time. "
                            "Mark the retina complete only if no periphery was lost: complete retinas set the "
                            "lab correction factor that turns caliper size into retinal size.",
                  wraplength=520, foreground="#555").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        e = EM.load_eye(ds.folder)
        if not e.get("measured_when"):
            import datetime
            e["measured_when"] = datetime.date.today().isoformat()
        self.vars = {}
        for i, (k, lab) in enumerate(self.LABELS, start=1):
            ttk.Label(frm, text=lab).grid(row=i, column=0, sticky="w", pady=2)
            v = tk.StringVar(value=str(e.get(k, "") or ""))
            if k in self.CHOICES:
                w = ttk.Combobox(frm, textvariable=v, values=self.CHOICES[k], width=28)
                if k == "fixed" and not v.get():
                    v.set(self.CHOICES[k][0])
            else:
                w = ttk.Entry(frm, textvariable=v, width=31)
            w.grid(row=i, column=1, sticky="we", pady=2)
            v.trace_add("write", lambda *a: self._update())
            self.vars[k] = v
        n = len(self.LABELS) + 1
        ttk.Label(frm, text="Eye: %s (from Mark up)" % (ds.ol.side or "?"), foreground="#555").grid(
            row=n, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.info = ttk.Label(frm, text="", wraplength=520, justify="left", font=("TkFixedFont", 9))
        self.info.grid(row=n + 1, column=0, columnspan=2, sticky="w", pady=6)
        self.tally_lbl = ttk.Label(frm, text="", wraplength=520, foreground="#555")
        self.tally_lbl.grid(row=n + 2, column=0, columnspan=2, sticky="w")
        b = ttk.Frame(frm)
        b.grid(row=n + 3, column=0, columnspan=2, sticky="we", pady=(8, 0))
        ttk.Button(b, text="Choose tally file...", command=self._choose).pack(side="left")
        ttk.Button(b, text="Lab summary", command=self._summary).pack(side="left", padx=6)
        ttk.Button(b, text="Close", command=self.destroy).pack(side="right")
        ttk.Button(b, text="Save", command=self._save).pack(side="right", padx=6)
        frm.columnconfigure(1, weight=1)
        self._update()

    def _values(self):
        return {k: v.get().strip() for k, v in self.vars.items()}

    def _update(self):
        ds, e = self.app.ds, self._values()
        L = []
        m = EM.mean_equatorial(e)
        L.append("Mean equatorial diameter: %s" % ("%.3f mm (caliper radius %.3f mm)" % (m, m / 2) if m else "-"))
        try:
            r = EM.row_for(ds, e)
            if r["flat_radius_mm"]:
                L.append("Flat-mount area %s mm² at rim %s° -> retinal radius %s mm"
                         % (r["flat_area_mm2"], r["rim_deg"], r["flat_radius_mm"]))
            if r["ratio"]:
                L.append("This eye's ratio (retinal / caliper radius): %s%s" % (
                    r["ratio"], "" if EM._is_yes(e.get("complete")) else "  (counts towards the lab factor only "
                                                                          "if complete)"))
        except Exception:
            pass
        try:
            x = EM.expected_radius(e, ds.folder)
            if x:
                L.append("Lab factor %.3f ± %.3f (n=%d, %s)\n -> expected retinal radius %.3f mm, used by Rim check"
                         % (x["factor"], x["sd"], x["n"], x["scope"], x["R"]))
            elif m:
                L.append("No complete retinas in the tally yet (other than this one), so no lab factor.")
        except Exception:
            pass
        self.info.config(text="\n".join(L))
        t = EM.tally_path()
        self.tally_lbl.config(text="Tally: %s" % t if t else "Tally: none chosen (only eye.json in the folder "
                                                              "will be saved). Use Choose tally file.")

    def _choose(self):
        if self.app.choose_tally(parent=self):
            self._update()

    def _save(self):
        e = self._values()
        for k in ("diam_dv_mm", "diam_nt_mm", "axial_mm"):
            if e[k] and not EM._f(e[k]):
                messagebox.showerror("RetinaMap", "Enter the %s as a number in mm." % dict(self.LABELS)[k].lower(),
                                     parent=self)
                return
        if EM.mean_equatorial(e) and not (1.5 <= EM.mean_equatorial(e) <= 6):
            if not messagebox.askyesno("RetinaMap", "A mean diameter of %.2f mm is unusual for a mouse eye (about "
                                       "3.3 mm in adults). Save anyway?" % EM.mean_equatorial(e), parent=self):
                return
        row, tally, err = EM.save_eye(self.app.ds, e)
        self._update()
        if err:
            messagebox.showwarning("RetinaMap", err, parent=self)
        else:
            self.app.set_status("Eye measurements saved in eye.json and the tally (%s)" % tally)
            messagebox.showinfo("RetinaMap", "Saved in eye.json and the tally:\n%s" % tally, parent=self)

    def _summary(self):
        t = EM.tally_path()
        w = tk.Toplevel(self)
        w.title("Lab eye measurements")
        txt = tk.Text(w, width=90, height=20, font=("TkFixedFont", 9))
        txt.pack(fill="both", expand=True)
        txt.insert("end", "Tally: %s\n\n" % (t or "none chosen"))
        txt.insert("end", EM.tally_summary())
        txt.insert("end", "\n\nfactor = retinal radius from the flat-mount / caliper radius (complete retinas only)."
                          "\nExpected retinal radius for a new eye = caliper radius x factor.")
        txt.config(state="disabled")


class RimCheckDialog(tk.Toplevel):
    """Estimate how much peripheral retina is missing, from the eye size (published or your own)."""

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("Rim check")
        self.transient(app)
        self.geometry("1100x720")
        import json
        self.cfg_path = os.path.join(app.ds.folder, "rimcheck.json")
        cfg = {}
        try:
            with open(self.cfg_path) as fh:
                cfg = json.load(fh)
        except Exception:
            pass
        left = ttk.Frame(self, padding=10, width=470)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        ttk.Label(left, text="Is peripheral retina missing?", font=("TkDefaultFont", 11, "bold")).pack(anchor="w")
        ttk.Label(left, text="The reconstruction fits the eye's size to the tissue, so it cannot see missing "
                             "periphery by itself. Give it the eye's size and it estimates the rim angle the "
                             "tissue reaches and, with the optic disc marked, which petals are short.",
                  wraplength=410, foreground="#555").pack(anchor="w", pady=(2, 8))
        self.src = tk.StringVar(value=cfg.get("source", "published"))
        ttk.Radiobutton(left, text="Published average: complete retina %.2f ± %.2f mm²"
                        % (RC.PUBLISHED_AREA_MM2, RC.PUBLISHED_AREA_SD), value="published",
                        variable=self.src).pack(anchor="w")
        ttk.Label(left, text="   " + RC.PUBLISHED_REF, wraplength=400, foreground="#777").pack(anchor="w")
        f = ttk.Frame(left)
        f.pack(fill="x", pady=2)
        ttk.Radiobutton(f, text="Your complete-retina area (mm²)", value="area", variable=self.src).pack(side="left")
        self.area = tk.StringVar(value=str(cfg.get("area_mm2") or ""))
        ttk.Entry(f, textvariable=self.area, width=8).pack(side="right")
        f = ttk.Frame(left)
        f.pack(fill="x", pady=2)
        ttk.Radiobutton(f, text="Your retina radius (mm, half the inner eye diameter)", value="radius",
                        variable=self.src).pack(side="left")
        self.radius = tk.StringVar(value=str(cfg.get("radius_mm") or ""))
        ttk.Entry(f, textvariable=self.radius, width=8).pack(side="right")
        f = ttk.Frame(left)
        f.pack(fill="x", pady=2)
        self.eye = EM.load_eye(app.ds.folder)
        ttk.Radiobutton(f, text="Measured eye: calipers × lab factor", value="measured",
                        variable=self.src).pack(side="left")
        self.factor = tk.StringVar(value=str(cfg.get("factor") or ""))
        ttk.Entry(f, textvariable=self.factor, width=8).pack(side="right")
        ttk.Label(f, text="factor").pack(side="right", padx=3)
        self.eye_lbl = ttk.Label(left, text="", wraplength=400, foreground="#777")
        self.eye_lbl.pack(anchor="w")
        self._eye_text()
        f = ttk.Frame(left)
        f.pack(fill="x", pady=(8, 2))
        ttk.Label(f, text="Whole eye's rim angle from the pole (°)").pack(side="left")
        self.rimfull = tk.StringVar(value=str(cfg.get("rim_full", app.ds.rim_full or RC.DEFAULT_RIM_FULL)))
        ttk.Entry(f, textvariable=self.rimfull, width=8).pack(side="right")
        ttk.Button(left, text="Check", command=self._run).pack(fill="x", pady=8)
        self.use_btn = ttk.Button(left, text="Use the estimated rim angle and reconstruct", command=self._use,
                                  state="disabled")
        self.use_btn.pack(side="bottom", fill="x", pady=(6, 0))
        self.txt = tk.Text(left, height=10, wrap="word", font=("TkFixedFont", 9))
        self.txt.pack(fill="both", expand=True)
        self.fig = Figure(figsize=(6, 6))
        self.can = FigureCanvasTkAgg(self.fig, master=self)
        self.can.get_tk_widget().pack(side="left", fill="both", expand=True)
        self.res = None
        self._run()

    def _run(self):
        import json
        app = self.app
        try:
            rim_full = float(self.rimfull.get())
            src = self.src.get()
            area = float(self.area.get()) if src == "area" else None
            radius = float(self.radius.get()) if src == "radius" else None
            factor = float(self.factor.get()) if (src == "measured" and self.factor.get().strip()) else None
        except ValueError:
            messagebox.showerror("RetinaMap", "Enter numbers for the eye size and rim angle.", parent=self)
            return
        rng = note = None
        if src == "measured":
            x = EM.expected_radius(self.eye, app.ds.folder, factor)
            if not x:
                messagebox.showerror("RetinaMap", "Measured eye needs this eye's diameters (Eye measurements) and "
                                     "a lab factor: at least one other complete retina in the tally, or type a "
                                     "factor.", parent=self)
                return
            radius, rng, note = x["R"], (x["range"] if x["sd"] > 0 else None), x["note"]
        try:
            res = RC.rim_check(app.rec, app.ds.od, src, area, radius, rim_full, radius_range=rng, note=note)
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror("RetinaMap", "Rim check failed:\n%s" % e, parent=self)
            return
        self.res = res
        self.txt.delete("1.0", "end")
        self.txt.insert("end", RC.report_text(res))
        self.use_btn.config(state="normal" if (res["missing_deg"] > 0.5 and not res["larger_than_expected"]
                                               and res["rim_est"] >= 60) else "disabled")
        try:
            with open(self.cfg_path, "w") as fh:
                json.dump(dict(source=src, area_mm2=area, radius_mm=(None if src == "measured" else radius),
                               factor=factor, rim_full=rim_full), fh)
        except Exception:
            pass
        self._draw()

    def _eye_text(self):
        e = self.eye
        m = EM.mean_equatorial(e)
        if not m:
            t = "   No caliper measurements for this eye yet (Eye measurements button)."
        else:
            try:
                x = EM.expected_radius(e, self.app.ds.folder)
            except Exception:
                x = None
            t = ("   Mean equatorial diameter %.2f mm; " % m + (
                "lab factor %.3f ± %.3f (n=%d, %s) gives radius %.3f mm. Leave factor blank to use it."
                % (x["factor"], x["sd"], x["n"], x["scope"], x["R"]) if x else
                "no complete retinas in the tally yet, so type a factor."))
        self.eye_lbl.config(text=t)

    def _draw(self):
        fig = self.fig
        fig.clear()
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.92])
        ax.set_aspect("equal")
        ax.axis("off")
        rec, res = self.app.rec, self.res
        O, cut = D.flat_outline_um(rec)
        O = O / 1000.0
        ax.plot(np.r_[O[:, 0], O[:1, 0]], np.r_[O[:, 1], O[:1, 1]], color="#bbb", lw=1)
        D.mirror_axes(ax, self.app.ds.ol)
        for p in res["petals"]:
            q = O[p["idx"]]
            col = "#d62728" if p["short"] else "#2ca02c"
            ax.plot(q[:, 0], q[:, 1], color=col, lw=3)
            m = q[len(q) // 2]
            ax.text(m[0], m[1], " %.0f µm\n %.0f%%" % (p["median_um"], p["pct_expected"]), color=col, fontsize=9,
                    fontweight="bold")
        od = self.app.ds.od
        if od is not None and len(od):
            c = np.mean(od, axis=0) * rec.scale / 1000.0
            ax.plot(c[0], c[1], "o", mfc="none", mec="#e000e0", ms=12, mew=2)
            ax.text(c[0], c[1], "  OD", color="#e000e0", fontweight="bold")
        fig.text(0.5, 0.98, "Retinal margin: green = complete, red = looks trimmed (distance from the optic disc)"
                 if res["petals"] else "Mark the optic disc to check each petal", ha="center", va="top", fontsize=10)
        self.can.draw_idle()

    def _use(self):
        app, res = self.app, self.res
        new = round(res["rim_est"] * 2) / 2
        warn = ""
        if res["fraction"] < 0.75:
            warn = ("\n\nCaution: the tissue is only %.0f%% of the expected complete retina. Unless you know a lot "
                    "of periphery is missing, the eye is more likely just smaller than this eye size (e.g. a young "
                    "animal or another strain). Use a size measured on this eye." % (100 * res["fraction"]))
        if not messagebox.askyesno("RetinaMap", "Set the rim angle to %.1f° (what the tissue reaches) and the full "
                                   "eye rim angle to %g° (used for the visual field), save the markup and "
                                   "reconstruct again?%s" % (new, res["rim_full"], warn), parent=self):
            return
        app.phi0_var.set(new)
        app.rimfull_var.set("%g" % res["rim_full"])
        app._markup_changed()
        app.save_markup()
        self.destroy()
        app.nb.select(app.tab_rec)
        app.reconstruct()


class SummaryDialog(tk.Toplevel):
    """Choose what goes into the summary PDF."""

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("Summary PDF")
        self.transient(app)
        frm = ttk.Frame(self, padding=10)
        frm.pack(fill="both", expand=True)
        rec = app.rec
        names = [g["name"] for g in rec.groups]
        ttk.Label(frm, text="Pages: 1 overview with all six panels, then one page each for\n"
                            "1 image + contour, 2 image + cells, 3 Retistruct wholemount with grid,\n"
                            "4 Retistruct circle with grid, 5 wholemount heatmap, 6 circle heatmap.",
                  foreground="#555", justify="left").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        ttk.Label(frm, text="Cells to show on the image (panel 2)").grid(row=1, column=0, sticky="nw")
        cf = ttk.Frame(frm)
        cf.grid(row=1, column=1, sticky="w")
        self.show = {}
        for n in names:
            self.show[n] = tk.BooleanVar(value=True)
            ttk.Checkbutton(cf, text=n, variable=self.show[n]).pack(anchor="w")
        ttk.Label(frm, text="Heatmap cell group").grid(row=2, column=0, sticky="w", pady=6)
        cur = app.hv["group"].get()
        self.group = tk.StringVar(value=cur if cur in names else (names[0] if names else ""))
        ttk.Combobox(frm, values=names, textvariable=self.group, state="readonly", width=14).grid(row=2, column=1,
                                                                                               sticky="w")
        ttk.Label(frm, text="Circle heatmap method").grid(row=3, column=0, sticky="w", pady=6)
        m = app.hv["method"].get()
        self.method = tk.StringVar(value="sphere" if m == "sphere" else "strain")
        mf = ttk.Frame(frm)
        mf.grid(row=3, column=1, sticky="w")
        ttk.Radiobutton(mf, text="Strain-corrected", value="strain", variable=self.method).pack(side="left")
        ttk.Radiobutton(mf, text="Uncorrected", value="sphere", variable=self.method).pack(side="left", padx=6)
        self.underlay = tk.BooleanVar(value=True)
        ttk.Checkbutton(frm, text="Show the flat-mount image under the wholemount heatmap",
                        variable=self.underlay).grid(row=4, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Label(frm, text="Smoothing, rim exclusion and colours are taken from the Heatmap tab.",
                  foreground="#555").grid(row=5, column=0, columnspan=2, sticky="w")
        b = ttk.Frame(frm)
        b.grid(row=6, column=0, columnspan=2, sticky="e", pady=12)
        ttk.Button(b, text="Cancel", command=self.destroy).pack(side="right", padx=4)
        ttk.Button(b, text="Save summary PDF...", command=self._go).pack(side="right")

    def _go(self):
        app = self.app
        ds, rec = app.ds, app.rec
        base = os.path.basename(os.path.normpath(ds.folder))
        p = filedialog.asksaveasfilename(parent=self, defaultextension=".pdf", initialdir=ds.folder,
                                         initialfile="summary_%s.pdf" % base, filetypes=[("PDF", "*.pdf")])
        if not p:
            return
        V = app.hv
        try:
            bw, rim, grid = float(V["bw"].get()), float(V["rim"].get()), int(V["grid"].get())
        except (ValueError, tk.TclError):
            bw, rim, grid = 300.0, 75.0, 160
        opts = app._opts()
        opts.pop("title", None)
        roi = [n for n, v in self.show.items() if v.get()]
        group, method, under = self.group.get(), self.method.get(), self.underlay.get()
        dup = bool(V["dorsal_up"].get())
        self.destroy()
        app.set_status("Making the summary PDF...")
        img = load_display_image(ds.folder, 2000)

        def work():
            try:
                FG.write_summary_pdf(p, ds, rec, img, roi, group, opts, bw, rim, grid, method, dup, under,
                                     report=lambda m: app.q.put(("call", lambda m=m: app.set_status(m))))
                app.q.put(("call", lambda: app.set_status("Saved %s" % p)))
            except Exception as e:
                tb = traceback.format_exc()
                app.q.put(("call", lambda e=e, tb=tb: (print(tb), app.error("Could not make the summary PDF:\n%s" % e))))

        threading.Thread(target=work, daemon=True).start()


def run(folder=None):
    app = App()
    if folder and os.path.isdir(folder):
        app.after(200, lambda: app.open_folder(folder))
    app.mainloop()


if __name__ == "__main__":
    run()
