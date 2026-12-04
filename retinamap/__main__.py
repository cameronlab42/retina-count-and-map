"""
RetinaMap command line.

  python -m retinamap                      open the app (same as: python -m retinamap gui)
  python -m retinamap reconstruct FOLDER   reconstruct a folder that has been marked up
  python -m retinamap heatmap FOLDER [--method strain|sphere|flat] [--bw 300] [--rim 75] [--out file.png]
  python -m retinamap picture FOLDER [--size 4000] [--background white] [--out file.png]
                                           save the picture warped onto the reconstructed retina
  python -m retinamap visual FOLDER [--projection ortho|sinus] [--aim axis|od] [--show both|dots|heat]
                     [--axis 64,22] [--od 60,35] [--binocular] [--out file.png]   visual-field plot (Sterratt 2013 Fig. 6)
  python -m retinamap tiling FOLDER --groups DRD1,notDRD1 [--view sphere|flat] [--field 300] [--random 99]
                     [--together] [--out DIR]   Voronoi / NNRI / VDRI / DRP / dendritic coverage
  python -m retinamap import OUT_FOLDER --contour contour.roi --cells cells.csv:Cells:red [--cells ...]
                     --um-per-px 0.62 [--image flatmount.png]
                     (leave out --cells and give --image for an image-only folder) [--units auto|px|um] [--downscale 1]
"""
import argparse
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="retinamap", description="Retina reconstruction and density heatmaps")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("gui")
    p.add_argument("folder", nargs="?", default=None)
    p = sub.add_parser("reconstruct")
    p.add_argument("folder")
    p = sub.add_parser("heatmap")
    p.add_argument("folder")
    p.add_argument("--method", default="strain", choices=["strain", "sphere", "flat"])
    p.add_argument("--group", type=int, default=0)
    p.add_argument("--bw", type=float, default=300)
    p.add_argument("--rim", type=float, default=75)
    p.add_argument("--grid", type=int, default=160)
    p.add_argument("--lut", default="inferno")
    p.add_argument("--out", default=None)
    p = sub.add_parser("picture")
    p.add_argument("folder")
    p.add_argument("--size", type=int, default=None, help="output width/height in px (default: image resolution)")
    p.add_argument("--background", default=None, help="colour outside the retina (default transparent)")
    p.add_argument("--out", default=None)
    p = sub.add_parser("visual")
    p.add_argument("folder")
    p.add_argument("--projection", default="ortho", choices=["ortho", "sinus"])
    p.add_argument("--aim", default="axis", choices=["axis", "od"])
    p.add_argument("--show", default="both", choices=["both", "dots", "heat"])
    p.add_argument("--axis", default="64,22", help="optic axis azimuth,elevation (deg)")
    p.add_argument("--od", default="60,35", help="optic disc azimuth,elevation (deg)")
    p.add_argument("--group", type=int, default=0)
    p.add_argument("--bw", type=float, default=300)
    p.add_argument("--rim", type=float, default=75)
    p.add_argument("--binocular", action="store_true", help="shade the binocular zone")
    p.add_argument("--out", default=None)
    p = sub.add_parser("tiling")
    p.add_argument("folder")
    p.add_argument("--groups", default=None, help="comma-separated group names (default: all)")
    p.add_argument("--view", default="sphere", choices=["sphere", "flat"])
    p.add_argument("--field", type=float, default=300.0, help="dendritic field diameter (um)")
    p.add_argument("--random", type=int, default=99)
    p.add_argument("--together", action="store_true", help="also analyse the groups pooled")
    p.add_argument("--out", default=None)
    p = sub.add_parser("import")
    p.add_argument("out")
    p.add_argument("--contour", required=True)
    p.add_argument("--cells", action="append", default=[], help="file[:group name[:colour]]")
    p.add_argument("--um-per-px", type=float, required=True)
    p.add_argument("--image", default=None)
    p.add_argument("--units", default="auto", choices=["auto", "px", "um"],
                   help="units of CSV/text coordinates (ROI files are always pixels)")
    p.add_argument("--downscale", type=float, default=1.0)
    a = ap.parse_args(argv)

    if a.cmd in (None, "gui"):
        from .gui import run
        run(getattr(a, "folder", None))
        return
    if a.cmd == "reconstruct":
        from .folder import run_reconstruction
        ds, r, saved = run_reconstruction(a.folder)
        print("Saved reconstruction.npz and cells_spherical.csv in", a.folder)
        return
    if a.cmd == "heatmap":
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from .folder import SavedReconstruction
        from . import density as D
        rec = SavedReconstruction.load(os.path.join(a.folder, "reconstruction.npz"), a.folder)
        if a.method == "strain":
            dm = D.strain_corrected_map(rec, a.group, a.bw, a.grid, a.rim)
        elif a.method == "sphere":
            dm = D.sphere_map(rec, a.group, a.bw, a.grid, a.rim)
        else:
            dm = D.flat_density_map(rec, a.group, a.bw, a.grid, a.rim)
        fig = plt.figure(figsize=(8, 6.7))
        D.draw_map(fig, dm, rec, dict(lut=a.lut))
        out = a.out or os.path.join(a.folder, "density_heatmap_%s.png" % a.method)
        fig.savefig(out, dpi=200)
        st = D.density_stats(dm)
        print("Cells used: %d of %d; area %.2f mm2; mean %.0f cells/mm2; min %.0f median %.0f max %.0f"
              % (dm["n_in"], dm["n_total"], dm["area_mm2"], st["mean"], st["min"], st["median"], st["max"]))
        print("Saved", out)
        return
    if a.cmd == "visual":
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.figure import Figure
        from .folder import SavedReconstruction, Dataset
        from . import density as D, visual as VIS
        rec = SavedReconstruction.load(os.path.join(a.folder, "reconstruction.npz"), a.folder)
        ds = Dataset(a.folder, report=lambda m: None)
        od = VIS.od_retina(rec, ds.od) if ds.od is not None else None
        if ds.rim_full:
            import math
            rec.phi0_full = math.radians(ds.rim_full - 90)
        ax_az, ax_el = [float(v) for v in a.axis.split(",")]
        od_az, od_el = [float(v) for v in a.od.split(",")]
        o = dict(projection=a.projection, aim=a.aim, show=a.show, axis_az=ax_az, axis_el=ax_el,
                 od_az=od_az, od_el=od_el, binocular=a.binocular)
        dm = D.strain_corrected_map(rec, a.group, a.bw, 160, a.rim) if a.show != "dots" else None
        fig = Figure(figsize=(9, 6.5))
        VIS.draw_visual(fig, rec, o, a.group, dm, od=od)
        out = a.out or os.path.join(a.folder, "visual_field_%s_%s.png" % (a.projection, a.aim))
        fig.savefig(out, dpi=300)
        print("Saved", out)
        return
    if a.cmd == "tiling":
        import matplotlib
        matplotlib.use("Agg")
        from .folder import SavedReconstruction
        from . import tiling as TL
        rec = SavedReconstruction.load(os.path.join(a.folder, "reconstruction.npz"), a.folder)
        names = [g["name"] for g in rec.groups]
        want = [n.strip() for n in a.groups.split(",")] if a.groups else names
        bad = [n for n in want if n not in names]
        if bad:
            sys.exit("Unknown group(s) %s; the folder has %s" % (", ".join(bad), ", ".join(names)))
        res = TL.analyse(rec, [rec.groups[names.index(n)] for n in want], view=a.view, field_um=a.field,
                         n_random=a.random, combined=a.together, progress=print)
        out = TL.save_all(res, a.out or os.path.join(a.folder, "Tiling"))
        print("\n".join(TL.summary_lines(res)))
        print("Saved %d files in %s" % (len(out), os.path.dirname(out[0])))
        return
    if a.cmd == "picture":
        from .folder import SavedReconstruction
        from . import figures as FG
        rec = SavedReconstruction.load(os.path.join(a.folder, "reconstruction.npz"), a.folder)
        img = FG.load_full_image(a.folder)
        if img is None:
            sys.exit("No image.png in %s" % a.folder)
        out = a.out or os.path.join(a.folder, "reconstructed_picture.png")
        n = FG.save_warped_image(out, rec, img, a.size, a.background)
        print("Saved %s (%d x %d px)" % (out, n, n))
        return
    if a.cmd == "import":
        if not a.cells and not a.image:
            sys.exit("Give --cells, or --image for an image-only folder")
        from .imagej_import import build_folder, COLOURS
        cells = []
        for k, spec in enumerate(a.cells):
            parts = spec.split(":")
            # allow Windows drive letters (C:\...)
            if len(parts) > 1 and len(parts[0]) == 1:
                parts = [parts[0] + ":" + parts[1]] + parts[2:]
            path = parts[0]
            name = parts[1] if len(parts) > 1 else os.path.splitext(os.path.basename(path))[0]
            col = parts[2] if len(parts) > 2 else COLOURS[k % len(COLOURS)]
            cells.append((path, name, col))
        res = build_folder(a.out, a.contour, cells, a.um_per_px, a.image, a.units, a.downscale)
        print(res)
        return


if __name__ == "__main__":
    main()
