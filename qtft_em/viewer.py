"""napari viewer of a FIB-SEM volume in 2D: raw EM or segmentation, switched with one key or a button.

    viewer, controls = open_viewer(raw, {"cages": cage_labels, "agglomerates": agglomerate_labels})

Press `t` (or the button "raw / segmentation") to switch between the raw image and the segmentation; `o` shows
both (segmentation at 50 % over the raw image). `s` cycles through the segmentations (cages / agglomerates).
The z slider moves through the volume; `ndisplay=3` opens it in 3D. Needs the extra `[viewer]` (napari) and a
display (WSLg on Windows); in a notebook run `%gui qt` first.
"""

from __future__ import annotations

VIEWS = ("raw", "segmentation")


def show_only(viewer, raw_name: str, seg_names, what: str, active_seg: str | None = None) -> str:
    """Make the layers visible for `what`: "raw", "segmentation" (the active one) or "overlay". Returns what."""
    seg_names = list(seg_names)
    active = active_seg or next((n for n in seg_names if viewer.layers[n].visible), seg_names[0])
    viewer.layers[raw_name].visible = what in ("raw", "overlay")
    for n in seg_names:
        viewer.layers[n].visible = what in ("segmentation", "overlay") and n == active
        viewer.layers[n].opacity = 0.5 if what == "overlay" else 1.0
    return what


def open_viewer(raw, segmentations: dict, voxel_nm=(4.0, 4.0, 4.0), title: str = "FIB-SEM", show: bool = True,
                contrast=None, start: str = "raw"):
    """napari viewer with the raw image and one labels layer per segmentation. Returns (viewer, controls):
    controls = {"toggle", "overlay", "next_segmentation": functions, "state": current view and segmentation}."""
    import napari
    from qtpy.QtWidgets import QPushButton

    v = napari.Viewer(title=title, show=show)
    kw = {"contrast_limits": list(contrast)} if contrast is not None else {}
    v.add_image(raw, name="raw", colormap="gray", scale=voxel_nm, **kw)
    seg_names = []
    for name, lab in segmentations.items():
        v.add_labels(lab, name=name, scale=voxel_nm)
        seg_names.append(name)
    state = {"view": start, "seg": seg_names[0]}
    v.dims.ndisplay = 2
    show_only(v, "raw", seg_names, start, state["seg"])

    def toggle(viewer=v):
        state["view"] = "segmentation" if state["view"] != "segmentation" else "raw"
        show_only(viewer, "raw", seg_names, state["view"], state["seg"])

    def overlay(viewer=v):
        state["view"] = "overlay"
        show_only(viewer, "raw", seg_names, "overlay", state["seg"])

    def next_seg(viewer=v):
        state["seg"] = seg_names[(seg_names.index(state["seg"]) + 1) % len(seg_names)]
        if state["view"] == "raw":
            state["view"] = "segmentation"
        show_only(viewer, "raw", seg_names, state["view"], state["seg"])

    v.bind_key("t", toggle, overwrite=True)
    v.bind_key("o", overlay, overwrite=True)
    v.bind_key("s", next_seg, overwrite=True)
    button = QPushButton("raw / segmentation (t)")
    button.clicked.connect(lambda: toggle())
    v.window.add_dock_widget(button, area="left", name="view")
    return v, {"toggle": toggle, "overlay": overlay, "next_segmentation": next_seg, "state": state}
