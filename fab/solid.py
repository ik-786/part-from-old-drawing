"""The part in the CAD kernel (Open CASCADE): the solid, points in it, and its views with hidden lines."""

from __future__ import annotations

import math

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepLib import BRepLib
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.GC import GC_MakeArcOfCircle
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopAbs import TopAbs_EDGE, TopAbs_IN
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from part import Part, Round, across

E = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]


def _prism(axis: int, corners: list, arc, lo: float, hi: float):
    """A prism along an axis over a corner, with a hollow arc or a straight line opposite the corner."""
    a, b = across(axis)

    def p(q):
        v = [0.0, 0.0, 0.0]
        v[a], v[b], v[axis] = q[0], q[1], lo
        return gp_Pnt(*v)

    c, s, e = corners
    w = BRepBuilderAPI_MakeWire()
    w.Add(BRepBuilderAPI_MakeEdge(p(c), p(s)).Edge())
    if arc is None:
        w.Add(BRepBuilderAPI_MakeEdge(p(s), p(e)).Edge())
    else:
        w.Add(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(p(s), p(arc), p(e)).Value()).Edge())
    w.Add(BRepBuilderAPI_MakeEdge(p(e), p(c)).Edge())
    d = [0.0, 0.0, 0.0]
    d[axis] = hi - lo
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(w.Wire()).Face(), gp_Vec(*d)).Shape()


def solid(part: Part):
    shape = None
    for b in part.boxes:
        s = BRepPrimAPI_MakeBox(gp_Pnt(*b.lo), gp_Pnt(*b.hi)).Shape()
        shape = s if shape is None else (BRepAlgoAPI_Fuse if b.add else BRepAlgoAPI_Cut)(shape, s).Shape()
    planes = part.cells()[0]
    for t in [*part.rounds, *part.slopes]:
        quadrant, convex, layers = part.bend(t.axis, t.at)
        sa, sb = (1 if quadrant in (0, 2) else -1), (1 if quadrant in (0, 1) else -1)
        (x, y), legs = t.at, (t.r, t.r) if isinstance(t, Round) else t.legs
        corners = [(x, y), (x - sa * legs[0], y), (x, y - sb * legs[1])]
        h = legs[0] * (1 - math.sqrt(0.5))
        arc = (x - sa * h, y - sb * h) if isinstance(t, Round) else None
        for k in layers:
            s = _prism(t.axis, corners, arc, planes[t.axis][k], planes[t.axis][k + 1])
            shape = (BRepAlgoAPI_Cut if convex else BRepAlgoAPI_Fuse)(shape, s).Shape()
    for c in sorted(part.cyls, key=lambda c: not c.boss):
        a, b = across(c.axis)
        o = [0.0, 0.0, 0.0]
        o[a], o[b], o[c.axis] = c.at[0], c.at[1], c.lo
        s = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*o), gp_Dir(*E[c.axis])), c.r, c.hi - c.lo).Shape()
        shape = (BRepAlgoAPI_Fuse if c.boss else BRepAlgoAPI_Cut)(shape, s).Shape()
    u = ShapeUpgrade_UnifySameDomain(shape, True, True, True)
    u.Build()
    s = u.Shape()
    BRepLib.EncodeRegularity_s(s, 1e-4)  # so that the kernel knows which edges are smooth
    return s


def volume(shape) -> float:
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    return g.Mass()


def inside(shape, pts: np.ndarray) -> np.ndarray:
    c = BRepClass3d_SolidClassifier(shape)
    r = []
    for p in pts:
        c.Perform(gp_Pnt(*map(float, p)), 1e-7)
        r.append(c.State() == TopAbs_IN)
    return np.array(r)


# ---- views. Every view has a direction to the eye and a direction that points right on the paper.
VIEWS = {
    "front": ((0, 0, 1), (1, 0, 0)),
    "top": ((0, 1, 0), (1, 0, 0)),
    "bottom": ((0, -1, 0), (1, 0, 0)),
    "right": ((1, 0, 0), (0, 0, -1)),
    "left": ((-1, 0, 0), (0, 0, 1)),
}


def lines(shape, view: str) -> list:
    """What the kernel draws: ('visible' or 'hidden' or 'smooth', points along the edge) in the coordinates of the paper."""
    eye, right = VIEWS[view]
    algo = HLRBRep_Algo()
    algo.Add(shape, 0)
    algo.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*eye), gp_Dir(*right))))
    algo.Update()
    algo.Hide()
    h = HLRBRep_HLRToShape(algo)
    out = []
    for kind, s in (
        ("visible", h.VCompound()),
        ("visible", h.OutLineVCompound()),
        ("hidden", h.HCompound()),
        ("hidden", h.OutLineHCompound()),
        ("smooth", h.Rg1LineVCompound()),
        ("smooth-hidden", h.Rg1LineHCompound()),
    ):
        if s is None or s.IsNull():
            continue
        BRepLib.BuildCurves3d_s(s)
        x = TopExp_Explorer(s, TopAbs_EDGE)
        while x.More():
            c = BRepAdaptor_Curve(TopoDS.Edge(x.Current()))
            t = np.linspace(c.FirstParameter(), c.LastParameter(), 17)
            out.append((kind, np.array([(c.Value(v).X(), c.Value(v).Y()) for v in t])))
            x.Next()
    return out


__all__ = ["BRep_Tool", "VIEWS", "inside", "lines", "solid", "volume"]
