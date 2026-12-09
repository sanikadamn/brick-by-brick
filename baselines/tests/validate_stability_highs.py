"""Validation of baselines/stability_highs.py (HiGHS port of BrickGPT's Gurobi stability analysis).

This script only measures. It does not change the port, its tolerance or its logic.

Run from the repository root:

  .venv-bunny/bin/python baselines/tests/validate_stability_highs.py gurobi
  .venv-bunny/bin/python baselines/tests/validate_stability_highs.py model --workers 5
  .venv-bunny/bin/python baselines/tests/validate_stability_highs.py selfcheck
  .venv-bunny/bin/python baselines/tests/validate_stability_highs.py reference --workers 5
  .venv-bunny/bin/python baselines/tests/validate_stability_highs.py timing
  .venv-bunny/bin/python baselines/tests/validate_stability_highs.py uniqueness --workers 5

gurobi     Builds a set of small structures that fit under the size-limited Gurobi licence and
           compares the vendored, unmodified `stability_score` with the port: optimal objective,
           per-brick scores, per-brick and per-structure verdicts. The vendored function returns
           neither its objective nor its forces, so the model object it creates is wrapped (the
           function itself is untouched) to read them after `optimize()`. Every structure is
           solved by Gurobi three times: plainly (no wrapper, exactly as upstream runs it),
           wrapped with default tolerances, and wrapped with tightened tolerances. Two
           cross-checks make the objective comparison independent of solver tolerances: Gurobi's
           solution is tested for feasibility in the port's LP, and the port's forces are fixed
           in a copy of the Gurobi model, which then evaluates them under the original
           (non-convex) constraints.
model      Full-size check that needs no Gurobi solve. The licence limit applies to optimize(), not to
           building a model, so the vendored function is run up to the point where it would call
           optimize() and its model is read out: constraint matrix, bounds, objective, abs/max
           general constraints and bilinear constraints. This is compared row by row with the port's
           LP, and the port's optimal point is evaluated in the original model. If the LP is the
           original model with abs/max relaxed to inequalities and the bilinear constraints dropped
           (so every point feasible for the original is feasible for the LP), and the LP optimum
           violates none of the original constraints, then the LP optimum is a global optimum of the
           original model. Run on every validation reference layout and on the small structures.
selfcheck  Negative control for `model`: deliberately broken copies of the port must be reported.
reference  Runs the port on the reference layout of every validation structure, with a breakdown
           of failures and a sensitivity sweep over the residual tolerance.
timing     Runs the port on the same layouts in one process and reports time per structure.
uniqueness For every reference layout: would another optimal force distribution give the other verdict?
           (Per-brick scores come from one optimal force distribution; the model does not fix it.)

Outputs go to artifacts/packer_baselines/stability_validation/.
"""
import os

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_name, '1')

import argparse  # noqa: E402
import contextlib  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'baselines' / 'third_party' / 'mesh2brick'))

from baselines import stability_highs as port  # noqa: E402

OUT = REPO / 'artifacts' / 'packer_baselines' / 'stability_validation'
SWEEP = (0.0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
FOOTPRINTS = ((1, 1), (1, 2), (2, 1), (1, 4), (4, 1), (1, 6), (6, 1), (1, 8), (8, 1), (2, 2), (2, 4), (4, 2),
              (2, 6), (6, 2))
WORLD = 20
MAX_WORKERS = 5


def B(sx, sy, x, y, z):
    return dict(size_x=int(sx), size_y=int(sy), size_z=1, anchor_x=int(x), anchor_y=int(y), anchor_z=int(z))


def key_of(bricks):
    return tuple(sorted((b['size_x'], b['size_y'], b['anchor_x'], b['anchor_y'], b['anchor_z']) for b in bricks))


def valid(bricks):
    """In bounds and free of collisions."""
    occ = np.zeros((WORLD, WORLD, WORLD), dtype=int)
    for b in bricks:
        x, y, z, sx, sy = b['anchor_x'], b['anchor_y'], b['anchor_z'], b['size_x'], b['size_y']
        if min(x, y, z) < 0 or x + sx > WORLD or y + sy > WORLD or z >= WORLD:
            return False
        occ[x:x + sx, y:y + sy, z] += 1
    return bool(len(bricks)) and not (occ > 1).any()


# --------------------------------------------------------------------------------------------
# Gurobi side: wrap the model object created inside the vendored function
# --------------------------------------------------------------------------------------------

class _Rec:
    params = {}      # extra Gurobi parameters set just before optimize()
    last = None      # what was read from the last model
    cross_x = None   # port solution to evaluate in a copy of the Gurobi model
    extract = False  # read the model out instead of optimising it
    model = None


def _make_proxy(real_gp):
    class ModelProxy:
        def __init__(self, *args, **kwargs):
            object.__setattr__(self, '_m', real_gp.Model(*args, **kwargs))

        def __getattr__(self, name):
            return getattr(object.__getattribute__(self, '_m'), name)

        def __setattr__(self, name, value):
            setattr(object.__getattribute__(self, '_m'), name, value)

        def optimize(self):
            m = object.__getattribute__(self, '_m')
            if _Rec.extract:
                _Rec.last, _Rec.model = _extract(m, real_gp), m
                return
            for name, value in _Rec.params.items():
                m.setParam(name, value)
            m.optimize()
            _Rec.last = _capture(m, real_gp)

    class GpProxy:
        Model = ModelProxy

        def __getattr__(self, name):
            return getattr(real_gp, name)

    return GpProxy()


def _capture(m, gp):
    rec = dict(status=int(m.Status), num_vars=int(m.NumVars), num_constrs=int(m.NumConstrs),
               num_qconstrs=int(m.NumQConstrs), num_genconstrs=int(m.NumGenConstrs), is_mip=bool(m.IsMIP),
               runtime=float(m.Runtime), sol_count=int(m.SolCount), params=dict(_Rec.params))
    if m.SolCount == 0:
        return rec
    variables = m.getVars()
    x = np.array(m.getAttr('X', variables))
    rec.update(objective=float(m.ObjVal), x=x, names=m.getAttr('VarName', variables), max_vio=float(m.MaxVio))
    try:
        rec['obj_bound'] = float(m.ObjBound)
    except (gp.GurobiError, AttributeError):
        rec['obj_bound'] = None
    pairs = []
    for qc in m.getQConstrs():
        row = m.getQCRow(qc)
        assert row.size() == 1 and row.getLinExpr().size() == 0
        pairs.append((row.getVar1(0).index, row.getVar2(0).index))
    rec['qc_pairs'] = pairs
    rec['max_complementarity'] = float(max((min(x[i], x[j]) for i, j in pairs), default=0.0))
    if _Rec.cross_x is not None:
        # Evaluate the port's contact forces under the original model: project them onto the
        # complementarity constraints, fix them in a copy and let Gurobi compute the rest.
        xp = np.array(_Rec.cross_x, dtype=float)
        removed = 0.0
        for i, j in pairs:
            slack = max(min(xp[i], xp[j]), 0.0)
            removed = max(removed, slack)
            xp[i] -= slack
            xp[j] -= slack
        cp = m.copy()
        cp.setParam('OutputFlag', 0)
        cp.setParam('Threads', 1)
        cp.setParam('FeasibilityTol', 1e-9)
        cp.setParam('OptimalityTol', 1e-9)
        cp.setParam('TimeLimit', 60)
        cvars = cp.getVars()
        for index, name in enumerate(rec['names']):
            if name.startswith('X: '):  # contact force variables; everything else is defined by them
                value = max(float(xp[index]), 0.0)
                cvars[index].LB = value
                cvars[index].UB = value
        cp.optimize()
        cross = dict(status=int(cp.Status), removed=removed)
        if cp.SolCount:
            cross.update(objective=float(cp.ObjVal), x=np.array(cp.getAttr('X', cvars)), max_vio=float(cp.MaxVio))
        rec['cross'] = cross
        cp.dispose()
    return rec


def _extract(m, gp):
    """Everything that defines the model the vendored function built, without solving it."""
    m.update()
    variables, constrs, qcs = m.getVars(), m.getConstrs(), m.getQConstrs()
    a = m.getA().tocsr()
    out = dict(a=a, rhs=np.array(m.getAttr('RHS', constrs), dtype=float), senses=''.join(m.getAttr('Sense', constrs)),
               lb=np.array(m.getAttr('LB', variables)), ub=np.array(m.getAttr('UB', variables)),
               obj=np.array(m.getAttr('Obj', variables)), names=m.getAttr('VarName', variables),
               vtypes=''.join(m.getAttr('VType', variables)), model_sense=int(m.ModelSense), obj_con=float(m.ObjCon),
               num_qnz=int(m.NumQNZs), num_sos=int(m.NumSOS), num_genconstrs=int(m.NumGenConstrs))
    pairs, plain_bilinear = [], True
    qc_senses, qc_rhs = m.getAttr('QCSense', qcs), m.getAttr('QCRHS', qcs)
    for qc, sense, rhs in zip(qcs, qc_senses, qc_rhs):
        row = m.getQCRow(qc)
        plain_bilinear &= (row.size() == 1 and row.getLinExpr().size() == 0 and row.getCoeff(0) == 1.0
                           and sense == '=' and rhs == 0.0)
        pairs.append((row.getVar1(0).index, row.getVar2(0).index))
    out.update(qc_pairs=np.array(pairs, dtype=int).reshape(-1, 2), qcs_are_plain_products_equal_zero=bool(plain_bilinear))
    abs_pairs, max_groups, other = [], [], 0
    for gc in m.getGenConstrs():
        if gc.GenConstrType == gp.GRB.GENCONSTR_ABS:
            res, arg = m.getGenConstrAbs(gc)
            abs_pairs.append((res.index, arg.index))
        elif gc.GenConstrType == gp.GRB.GENCONSTR_MAX:
            res, operands, constant = m.getGenConstrMax(gc)
            max_groups.append((res.index, [v.index for v in operands], float(constant)))
        else:
            other += 1
    out.update(abs_pairs=abs_pairs, max_groups=max_groups, other_genconstrs=other)
    return out


class Gurobi:
    """Access to the vendored analysis. Imported lazily so that the other subcommands do not need it."""

    def __init__(self):
        import gurobipy as gp
        from mesh2brick.data.brick_library import brick_library
        from mesh2brick.data.brick_structure import Brick, BrickStructure
        from mesh2brick.stability_analysis import stability_analysis as vendored
        self.gp, self.library, self.Brick, self.BrickStructure, self.vendored = (
            gp, brick_library, Brick, BrickStructure, vendored)
        self.proxy = _make_proxy(gp)
        self.version = '.'.join(map(str, gp.gurobi.version()))

    def structure(self, bricks):
        return self.BrickStructure([self.Brick(h=b['size_x'], w=b['size_y'], x=b['anchor_x'], y=b['anchor_y'],
                                               z=b['anchor_z']) for b in bricks], world_dim=WORLD)

    def plain(self, structure_json, cfg):
        """The vendored function exactly as upstream calls it."""
        with contextlib.redirect_stdout(io.StringIO()) as out:
            scores = self.vendored.stability_score(structure_json, self.library, cfg)[0]
        return scores, out.getvalue()

    def recorded(self, structure_json, cfg, params, cross_x=None):
        """The vendored function with its model object wrapped. Returns (scores, record)."""
        _Rec.params, _Rec.last, _Rec.cross_x = dict(params), None, cross_x
        self.vendored.gp = self.proxy
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                scores = self.vendored.stability_score(structure_json, self.library, cfg)[0]
        finally:
            self.vendored.gp = self.gp
            _Rec.params, _Rec.cross_x = {}, None
        return scores, _Rec.last

    def extract(self, structure_json, cfg):
        """The model the vendored function builds, read out at the point where it calls optimize()."""
        _Rec.params, _Rec.last, _Rec.cross_x, _Rec.extract, _Rec.model = {}, None, None, True, None
        self.vendored.gp = self.proxy
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.vendored.stability_score(structure_json, self.library, cfg)
        finally:
            self.vendored.gp = self.gp
            _Rec.extract = False
            if _Rec.model is not None:
                _Rec.model.dispose()
                _Rec.model = None
        return _Rec.last

    def limit_probe(self):
        """Largest number of variables the licence accepts, with and without a bilinear constraint."""
        gp = self.gp

        def accepted(n, quadratic):
            m = gp.Model()
            m.setParam('OutputFlag', 0)
            v = m.addVars(n)
            m.addConstr(gp.quicksum(v[i] for i in range(n)) >= 1)
            if quadratic:
                m.addConstr(v[0] * v[1] == 0)
            m.setObjective(gp.quicksum(v[i] for i in range(n)))
            try:
                m.optimize()
                return True
            except gp.GurobiError:
                return False
            finally:
                m.dispose()

        out = {}
        for quadratic in (False, True):
            lo, hi = 2, 4000  # lo accepted, hi rejected
            assert accepted(lo, quadratic) and not accepted(hi, quadratic)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if accepted(mid, quadratic):
                    lo = mid
                else:
                    hi = mid
            out['max_vars_with_bilinear_constraint' if quadratic else 'max_vars_linear'] = lo
        return out


# --------------------------------------------------------------------------------------------
# Structure set
# --------------------------------------------------------------------------------------------

def handmade():
    """(category, name, bricks). Families are swept over their parameters; labels describe the intent,
    the measured verdicts are in the output."""
    out = []

    def add(category, name, bricks):
        out.append((category, name, bricks))

    # Single bricks on the ground, every footprint.
    for sx, sy in FOOTPRINTS:
        add('hand_stable', f'single_{sx}x{sy}', [B(sx, sy, 6, 6, 0)])
    # Straight towers.
    for sx, sy, heights in ((1, 1, (2, 3, 4)), (1, 2, (2, 3)), (2, 1, (2, 3)), (2, 2, (2,)), (1, 4, (2,)),
                            (4, 1, (2,))):
        for n in heights:
            add('hand_stable', f'tower_{sx}x{sy}_n{n}', [B(sx, sy, 6, 6, z) for z in range(n)])
    # Beams on two or three 1x1 pillars.
    for length in (2, 4, 6, 8):
        add('hand_stable', f'bridge_y{length}', [B(1, 1, 5, 5, 0), B(1, 1, 5, 5 + length - 1, 0),
                                                 B(1, length, 5, 5, 1)])
        add('hand_stable', f'bridge_x{length}', [B(1, 1, 5, 5, 0), B(1, 1, 5 + length - 1, 5, 0),
                                                 B(length, 1, 5, 5, 1)])
    add('hand_stable', 'plate_2x4_on_3_pillars', [B(1, 1, 5, 5, 0), B(1, 1, 6, 8, 0), B(1, 1, 5, 8, 0),
                                                  B(2, 4, 5, 5, 1)])
    add('hand_stable', 'plate_2x2_on_2x2_offset', [B(2, 2, 5, 5, 0), B(2, 2, 6, 6, 1)])
    add('hand_stable', 'pyramid_1x2', [B(1, 2, 5, 5, 0), B(1, 2, 5, 7, 0), B(1, 2, 5, 6, 1)])
    # Side contacts on the ground, including the world border.
    add('hand_side', 'two_1x1_adjacent_x', [B(1, 1, 5, 5, 0), B(1, 1, 6, 5, 0)])
    add('hand_side', 'two_1x1_adjacent_y', [B(1, 1, 5, 5, 0), B(1, 1, 5, 6, 0)])
    add('hand_side', 'two_1x4_adjacent_long', [B(1, 4, 5, 5, 0), B(1, 4, 6, 5, 0)])
    add('hand_side', 'two_1x1_adjacent_bridge', [B(1, 1, 5, 5, 0), B(1, 1, 6, 5, 0), B(2, 1, 5, 5, 1)])
    add('hand_side', 'border_x0', [B(1, 1, 0, 0, 0), B(1, 1, 1, 0, 0), B(1, 1, 0, 1, 0)])
    add('hand_side', 'border_x19', [B(1, 1, 19, 19, 0), B(1, 1, 18, 19, 0), B(1, 1, 19, 18, 0)])
    add('hand_side', 'side_supported_overhang', [B(1, 1, 5, 5, 0), B(1, 1, 5, 5, 1), B(1, 2, 5, 5, 2),
                                                 B(1, 1, 5, 6, 1)])
    add('hand_side', 'hanging_next_to_pillar', [B(1, 1, 5, 5, 0), B(1, 1, 5, 5, 1), B(2, 1, 5, 5, 2),
                                                B(1, 1, 6, 5, 1)])
    add('hand_side', 'L_on_ground_with_cap', [B(1, 2, 5, 5, 0), B(1, 1, 6, 5, 0), B(2, 2, 5, 5, 1)])
    # Cantilevers: a 1x1 pillar under stud k of an arm, both axes.
    for length in (2, 4, 6, 8):
        for k in range((length + 1) // 2):
            add('hand_cantilever', f'cantilever_y{length}_stud{k}', [B(1, 1, 8, 8, 0), B(1, length, 8, 8 - k, 1)])
            add('hand_cantilever', f'cantilever_x{length}_stud{k}', [B(1, 1, 8, 8, 0), B(length, 1, 8 - k, 8, 1)])
    for sx, sy in ((2, 2), (2, 4), (4, 2), (2, 6), (6, 2)):
        add('hand_cantilever', f'plate_{sx}x{sy}_on_corner_stud', [B(1, 1, 8, 8, 0), B(sx, sy, 8, 8, 1)])
        add('hand_cantilever', f'plate_{sx}x{sy}_on_far_corner_stud',
            [B(1, 1, 8, 8, 0), B(sx, sy, 8 - sx + 1, 8 - sy + 1, 1)])
    # Cantilever with a load on the free tip.
    for length in (4, 6, 8):
        tip = 4 + length - 1
        for name, load in (('1x1', B(1, 1, 8, tip, 2)), ('1x2_out', B(1, 2, 8, tip, 2)),
                           ('2x2_out', B(2, 2, 8, tip, 2)), ('1x8_cross', B(8, 1, 4, tip, 2)),
                           ('1x8_out', B(1, 8, 8, tip, 2)), ('2x4_out', B(2, 4, 8, tip, 2))):
            add('hand_top_heavy', f'cantilever_y{length}_tip_{name}', [B(1, 1, 8, 4, 0), B(1, length, 8, 4, 1), load])
        add('hand_top_heavy', f'cantilever_x{length}_tip_1x8_out',
            [B(1, 1, 4, 8, 0), B(length, 1, 4, 8, 1), B(8, 1, 4 + length - 1, 8, 2)])
    # Staircases of overhanging bricks.
    for n in (2, 3, 4):
        add('hand_top_heavy', f'stairs_1x2_n{n}', [B(1, 2, 8, 4 + z, z) for z in range(n)])
        add('hand_top_heavy', f'stairs_2x1_n{n}', [B(2, 1, 4 + z, 8, z) for z in range(n)])
    for n in (2, 3):
        add('hand_top_heavy', f'stairs_1x4_n{n}', [B(1, 4, 8, 2 + 3 * z, z) for z in range(n)])
        add('hand_top_heavy', f'stairs_1x8_on_pillar_n{n}',
            [B(1, 1, 8, 0, 0)] + [B(1, 8 if z < 2 else 6, 8, 7 * z, z + 1) for z in range(n)])
    # Thin columns with an off-centre or oversized top (the residual, not the friction capacity, decides).
    for height in (1, 2, 3):
        column = [B(1, 1, 9, 9, z) for z in range(height)]
        for name, top in (('1x8_y_off0', B(1, 8, 9, 9, height)), ('1x8_y_off3', B(1, 8, 9, 6, height)),
                          ('1x8_y_off4', B(1, 8, 9, 5, height)), ('1x8_x_off0', B(8, 1, 9, 9, height)),
                          ('1x8_x_off3', B(8, 1, 6, 9, height)), ('1x6_y_off2', B(1, 6, 9, 7, height)),
                          ('1x4_y_off1', B(1, 4, 9, 8, height)), ('1x2_y_off0', B(1, 2, 9, 9, height)),
                          ('2x4_off', B(2, 4, 9, 8, height)), ('2x6_off', B(2, 6, 8, 7, height)),
                          ('6x2_off', B(6, 2, 7, 8, height)), ('2x2_off', B(2, 2, 9, 9, height))):
            add('hand_column', f'column{height}_top_{name}', column + [top])
    # Parallel load paths: two adjacent pillars under one arm, with and without a load on the tip. The
    # split of the load between the pillars is where optimal force distributions can differ.
    for name, arm, loads in (
            ('6x2', B(6, 2, 4, 8, 1), (('8x1', B(8, 1, 9, 8, 2)), ('1x1', B(1, 1, 9, 9, 2)), ('2x2', B(2, 2, 9, 8, 2)))),
            ('4x2', B(4, 2, 4, 8, 1), (('8x1', B(8, 1, 7, 9, 2)), ('1x4', B(1, 4, 7, 8, 2)))),
            ('2x6', B(2, 6, 4, 8, 1), (('1x6', B(1, 6, 4, 13, 2)), ('2x2', B(2, 2, 4, 13, 2)))),
            ('1x8', B(1, 8, 4, 8, 1), (('1x1', B(1, 1, 4, 15, 2)), ('1x4', B(1, 4, 4, 15, 2)))),
            ('1x6', B(1, 6, 4, 8, 1), (('1x1', B(1, 1, 4, 13, 2)), ('8x1', B(8, 1, 0, 13, 2))))):
        pillars = [B(1, 1, 4, 8, 0), B(1, 1, 4, 9, 0)]
        add('hand_parallel_paths', f'two_pillars_arm_{name}', pillars + [arm])
        for load_name, load in loads:
            add('hand_parallel_paths', f'two_pillars_arm_{name}_load_{load_name}', pillars + [arm, load])
    add('hand_parallel_paths', 'two_pillars_apart_arm_1x8_load', [B(1, 1, 4, 8, 0), B(1, 1, 4, 10, 0), B(1, 8, 4, 8, 1),
                                                                  B(1, 1, 4, 15, 2)])
    add('hand_parallel_paths', 'pillar_1x2_arm_2x6_load', [B(1, 2, 4, 8, 0), B(2, 6, 4, 8, 1), B(1, 6, 4, 13, 2)])
    # Bricks hanging below an arm (held by stud friction only).
    for length in (2, 4, 6):
        add('hand_hanging', f'hanging_1x1_under_y{length}',
            [B(1, 1, 8, 8, 0), B(1, 1, 8, 8, 1), B(1, length, 8, 8, 2), B(1, 1, 8, 8 + length - 1, 1)])
        add('hand_hanging', f'hanging_1x1_under_x{length}',
            [B(1, 1, 8, 8, 0), B(1, 1, 8, 8, 1), B(length, 1, 8, 8, 2), B(1, 1, 8 + length - 1, 8, 1)])
    add('hand_hanging', 'hanging_2x2_under_2x4', [B(1, 1, 8, 8, 0), B(1, 1, 8, 8, 1), B(2, 4, 8, 8, 2),
                                                  B(2, 2, 8, 10, 1)])
    add('hand_hanging', 'hanging_chain', [B(1, 1, 8, 8, 0), B(1, 1, 8, 8, 1), B(1, 1, 8, 8, 2), B(1, 2, 8, 8, 3),
                                          B(1, 1, 8, 9, 2)])
    # Structures that never touch the ground; no single brick floats, so the model is solved.
    for z0 in (1, 3, 18):
        add('hand_ungrounded', f'pair_1x1_z{z0}', [B(1, 1, 8, 8, z0), B(1, 1, 8, 8, z0 + 1)])
        add('hand_ungrounded', f'pair_1x4_2x2_z{z0}', [B(1, 4, 8, 8, z0), B(2, 2, 8, 9, z0 + 1)])
    add('hand_ungrounded', 'triple_z5', [B(1, 2, 8, 8, 5), B(1, 2, 8, 9, 6), B(1, 2, 8, 10, 7)])
    add('hand_ungrounded', 'grounded_plus_ungrounded_pair', [B(1, 1, 3, 3, 0), B(1, 1, 8, 8, 4), B(1, 2, 8, 8, 5)])
    add('hand_ungrounded', 'top_layer_pair_z18', [B(2, 2, 8, 8, 18), B(1, 1, 8, 8, 19)])
    # Bricks that float (nothing directly above or below): `is_stable` rejects these without solving.
    for sx, sy in ((1, 1), (2, 4), (1, 8)):
        add('hand_floating', f'floating_single_{sx}x{sy}', [B(sx, sy, 6, 6, 3)])
        add('hand_floating', f'floating_{sx}x{sy}_above_tower', [B(1, 1, 3, 3, 0), B(1, 1, 3, 3, 1), B(sx, sy, 6, 6, 3)])
    add('hand_floating', 'floating_top_layer', [B(1, 1, 3, 3, 0), B(1, 2, 6, 6, 19)])
    add('hand_floating', 'floating_side_touching_only', [B(1, 1, 5, 5, 0), B(1, 1, 5, 5, 1), B(1, 1, 6, 5, 1)])
    add('hand_floating', 'floating_two_singles', [B(1, 1, 5, 5, 2), B(1, 1, 9, 9, 4)])
    add('hand_floating', 'floating_gap_one_layer', [B(1, 2, 5, 5, 0), B(1, 2, 5, 5, 2)])
    return out


def random_structures(rng, count):
    """Random growth: every new brick shares a stud with, or lies next to, an existing brick."""
    out = []
    small = ((1, 1), (1, 2), (2, 1), (1, 4), (4, 1), (2, 2), (1, 6), (6, 1), (1, 8), (8, 1), (2, 4), (4, 2))
    weights = np.array([6, 4, 4, 3, 3, 2, 1.5, 1.5, 1.5, 1.5, 1, 1])
    weights = weights / weights.sum()
    attempts = 0
    while len(out) < count and attempts < count * 200:
        attempts += 1
        n = int(rng.integers(2, 7))
        z0 = 0 if rng.random() < 0.85 else int(rng.integers(1, 4))
        sx, sy = small[rng.choice(len(small), p=weights)]
        bricks = [B(sx, sy, int(rng.integers(6, 12)), int(rng.integers(6, 12)), z0)]
        for _ in range(60):
            if len(bricks) == n:
                break
            base = bricks[int(rng.integers(len(bricks)))]
            sx, sy = small[rng.choice(len(small), p=weights)]
            mode = rng.random()
            if mode < 0.7:  # above
                z = base['anchor_z'] + 1
            elif mode < 0.85:  # below
                z = base['anchor_z'] - 1
            else:  # same layer, next to it
                z = base['anchor_z']
            if z == base['anchor_z']:
                if rng.random() < 0.5:
                    x = base['anchor_x'] + (base['size_x'] if rng.random() < 0.5 else -sx)
                    y = base['anchor_y'] + int(rng.integers(-sy + 1, base['size_y']))
                else:
                    y = base['anchor_y'] + (base['size_y'] if rng.random() < 0.5 else -sy)
                    x = base['anchor_x'] + int(rng.integers(-sx + 1, base['size_x']))
            else:
                x = base['anchor_x'] + int(rng.integers(-sx + 1, base['size_x']))
                y = base['anchor_y'] + int(rng.integers(-sy + 1, base['size_y']))
            candidate = bricks + [B(sx, sy, x, y, z)]
            if valid(candidate):
                bricks = candidate
        if len(bricks) >= 2:
            out.append(('random', f'random_{len(out):04d}', bricks))
    return out


def _voxel_owner(bricks):
    owner = -np.ones((WORLD, WORLD, WORLD), dtype=int)
    for n, b in enumerate(bricks):
        owner[b['anchor_x']:b['anchor_x'] + b['size_x'], b['anchor_y']:b['anchor_y'] + b['size_y'], b['anchor_z']] = n
    return owner


def _neighbours(bricks):
    """Stud neighbours and side neighbours of every brick."""
    owner = _voxel_owner(bricks)
    stud, side = defaultdict(set), defaultdict(set)
    for n, b in enumerate(bricks):
        x, y, z, sx, sy = b['anchor_x'], b['anchor_y'], b['anchor_z'], b['size_x'], b['size_y']
        for dz in (-1, 1):
            if 0 <= z + dz < WORLD:
                stud[n].update(int(v) for v in np.unique(owner[x:x + sx, y:y + sy, z + dz]) if v >= 0)
        for xs, ys in ((slice(x - 1, x) if x > 0 else None, slice(y, y + sy)),
                       (slice(x + sx, x + sx + 1) if x + sx < WORLD else None, slice(y, y + sy)),
                       (slice(x, x + sx), slice(y - 1, y) if y > 0 else None),
                       (slice(x, x + sx), slice(y + sy, y + sy + 1) if y + sy < WORLD else None)):
            if xs is not None and ys is not None:
                side[n].update(int(v) for v in np.unique(owner[xs, ys, z]) if v >= 0)
    return stud, side


def _grow(seed, size, stud, side, rng, use_side):
    piece = [seed]
    while len(piece) < size:
        frontier = set()
        for n in piece:
            frontier |= stud[n]
            if use_side:
                frontier |= side[n]
        frontier -= set(piece)
        if not frontier:
            break
        piece.append(int(rng.choice(sorted(frontier))))
    return piece


def _shift_to_ground(bricks):
    z0 = min(b['anchor_z'] for b in bricks)
    return [dict(b, anchor_z=b['anchor_z'] - z0) for b in bricks]


def reference_layout(record):
    from baselines.evaluate_packers import reference_bricks
    with np.load(REPO / 'data' / 'prepared' / record['file']) as sample:
        return reference_bricks(sample['bricks'])


def reference_cuts(records, rng, per_layout=6):
    """Small pieces cut from validation reference layouts."""
    out = []
    for record in records:
        bricks = reference_layout(record)
        tag = Path(record['file']).stem
        stud, side = _neighbours(bricks)
        ground = [n for n, b in enumerate(bricks) if b['anchor_z'] == 0]
        upper = [n for n, b in enumerate(bricks) if b['anchor_z'] > 0]
        # The whole lowest layer, and the two lowest layers, if they are small enough.
        for layers in (1, 2):
            out.append(('ref_lowest_layers', f'{tag}_lowest{layers}',
                        [B(b['size_x'], b['size_y'], b['anchor_x'], b['anchor_y'], b['anchor_z'])
                         for b in bricks if b['anchor_z'] < layers]))
        for trial in range(per_layout):
            size = int(rng.integers(2, 7))
            use_side = bool(trial % 2)
            if ground:
                piece = _grow(int(rng.choice(ground)), size, stud, side, rng, use_side)
                if len(piece) >= 2:
                    out.append(('ref_piece_from_ground_side' if use_side else 'ref_piece_from_ground',
                                f'{tag}_g{trial}', [B(*(bricks[n][k] for k in ('size_x', 'size_y', 'anchor_x',
                                                                                'anchor_y', 'anchor_z')))
                                                    for n in piece]))
            if upper:
                piece = _grow(int(rng.choice(upper)), size, stud, side, rng, use_side)
                if len(piece) >= 2:
                    cut = [B(*(bricks[n][k] for k in ('size_x', 'size_y', 'anchor_x', 'anchor_y', 'anchor_z')))
                           for n in piece]
                    out.append(('ref_piece_interior_moved_to_ground', f'{tag}_m{trial}', _shift_to_ground(cut)))
                    if trial < 2 and min(b['anchor_z'] for b in cut) > 0:
                        out.append(('ref_piece_interior_in_place', f'{tag}_i{trial}', cut))
    return out


def packer_layouts(pieces):
    """Layouts produced by the project's packers for the occupancy of small pieces."""
    from baselines.brickgpt import pack_brickgpt
    from baselines.enhanced import pack_enhanced
    from brickbybrick.common.greedy_bricks import pack_bricks
    out = []
    for name, bricks in pieces:
        occ = np.zeros((WORLD, WORLD, WORLD), dtype=np.uint8)  # [Z, Y, X]
        for b in bricks:
            occ[b['anchor_z'], b['anchor_y']:b['anchor_y'] + b['size_y'], b['anchor_x']:b['anchor_x'] + b['size_x']] = 1
        for packer, run in (('greedy', lambda: pack_bricks(occ)),
                            ('brickgpt_greedy', lambda: pack_brickgpt(occ, stage='greedy', seed=42)[0]),
                            ('brickgpt_connectivity', lambda: pack_brickgpt(occ, stage='connectivity', seed=42)[0]),
                            ('brickgpt_restarts_repair', lambda: pack_enhanced(occ, method='restarts_repair',
                                                                               seed=42)[0])):
            layout = [B(b['size_x'], b['size_y'], b['anchor_x'], b['anchor_y'], b['anchor_z']) for b in run()]
            out.append((f'packer_{packer}', f'{name}_{packer}', layout))
    return out


# --------------------------------------------------------------------------------------------
# Comparison of one structure
# --------------------------------------------------------------------------------------------

TIGHT = dict(FeasibilityTol=1e-9, OptimalityTol=1e-9, MIPGap=0.0, MIPGapAbs=0.0, Threads=1, TimeLimit=60)
DEFAULT = {}  # the wrapped default run sets no parameter: it is the plain run with the model readable
ONE_THREAD = dict(Threads=1)  # how much does Gurobi's own answer move with the thread count?
_NAME = re.compile(r'X: (\d+), Y: (\d+), Z: (\d+)_f_down\[(\d+)\]')


def _gurobi_brick_quantities(rec, bricks, lp):
    """Per-brick residuals (n, 5) and largest f_down, read from Gurobi's variable values by name."""
    n = len(bricks)
    names, x = rec['names'], rec['x']
    residual_names = ('force_abs_sum_x', 'force_abs_sum_y', 'force_abs_sum_z', 'torque_abs_sum_1', 'torque_abs_sum_2')
    index = {name: i for i, name in enumerate(names)}
    residuals = np.array([[x[index[f'{group}[{b}]']] for group in residual_names] for b in range(n)])
    owner = _voxel_owner(bricks)
    max_f_down = np.zeros(n)
    for i, name in enumerate(names):
        match = _NAME.fullmatch(name)
        if match:
            brick = owner[int(match.group(1)), int(match.group(2)), int(match.group(3))]
            max_f_down[brick] = max(max_f_down[brick], x[i])
    # The port builds its columns in the creation order of the original; check it on the named ones.
    order_ok = (len(names) == lp['c'].size and names[lp['eq_obj']] == 'eq_obj'
                and all(names[col] == f'{group}[{b}]' for g, group in enumerate(residual_names)
                        for b, col in enumerate(lp['abs_cols'][g * n:(g + 1) * n])))
    return residuals, max_f_down, order_ok


def _lp_infeasibility(lp, x):
    worst = float((lp['bounds'][:, 0] - x).max())
    if lp['a_eq'].shape[0]:
        worst = max(worst, float(np.abs(lp['a_eq'] @ x - lp['b_eq']).max()))
    if lp['a_ub'].shape[0]:
        worst = max(worst, float((lp['a_ub'] @ x - lp['b_ub']).max()))
    return max(worst, 0.0)


def compare(g, category, name, bricks, capacity_grams=100.0):
    """Returns None when the model is too large for the licence, else (row, brick_rows)."""
    gp = g.gp
    cfg = g.vendored.StabilityConfig(T=capacity_grams, world_dimension=(WORLD,) * 3)
    structure = g.structure(bricks)
    js = structure.to_json()
    conversion_equal = js == port.bricks_to_json(bricks)
    n = len(bricks)
    solved = port.solve_stability(js, g.library, cfg)
    try:
        # Wrapped, default parameters; the port's forces are evaluated in a copy afterwards.
        scores_rec, rec = g.recorded(js, cfg, DEFAULT, cross_x=solved['solution'] if solved['optimal'] else None)
    except gp.GurobiError as error:
        if 'too large' in str(error):
            return None
        raise
    report = port.analyze_bricks(bricks, cfg=cfg, solve_if_floating=True)
    assert solved['optimal'] and report['solved']
    lp = solved['lp']
    row = dict(category=category, name=name, n_bricks=n, capacity_grams=capacity_grams,
               bricks=json.dumps([[b['size_x'], b['size_y'], b['anchor_x'], b['anchor_y'], b['anchor_z']]
                                  for b in bricks]),
               conversion_equal=conversion_equal, gurobi_num_vars=rec['num_vars'], port_num_vars=solved['num_vars'],
               gurobi_num_linear_constrs=rec['num_constrs'], gurobi_num_qconstrs=rec['num_qconstrs'],
               gurobi_num_genconstrs=rec['num_genconstrs'], port_num_rows=solved['num_constr'],
               gurobi_status=rec['status'], gurobi_runtime=rec['runtime'], port_seconds=solved['total_t'],
               port_solver=solved['solver'], port_objective=solved['objective'],
               port_max_residual=solved['max_residual'],
               port_max_force_ratio=float(solved['max_f_down'].max() / solved['capacity']),
               port_max_complementarity=solved['max_complementarity_violation'],
               port_max_infeasibility=solved['max_infeasibility'])
    if rec['status'] != gp.GRB.OPTIMAL:
        row['skipped'] = f'Gurobi status {rec["status"]} at default tolerances'
        return row, []

    # 1. The vendored function, plain: no wrapper, no parameter touched.
    scores_plain, printed = g.plain(js, cfg)
    row['plain_equals_recorded'] = bool(np.array_equal(scores_plain, scores_rec))
    row['plain_printed'] = printed.strip()[:200]
    # 2. Wrapped again with one thread, and with tightened tolerances.
    scores_one, one = g.recorded(js, cfg, ONE_THREAD)
    scores_tight, tight = g.recorded(js, cfg, TIGHT)
    tight_ok = tight['status'] == gp.GRB.OPTIMAL

    def at_bricks(scores):
        return np.array([scores[b['anchor_x'], b['anchor_y'], b['anchor_z']] for b in bricks])

    g_scores, p_scores = at_bricks(scores_plain), np.asarray(solved['brick_scores'])
    assert np.array_equal(at_bricks(solved['scores']), p_scores)
    assert np.allclose(p_scores, report['brick_scores'], rtol=0, atol=0)
    g_res, g_force, order_ok = _gurobi_brick_quantities(rec, bricks, lp)
    floating = structure.has_floating_bricks()
    collisions = bool(structure.has_collisions())
    g_stable = (not floating) and (not collisions) and bool(scores_plain.max() < 1)
    if capacity_grams == 100.0:  # BrickStructure.is_stable uses the default configuration
        with contextlib.redirect_stdout(io.StringIO()):
            row['is_stable_method_equal'] = bool(structure.is_stable() == g_stable)
    capacity = solved['capacity']
    stud, _ = _neighbours(bricks)
    grounded = {i for i, b in enumerate(bricks) if b['anchor_z'] == 0}
    frontier = list(grounded)
    while frontier:
        for other in stud[frontier.pop()]:
            if other not in grounded:
                grounded.add(other)
                frontier.append(other)
    o_scores = at_bricks(scores_one)
    row.update(
        order_ok=order_ok, floating=floating, bricks_without_stud_path_to_ground=n - len(grounded),
        kind=('floating_brick' if floating else 'ungrounded_component' if len(grounded) < n else 'grounded'),
        one_thread_status=one['status'], one_thread_objective=one.get('objective'),
        one_thread_score_max_abs_diff_to_plain=float(np.abs(o_scores - g_scores).max()),
        one_thread_brick_verdict_differences_to_plain=int(((o_scores >= 1) != (g_scores >= 1)).sum()),
        one_thread_structure_verdict_differs_from_plain=bool(
            ((not floating) and (not collisions) and bool(scores_one.max() < 1)) != g_stable),
        gurobi_objective=rec['objective'], gurobi_obj_bound=rec['obj_bound'], gurobi_max_vio=rec['max_vio'],
        gurobi_max_complementarity=rec['max_complementarity'],
        gurobi_max_residual=float(g_res.max()), gurobi_max_force_ratio=float(g_force.max() / capacity),
        gurobi_min_positive_residual=float(g_res[g_res > 0].min()) if (g_res > 0).any() else None,
        port_min_positive_residual=(float(solved['residuals'][solved['residuals'] > 0].min())
                                    if (solved['residuals'] > 0).any() else None),
        objective_diff=solved['objective'] - rec['objective'],
        gurobi_solution_lp_infeasibility=_lp_infeasibility(lp, rec['x']) if order_ok else None,
        gurobi_solution_lp_objective=float(lp['c'] @ rec['x']) if order_ok else None,
        cross_status=rec['cross']['status'], cross_objective=rec['cross'].get('objective'),
        cross_removed=rec['cross']['removed'], cross_max_vio=rec['cross'].get('max_vio'),
        tight_status=tight['status'], tight_runtime=tight['runtime'],
        tight_objective=tight.get('objective') if tight_ok else None,
        tight_obj_bound=tight.get('obj_bound') if tight_ok else None,
        tight_max_vio=tight.get('max_vio') if tight_ok else None,
        tight_objective_diff=(solved['objective'] - tight['objective']) if tight_ok else None,
        score_max_abs_diff=float(np.abs(g_scores - p_scores).max()),
        gurobi_max_score=float(g_scores.max()), port_max_score=float(p_scores.max()),
        gurobi_stable=g_stable, port_stable=bool(report['stable']), port_stable_zero_tol=bool(report['stable_zero_tol']),
        structure_verdict_differs=bool(g_stable != report['stable']),
        brick_verdict_differences=int(((g_scores >= 1) != (p_scores >= 1)).sum()))
    if tight_ok:
        t_scores = at_bricks(scores_tight)
        t_res, t_force, _ = _gurobi_brick_quantities(tight, bricks, lp)
        t_stable = (not floating) and (not collisions) and bool(scores_tight.max() < 1)
        row.update(tight_score_max_abs_diff=float(np.abs(t_scores - p_scores).max()),
                   tight_stable=t_stable, tight_structure_verdict_differs=bool(t_stable != report['stable']),
                   tight_brick_verdict_differences=int(((t_scores >= 1) != (p_scores >= 1)).sum()),
                   tight_max_residual=float(t_res.max()), tight_max_force_ratio=float(t_force.max() / capacity),
                   tight_solution_lp_infeasibility=_lp_infeasibility(lp, tight['x']) if order_ok else None)
    else:
        t_scores = t_res = t_force = None
    # Would another optimal force distribution flip the port's verdict?
    unique = port.verdict_is_unique(solved)
    row.update(port_verdict_unique=unique['unique'], port_verdict_unique_reason=unique['reason'])

    brick_rows = []
    for b in range(n):
        brick_rows.append(dict(
            name=name, brick=b, footprint=f'{bricks[b]["size_x"]}x{bricks[b]["size_y"]}',
            x=bricks[b]['anchor_x'], y=bricks[b]['anchor_y'], z=bricks[b]['anchor_z'],
            gurobi_score=float(g_scores[b]), port_score=float(p_scores[b]),
            tight_score=float(t_scores[b]) if tight_ok else None,
            gurobi_residual=float(g_res[b].max()), port_residual=float(solved['residuals'][b].max()),
            tight_residual=float(t_res[b].max()) if tight_ok else None,
            gurobi_force_ratio=float(g_force[b] / capacity), port_force_ratio=float(solved['max_f_down'][b] / capacity),
            tight_force_ratio=float(t_force[b] / capacity) if tight_ok else None))
    return row, brick_rows


def _cause(row, brick_rows, tol, equal_abs):
    """Why does a verdict differ between the vendored function (as upstream runs it) and the port?"""
    causes = set()
    differing = [b for b in brick_rows if (b['gurobi_score'] >= 1) != (b['port_score'] >= 1)]
    for b in differing:
        if b['gurobi_score'] >= 1 and 0 < b['gurobi_residual'] <= tol and b['gurobi_force_ratio'] < 1:
            # Gurobi returned a residual of solver-noise size; the original's "> 0" turns it into a 1.
            causes.add('exact_zero_test_on_gurobi_residual_within_tolerance')
        elif abs(row['objective_diff']) <= equal_abs and row['gurobi_max_vio'] <= 1e-9:
            # Both solvers are at the same optimal value with feasible points: two optimal force
            # distributions that put the residual or the largest force on different bricks.
            causes.add('non_unique_optimum')
        elif b['tight_score'] is not None and (b['tight_score'] >= 1) == (b['port_score'] >= 1):
            # Gurobi at default tolerances ended at another objective value; with tight tolerances it agrees.
            causes.add('gurobi_default_tolerances')
        elif row.get('tight_objective_diff') is not None and abs(row['tight_objective_diff']) <= equal_abs:
            causes.add('non_unique_optimum')
        else:
            causes.add('unexplained')
    if not differing and row['structure_verdict_differs']:
        causes.add('unexplained')
    return sorted(causes)


def _write_csv(path, rows):
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _stats(values):
    values = np.abs(np.array([v for v in values if v is not None], dtype=float))
    if not values.size:
        return None
    return dict(n=int(values.size), max=float(values.max()), median=float(np.median(values)),
                p90=float(np.quantile(values, 0.9)), p99=float(np.quantile(values, 0.99)),
                count_above_1e_12=int((values > 1e-12).sum()), count_above_1e_9=int((values > 1e-9).sum()),
                count_above_1e_8=int((values > 1e-8).sum()), count_above_1e_7=int((values > 1e-7).sum()),
                count_above_1e_6=int((values > 1e-6).sum()), count_above_1e_4=int((values > 1e-4).sum()))


def run_gurobi(args):
    OUT.mkdir(parents=True, exist_ok=True)
    g = Gurobi()
    rng = np.random.default_rng(args.seed)
    limits = g.limit_probe()
    print('Gurobi', g.version, 'licence limits:', limits, flush=True)

    records = [json.loads(line) for line in (REPO / 'data' / 'prepared' / 'val.jsonl').read_text().splitlines()]
    candidates = handmade()
    candidates += random_structures(rng, args.random)
    cuts = reference_cuts(records[3::args.layout_stride], rng)
    candidates += cuts
    # Packers run on the occupancy of reference pieces that were moved to the ground (2 to 6 bricks),
    # whether or not the piece itself fits under the licence limit.
    pieces = [(name, bricks) for category, name, bricks in cuts
              if category in ('ref_piece_interior_moved_to_ground', 'ref_piece_from_ground')]
    pieces = [pieces[i] for i in rng.permutation(len(pieces))[:args.packer_pieces]]
    candidates += packer_layouts(pieces)

    rows, brick_rows, seen = [], [], {}
    offered, too_large, duplicates, invalid = Counter(), Counter(), Counter(), Counter()
    accepted_per_category = Counter()
    min_rejected_vars, max_accepted_vars = None, 0
    max_bricks_accepted = 0
    t0 = time.time()
    for category, name, bricks in candidates:
        offered[category] += 1
        if not valid(bricks):
            invalid[category] += 1
            continue
        key = key_of(bricks)
        if key in seen:
            duplicates[category] += 1
            seen[key].add(category)
            continue
        seen[key] = {category}
        cap = args.cap_per_category.get(category, 10 ** 9)
        if accepted_per_category[category] >= cap:
            continue
        result = compare(g, category, name, bricks)
        if result is None:
            too_large[category] += 1
            nv = port.solve_stability(port.bricks_to_json(bricks))['num_vars']
            min_rejected_vars = nv if min_rejected_vars is None else min(min_rejected_vars, nv)
            continue
        row, bricks_out = result
        accepted_per_category[category] += 1
        max_accepted_vars = max(max_accepted_vars, row['gurobi_num_vars'])
        max_bricks_accepted = max(max_bricks_accepted, row['n_bricks'])
        rows.append(row)
        brick_rows.extend(bricks_out)
        if len(rows) % 100 == 0:
            print(f'{len(rows)} structures compared, {time.time() - t0:.0f} s', flush=True)

    # The friction-capacity branch (min_c <= 0). T enters only the scoring, not the optimisation, and
    # no structure this small loads a stud to the default 100 g. Re-run loaded structures with T
    # scaled so that the port's largest f_down is a given fraction of T.
    main_rows = [r for r in rows if 'skipped' not in r]
    loaded = sorted((r for r in main_rows if r['port_max_force_ratio'] > 0.01 and r['port_max_residual'] <= 0
                     and not r['floating']), key=lambda r: r['name'])
    picked = [loaded[i] for i in rng.permutation(len(loaded))[:args.capacity_structures]]
    capacity_rows, capacity_brick_rows = [], []
    for base in picked:
        bricks = [B(*v) for v in json.loads(base['bricks'])]
        for ratio in (0.5, 0.9, 0.999, 1.001, 1.1, 2.0):
            grams = 100.0 * base['port_max_force_ratio'] / ratio
            result = compare(g, 'capacity_scaled_T', f'{base["name"]}_ratio{ratio}', bricks, capacity_grams=grams)
            row, bricks_out = result
            row['target_ratio'] = ratio
            capacity_rows.append(row)
            capacity_brick_rows.extend(bricks_out)
    print(f'{len(rows)} default-configuration structures and {len(capacity_rows)} scaled-T variants compared, '
          f'{time.time() - t0:.0f} s', flush=True)

    tol = port.RESIDUAL_TOL
    equal_abs = 1e-9
    by_name = defaultdict(list)
    for b in brick_rows + capacity_brick_rows:
        by_name[b['name']].append(b)
    for row in rows + capacity_rows:
        if 'skipped' in row:
            continue
        row['verdict_difference_causes'] = '; '.join(_cause(row, by_name[row['name']], tol, equal_abs)) \
            if (row['structure_verdict_differs'] or row['brick_verdict_differences']) else ''

    for row in rows:  # every source that produced this exact layout
        row['sources'] = '; '.join(sorted(seen[key_of([B(*v) for v in json.loads(row['bricks'])])]))
    _write_csv(OUT / 'gurobi_comparison.csv', rows + capacity_rows)
    _write_csv(OUT / 'gurobi_bricks.csv', brick_rows + capacity_brick_rows)

    def summarise(subset, bricks_subset):
        done = [r for r in subset if 'skipped' not in r]
        names = {r['name'] for r in done}
        bricks_done = [b for b in bricks_subset if b['name'] in names]
        equal_obj = [r for r in done if r['tight_objective_diff'] is not None
                     and abs(r['tight_objective_diff']) <= equal_abs]
        score_differs = [r for r in equal_obj if r['tight_score_max_abs_diff'] > 1e-6]
        s = dict(
            structures=len(done), skipped=[(r['name'], r['skipped']) for r in subset if 'skipped' in r],
            bricks=len(bricks_done),
            bricks_per_structure=dict(Counter(r['n_bricks'] for r in done)),
            structures_per_category=dict(Counter(r['category'] for r in done)),
            structures_per_source_including_duplicates=dict(Counter(
                c for r in done for c in r.get('sources', r['category']).split('; '))),
            kinds={kind: dict(structures=sum(r['kind'] == kind for r in done),
                              gurobi_stable=sum(bool(r['gurobi_stable']) for r in done if r['kind'] == kind),
                              port_stable=sum(bool(r['port_stable']) for r in done if r['kind'] == kind))
                   for kind in ('grounded', 'ungrounded_component', 'floating_brick')},
            port_max_score_histogram={
                label: sum(lo <= r['port_max_score'] < hi for r in done)
                for label, lo, hi in (('0', 0, 1e-12), ('(0,0.01)', 1e-12, 0.01), ('[0.01,0.1)', 0.01, 0.1),
                                      ('[0.1,0.5)', 0.1, 0.5), ('[0.5,1)', 0.5, 1), ('1', 1, 2))},
            smallest_positive_residuals_port=sorted(r['port_min_positive_residual'] for r in done
                                                    if r['port_min_positive_residual'] is not None)[:8],
            smallest_positive_residuals_gurobi=sorted(r['gurobi_min_positive_residual'] for r in done
                                                      if r['gurobi_min_positive_residual'] is not None)[:8],
            one_thread_scores_identical_to_plain=sum(r['one_thread_score_max_abs_diff_to_plain'] == 0 for r in done),
            one_thread_score_abs_diff_to_plain=_stats([r['one_thread_score_max_abs_diff_to_plain'] for r in done]),
            one_thread_brick_verdict_differences_to_plain=sum(r['one_thread_brick_verdict_differences_to_plain']
                                                              for r in done),
            one_thread_structures_with_brick_verdict_difference_to_plain=sum(
                r['one_thread_brick_verdict_differences_to_plain'] > 0 for r in done),
            one_thread_structure_verdict_differences_to_plain=sum(
                bool(r['one_thread_structure_verdict_differs_from_plain']) for r in done),
            gurobi_default_ends_above_optimum=dict(
                structures=sum(r['objective_diff'] < -1e-9 for r in done),
                of_which_its_bound_equals_its_objective=sum(
                    r['objective_diff'] < -1e-9 and r['gurobi_obj_bound'] is not None
                    and abs(r['gurobi_obj_bound'] - r['gurobi_objective']) <= 1e-4 * abs(r['gurobi_objective'])
                    for r in done),
                largest_relative_excess=max((-(r['objective_diff']) / r['port_objective'] for r in done
                                             if r['objective_diff'] < -1e-9 and r['port_objective'] > 0), default=0.0)),
            objective_diff_above_1e_9_vs_default=dict(
                structures=sum(abs(r['objective_diff']) > 1e-9 for r in done),
                of_which_gurobi_max_vio_above_1e_9=sum(abs(r['objective_diff']) > 1e-9 and r['gurobi_max_vio'] > 1e-9
                                                       for r in done),
                of_which_port_lower=sum(r['objective_diff'] < -1e-9 for r in done),
                of_which_port_higher=sum(r['objective_diff'] > 1e-9 for r in done),
                of_which_tight_agrees_within_1e_12=sum(
                    abs(r['objective_diff']) > 1e-9 and r['tight_objective_diff'] is not None
                    and abs(r['tight_objective_diff']) <= 1e-12 for r in done)),
            num_vars_equal=sum(r['gurobi_num_vars'] == r['port_num_vars'] for r in done),
            variable_order_equal=sum(bool(r['order_ok']) for r in done),
            json_conversion_equal=sum(bool(r['conversion_equal']) for r in done),
            plain_scores_identical_to_wrapped=sum(bool(r['plain_equals_recorded']) for r in done),
            is_stable_method_checked=sum('is_stable_method_equal' in r for r in done),
            is_stable_method_equal=sum(bool(r.get('is_stable_method_equal')) for r in done),
            tight_run_optimal=sum(r['tight_status'] == 2 for r in done),
            gurobi_stable=sum(bool(r['gurobi_stable']) for r in done),
            port_stable=sum(bool(r['port_stable']) for r in done),
            port_stable_zero_tol=sum(bool(r['port_stable_zero_tol']) for r in done),
            floating=sum(bool(r['floating']) for r in done),
            gurobi_unstable_bricks=sum(b['gurobi_score'] >= 1 for b in bricks_done),
            port_unstable_bricks=sum(b['port_score'] >= 1 for b in bricks_done),
            port_bricks_at_capacity=sum(b['port_force_ratio'] >= 1 for b in bricks_done),
            port_bricks_with_residual_above_tol=sum(b['port_residual'] > tol for b in bricks_done),
            objective_abs_diff_vs_default_gurobi=_stats([r['objective_diff'] for r in done]),
            objective_abs_diff_vs_tight_gurobi=_stats([r['tight_objective_diff'] for r in done]),
            objective_rel_diff_vs_tight_gurobi=_stats(
                [r['tight_objective_diff'] / max(abs(r['port_objective']), 1e-300) for r in done
                 if r['tight_objective_diff'] is not None and r['port_objective'] != 0]),
            port_objective_minus_default_gurobi_sign=dict(
                port_lower=sum(r['objective_diff'] < -1e-12 for r in done),
                port_higher=sum(r['objective_diff'] > 1e-12 for r in done)),
            cross_port_forces_in_gurobi_model=dict(
                optimal=sum(r['cross_status'] == 2 for r in done),
                objective_abs_diff=_stats([r['cross_objective'] - r['port_objective'] for r in done
                                           if r['cross_objective'] is not None]),
                max_vio=_stats([r['cross_max_vio'] for r in done]),
                max_complementarity_removed=max((r['cross_removed'] for r in done), default=0.0)),
            cross_gurobi_solution_in_port_lp=dict(
                default_max_infeasibility=_stats([r['gurobi_solution_lp_infeasibility'] for r in done]),
                tight_max_infeasibility=_stats([r.get('tight_solution_lp_infeasibility') for r in done])),
            gurobi_max_vio_default=_stats([r['gurobi_max_vio'] for r in done]),
            gurobi_max_vio_tight=_stats([r['tight_max_vio'] for r in done]),
            score_abs_diff_vs_default_gurobi=_stats([b['gurobi_score'] - b['port_score'] for b in bricks_done]),
            score_abs_diff_vs_tight_gurobi=_stats([b['tight_score'] - b['port_score'] for b in bricks_done
                                                   if b['tight_score'] is not None]),
            structures_score_diff_above_1e_6_default=sum(r['score_max_abs_diff'] > 1e-6 for r in done),
            structures_score_diff_above_1e_6_tight=sum((r.get('tight_score_max_abs_diff') or 0) > 1e-6 for r in done),
            brick_verdict_differences_default=sum(r['brick_verdict_differences'] for r in done),
            brick_verdict_differences_tight=sum(r.get('tight_brick_verdict_differences') or 0 for r in done),
            structure_verdict_differences_default=sum(bool(r['structure_verdict_differs']) for r in done),
            structure_verdict_differences_tight=sum(bool(r.get('tight_structure_verdict_differs')) for r in done),
            structures_with_any_brick_verdict_difference_default=sum(r['brick_verdict_differences'] > 0 for r in done),
            causes_structures=dict(Counter(c for r in done for c in r['verdict_difference_causes'].split('; ') if c)),
            equal_objective_structures=len(equal_obj),
            equal_objective_but_scores_differ=len(score_differs),
            equal_objective_scores_differ_and_brick_verdict_differs=sum(
                r['tight_brick_verdict_differences'] > 0 for r in score_differs),
            equal_objective_scores_differ_and_structure_verdict_differs=sum(
                bool(r['tight_structure_verdict_differs']) for r in score_differs),
            port_verdict_unique=dict(Counter(str(r['port_verdict_unique']) for r in done)),
            gurobi_residual_in_0_to_tol=dict(
                default_bricks=sum(0 < b['gurobi_residual'] <= tol for b in bricks_done),
                tight_bricks=sum(0 < (b['tight_residual'] or 0) <= tol for b in bricks_done),
                port_bricks=sum(0 < b['port_residual'] <= tol for b in bricks_done)),
            gurobi_seconds_total=float(sum(r['gurobi_runtime'] + (r['tight_runtime'] or 0) for r in done)),
            verdict_differences=[dict(name=r['name'], category=r['category'], bricks=r['bricks'],
                                      capacity_grams=r['capacity_grams'],
                                      gurobi_stable=r['gurobi_stable'], port_stable=r['port_stable'],
                                      tight_stable=r.get('tight_stable'),
                                      brick_verdict_differences=r['brick_verdict_differences'],
                                      structure_verdict_differs=r['structure_verdict_differs'],
                                      causes=r['verdict_difference_causes'],
                                      objective_port=r['port_objective'], objective_gurobi=r['gurobi_objective'],
                                      objective_tight=r['tight_objective'],
                                      gurobi_max_residual=r['gurobi_max_residual'],
                                      port_max_residual=r['port_max_residual'],
                                      gurobi_max_force_ratio=r['gurobi_max_force_ratio'],
                                      port_max_force_ratio=r['port_max_force_ratio'],
                                      port_verdict_unique=r['port_verdict_unique'],
                                      port_verdict_unique_reason=r['port_verdict_unique_reason'])
                                 for r in done if r['structure_verdict_differs'] or r['brick_verdict_differences']])
        return s

    summary = dict(
        gurobi_version=g.version, licence_limits=limits, residual_tol=tol, equal_objective_abs=equal_abs,
        seed=args.seed, candidates_offered=dict(offered), invalid=dict(invalid), duplicates=dict(duplicates),
        too_large_for_licence=dict(too_large), smallest_rejected_num_vars=min_rejected_vars,
        largest_accepted_num_vars=max_accepted_vars, largest_accepted_brick_count=max_bricks_accepted,
        default_configuration=summarise(rows, brick_rows),
        scaled_capacity=summarise(capacity_rows, capacity_brick_rows),
        scaled_capacity_by_target_ratio={
            str(ratio): dict(n=sum(r['target_ratio'] == ratio for r in capacity_rows),
                             gurobi_stable=sum(bool(r['gurobi_stable']) for r in capacity_rows
                                               if r['target_ratio'] == ratio),
                             port_stable=sum(bool(r['port_stable']) for r in capacity_rows
                                             if r['target_ratio'] == ratio))
            for ratio in (0.5, 0.9, 0.999, 1.001, 1.1, 2.0)})
    (OUT / 'gurobi_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ('default_configuration', 'scaled_capacity')},
                     indent=2))
    for part in ('default_configuration', 'scaled_capacity'):
        s = dict(summary[part])
        differences = s.pop('verdict_differences')
        print(part, json.dumps(s, indent=2))
        print(f'{part}: {len(differences)} structures with a verdict difference')
        for d in differences:
            print('  ', json.dumps(d))


# --------------------------------------------------------------------------------------------
# Model equivalence without solving in Gurobi
# --------------------------------------------------------------------------------------------

def _canonical_rows(a, rhs):
    """{sparsity pattern: [(coefficients, rhs, row)]} with the sign fixed so the first coefficient is positive."""
    a = a.tocsr().copy()
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    out = defaultdict(list)
    for r in range(a.shape[0]):
        lo, hi = a.indptr[r], a.indptr[r + 1]
        cols, vals, b = a.indices[lo:hi], a.data[lo:hi], rhs[r]
        if vals.size and vals[0] < 0:
            vals, b = -vals, -b
        out[cols.astype(np.int64).tobytes()].append((vals, float(b), r))
    return out


def model_check(g, bricks, cfg=None):
    """Compare the model the vendored function builds with the port's LP; evaluate the port's optimum in it."""
    cfg = g.vendored.StabilityConfig(world_dimension=(WORLD,) * 3) if cfg is None else cfg
    js = port.bricks_to_json(bricks)
    solved = port.solve_stability(js, g.library, cfg)
    ext = g.extract(js, cfg)
    lp, n = solved['lp'], len(bricks)
    num_vars = ext['lb'].size
    out = dict(n_bricks=n, gurobi_num_vars=num_vars, port_num_vars=solved['num_vars'],
               gurobi_linear_rows=ext['a'].shape[0], gurobi_bilinear_constraints=len(ext['qc_pairs']),
               gurobi_abs_constraints=len(ext['abs_pairs']), gurobi_max_constraints=len(ext['max_groups']),
               port_eq_rows=lp['a_eq'].shape[0], port_le_rows=lp['a_ub'].shape[0], port_optimal=solved['optimal'],
               port_solver=solved['solver'])
    if num_vars != solved['num_vars'] or not solved['optimal']:
        out['identical'] = False
        return out
    residual_names = ('force_abs_sum_x', 'force_abs_sum_y', 'force_abs_sum_z', 'torque_abs_sum_1', 'torque_abs_sum_2')
    names = ext['names']
    # 1. Variables: same order (checked on the named ones), same bounds, all continuous.
    out['variable_order_equal'] = bool(
        names[lp['eq_obj']] == 'eq_obj'
        and all(names[col] == f'{group}[{b}]' for k, group in enumerate(residual_names)
                for b, col in enumerate(lp['abs_cols'][k * n:(k + 1) * n])))
    out['bounds_equal'] = bool(np.array_equal(ext['lb'], lp['bounds'][:, 0]) and (ext['ub'] >= 1e30).all()
                               and np.isinf(lp['bounds'][:, 1]).all())
    out['all_continuous'] = set(ext['vtypes']) <= {'C'}
    # 2. Objective: linear, minimised, same coefficients.
    out['objective_equal'] = bool(np.array_equal(ext['obj'], lp['c']) and ext['model_sense'] == 1
                                  and ext['obj_con'] == 0.0 and ext['num_qnz'] == 0)
    # 3. Linear rows: every Gurobi row is an equality and equals a port equality row (up to sign), and
    #    every port equality row is one of Gurobi's. Gurobi's surplus rows are repeats.
    out['gurobi_rows_all_equalities'] = set(ext['senses']) <= {'='}
    g_rows, p_rows = _canonical_rows(ext['a'], ext['rhs']), _canonical_rows(lp['a_eq'], lp['b_eq'])
    matched_port, unmatched_gurobi, worst_coef, worst_rhs = set(), 0, 0.0, 0.0
    for pattern, items in g_rows.items():
        candidates = p_rows.get(pattern, [])
        for vals, b, _ in items:
            hit = None
            for p_vals, p_b, p_row in candidates:
                if (np.allclose(vals, p_vals, rtol=1e-12, atol=0.0)
                        and abs(b - p_b) <= 1e-18 + 1e-12 * max(abs(b), abs(p_b))):
                    hit = p_row
                    worst_coef = max(worst_coef, float(np.abs(vals - p_vals).max()) if vals.size else 0.0)
                    worst_rhs = max(worst_rhs, abs(b - p_b))
                    break
            if hit is None:
                unmatched_gurobi += 1
            else:
                matched_port.add(hit)
    out.update(gurobi_rows_without_port_row=unmatched_gurobi,
               port_eq_rows_without_gurobi_row=lp['a_eq'].shape[0] - len(matched_port),
               gurobi_repeated_rows=ext['a'].shape[0] - unmatched_gurobi - len(matched_port),
               matched_rows_max_coefficient_diff=worst_coef, matched_rows_max_rhs_diff=worst_rhs)
    # 4. General constraints: a == |v| <-> the two rows v - a <= 0, -v - a <= 0; m == max(f_k) <-> f_k - m <= 0.
    expected = Counter()
    for res, arg in ext['abs_pairs']:
        expected[((arg, 1.0), (res, -1.0))] += 1
        expected[((arg, -1.0), (res, -1.0))] += 1
    for res, operands, constant in ext['max_groups']:
        for operand in operands:
            expected[((operand, 1.0), (res, -1.0))] += 1
    a_ub = lp['a_ub'].tocsr().copy()
    a_ub.sort_indices()
    actual = Counter()
    for r in range(a_ub.shape[0]):
        lo, hi = a_ub.indptr[r], a_ub.indptr[r + 1]
        entries = {int(c): float(v) for c, v in zip(a_ub.indices[lo:hi], a_ub.data[lo:hi])}
        actual[tuple(sorted(entries.items()))] += 1
    expected_sorted = Counter({tuple(sorted(k)): v for k, v in expected.items()})
    out['inequality_rows_equal_relaxed_abs_and_max'] = bool(actual == expected_sorted and not lp['b_ub'].any())
    out['max_constraints_without_constant'] = all(constant <= -1e30 for _, _, constant in ext['max_groups'])
    out['no_other_general_constraints'] = ext['other_genconstrs'] == 0 and ext['num_sos'] == 0
    out['bilinear_constraints_are_products_equal_zero'] = ext['qcs_are_plain_products_equal_zero']
    out['identical'] = bool(
        out['variable_order_equal'] and out['bounds_equal'] and out['all_continuous'] and out['objective_equal']
        and out['gurobi_rows_all_equalities'] and unmatched_gurobi == 0 and out['port_eq_rows_without_gurobi_row'] == 0
        and out['inequality_rows_equal_relaxed_abs_and_max'] and out['max_constraints_without_constant']
        and out['no_other_general_constraints'] and out['bilinear_constraints_are_products_equal_zero'])
    # 5. The port's optimum, as returned by HiGHS (no projection), in the original model.
    x = solved['solution']
    pairs = ext['qc_pairs']
    out.update(
        port_objective=solved['objective'], objective_in_gurobi_model=float(ext['obj'] @ x),
        vio_linear=float(np.abs(ext['a'] @ x - ext['rhs']).max()) if ext['a'].shape[0] else 0.0,
        vio_bounds=float(max((ext['lb'] - x).max(), 0.0)),
        vio_abs=float(max((abs(x[res] - abs(x[arg])) for res, arg in ext['abs_pairs']), default=0.0)),
        vio_max=float(max((abs(x[res] - max(x[operands])) for res, operands, _ in ext['max_groups']), default=0.0)),
        vio_bilinear_product=float(np.abs(x[pairs[:, 0]] * x[pairs[:, 1]]).max()) if len(pairs) else 0.0,
        vio_bilinear_min=float(np.minimum(x[pairs[:, 0]], x[pairs[:, 1]]).max()) if len(pairs) else 0.0,
        port_max_residual=solved['max_residual'],
        port_max_force_ratio=float(solved['max_f_down'].max() / solved['capacity']) if n else 0.0)
    return out


_G = None


def _init_model():
    global _G
    _init_reference()
    _G = Gurobi()


def _model_one(job):
    kind, payload = job
    if kind == 'reference':
        record = _RECORDS[payload]
        out = model_check(_G, reference_layout(record))
        out.update(index=payload, name=record['file'])
    else:
        name, bricks = payload
        out = model_check(_G, [B(*v) for v in bricks])
        out.update(index=-1, name=name)
    out['set'] = kind
    return out


def run_model(args):
    OUT.mkdir(parents=True, exist_ok=True)
    workers = min(args.workers, MAX_WORKERS)
    _init_reference()
    jobs = [('reference', i) for i in range(len(_RECORDS))[:args.limit or None]]
    small = OUT / 'gurobi_comparison.csv'
    if small.exists() and not args.limit:
        with open(small) as f:
            jobs += [('small', (r['name'], json.loads(r['bricks']))) for r in csv.DictReader(f)
                     if r['category'] != 'capacity_scaled_T']
    rows, t0 = [], time.time()
    with Pool(workers, initializer=_init_model) as pool:
        for row in pool.imap_unordered(_model_one, jobs, chunksize=4):
            rows.append(row)
            if len(rows) % 500 == 0:
                print(f'{len(rows)}/{len(jobs)} models, {time.time() - t0:.0f} s, '
                      f'{sum(not r["identical"] for r in rows)} not identical', flush=True)
    rows.sort(key=lambda r: (r['set'], r['index'], r['name']))
    summary = dict(wall_seconds=time.time() - t0, workers=workers)
    for kind in ('reference', 'small'):
        subset = [r for r in rows if r['set'] == kind]
        if not subset:
            continue
        checked = [r for r in subset if 'vio_linear' in r]
        summary[kind] = dict(
            structures=len(subset), identical=sum(bool(r['identical']) for r in subset),
            not_identical=[r['name'] for r in subset if not r['identical']][:50],
            port_not_optimal=sum(not r['port_optimal'] for r in subset),
            port_solver=dict(Counter(r['port_solver'] for r in subset)),
            num_vars=dict(min=min(r['gurobi_num_vars'] for r in subset), max=max(r['gurobi_num_vars'] for r in subset),
                          median=float(np.median([r['gurobi_num_vars'] for r in subset]))),
            bricks=dict(min=min(r['n_bricks'] for r in subset), max=max(r['n_bricks'] for r in subset)),
            gurobi_linear_rows_total=sum(r['gurobi_linear_rows'] for r in subset),
            gurobi_repeated_rows_total=sum(r.get('gurobi_repeated_rows', 0) for r in checked),
            gurobi_rows_without_port_row_total=sum(r['gurobi_rows_without_port_row'] for r in checked),
            port_eq_rows_without_gurobi_row_total=sum(r['port_eq_rows_without_gurobi_row'] for r in checked),
            bilinear_constraints_total=sum(r['gurobi_bilinear_constraints'] for r in subset),
            abs_constraints_total=sum(r['gurobi_abs_constraints'] for r in subset),
            max_constraints_total=sum(r['gurobi_max_constraints'] for r in subset),
            checks={key: sum(bool(r[key]) for r in checked) for key in (
                'variable_order_equal', 'bounds_equal', 'all_continuous', 'objective_equal',
                'gurobi_rows_all_equalities', 'inequality_rows_equal_relaxed_abs_and_max',
                'max_constraints_without_constant', 'no_other_general_constraints',
                'bilinear_constraints_are_products_equal_zero')},
            matched_rows_max_coefficient_diff=max(r['matched_rows_max_coefficient_diff'] for r in checked),
            matched_rows_max_rhs_diff=max(r['matched_rows_max_rhs_diff'] for r in checked),
            port_optimum_in_original_model={
                key: dict(max=max(r[key] for r in checked), structures_above_1e_9=sum(r[key] > 1e-9 for r in checked),
                          structures_above_1e_12=sum(r[key] > 1e-12 for r in checked),
                          structures_exactly_zero=sum(r[key] == 0 for r in checked))
                for key in ('vio_linear', 'vio_bounds', 'vio_abs', 'vio_max', 'vio_bilinear_product',
                            'vio_bilinear_min')},
            objective_recomputed_max_abs_diff=max(abs(r['objective_in_gurobi_model'] - r['port_objective'])
                                                  for r in checked))
    suffix = f'_limit{args.limit}' if args.limit else ''
    _write_csv(OUT / f'model_equivalence{suffix}.csv', rows)
    (OUT / f'model_equivalence_summary{suffix}.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def run_selfcheck(args):
    """Negative control for `model`: break the port in memory and see that the comparison notices."""
    OUT.mkdir(parents=True, exist_ok=True)
    _init_reference()
    g = Gurobi()
    layouts = [reference_layout(_RECORDS[i]) for i in (5, 300, 1500)]
    results = {}

    def run(label):
        checks = [model_check(g, bricks) for bricks in layouts]
        results[label] = dict(identical=[c['identical'] for c in checks],
                              gurobi_rows_without_port_row=[c['gurobi_rows_without_port_row'] for c in checks],
                              inequality_rows_ok=[c['inequality_rows_equal_relaxed_abs_and_max'] for c in checks],
                              bounds_ok=[c['bounds_equal'] for c in checks])
        print(label, results[label], flush=True)

    counter = [0]
    run('unmodified')
    original = port._THREE_PT
    port._THREE_PT = ((-0.125, 0.125), (0.0, -0.25), (0.125, 0.124))
    run('three_point_offset_0.125_to_0.124')
    port._THREE_PT = original
    original = port._FOUR_PT
    port._FOUR_PT = ((-0.25, 0.0), (0.0, -0.25), (0.25, 0.0), (0.0, 0.2500001))
    run('four_point_offset_plus_1e-7')
    port._FOUR_PT = original
    add_le, add_eq, var = port._LP.add_le, port._LP.add_eq, port._LP.var

    def drop_le(self, terms, rhs=0.0):
        counter[0] += 1
        if counter[0] % 50:
            add_le(self, terms, rhs)

    def scale_eq(self, terms, rhs=0.0):
        counter[0] += 1
        add_eq(self, terms, rhs if counter[0] % 97 else rhs * (1 + 1e-9))

    def shift_lb(self, lb=0.0):
        counter[0] += 1
        return var(self, lb if counter[0] % 1001 else -1e-6)

    port._LP.add_le = drop_le
    run('every_50th_inequality_row_dropped')
    port._LP.add_le = add_le
    port._LP.add_eq = scale_eq
    run('every_97th_rhs_times_1_plus_1e-9')  # rows with a zero right-hand side are unaffected
    port._LP.add_eq = add_eq
    port._LP.var = shift_lb
    run('every_1001st_lower_bound_minus_1e-6')
    port._LP.var = var
    run('unmodified_again')
    (OUT / 'model_equivalence_selfcheck.json').write_text(json.dumps(results, indent=2))


# --------------------------------------------------------------------------------------------
# Reference layouts
# --------------------------------------------------------------------------------------------

_RECORDS = None


def _init_reference():
    global _RECORDS
    logging.getLogger().setLevel(logging.ERROR)  # the port warns when a fallback solve is used; it is recorded
    _RECORDS = [json.loads(line) for line in (REPO / 'data' / 'prepared' / 'val.jsonl').read_text().splitlines()]


def _reference_one(job):
    index, residual_tol, check = job
    record = _RECORDS[index]
    bricks = reference_layout(record)
    start = time.perf_counter()
    report = port.analyze_bricks(bricks, residual_tol=residual_tol, check_uniqueness=check)
    seconds = time.perf_counter() - start
    scores = report.pop('brick_scores')
    report.pop('floating_bricks')
    report.update(index=index, file=record['file'], structure_id=record['structure_id'],
                  category_id=record['category_id'], seconds=seconds, residual_tol=residual_tol,
                  unstable_bricks=None if scores is None else int(sum(s >= 1 for s in scores)))
    return report


def _reference_ipm(index):
    """Second opinion on a failing layout: the same LP with the HiGHS interior point method."""
    record = _RECORDS[index]
    bricks = reference_layout(record)
    try:
        solved = port.solve_stability(port.bricks_to_json(bricks), method='highs-ipm', fallbacks=())
    except Exception as error:  # e.g. a layout the model cannot be built for
        return dict(index=index, ipm_optimal=False, ipm_error=repr(error))
    if not solved['optimal']:
        return dict(index=index, ipm_optimal=False)
    return dict(index=index, ipm_optimal=True, ipm_objective=solved['objective'],
                ipm_max_residual=solved['max_residual'],
                ipm_max_force_ratio=float(solved['max_f_down'].max() / solved['capacity']),
                ipm_stable=bool(solved['brick_scores'].max() < 1))


def _stable_at(row, tol):
    return bool(row['solved'] and row['optimal'] and not row['has_floating_bricks'] and not row['has_collisions']
                and not row['has_out_of_bounds'] and row['max_force_ratio'] < 1 and row['max_residual'] <= tol)


def _reference_summary(rows, tol):
    n = len(rows)
    failed = [r for r in rows if not r['stable']]
    reasons = Counter()
    for r in failed:
        tags = []
        if r['has_out_of_bounds']:
            tags.append('out_of_bounds')
        if r['has_collisions']:
            tags.append('collisions')
        if r['has_floating_bricks']:
            tags.append('floating')
        if r['solved'] and not r['optimal']:
            tags.append('solver_status')
        if r['solved'] and r['optimal']:
            if r['max_residual'] > tol:
                tags.append('residual_above_tolerance')
            if r['max_force_ratio'] >= 1:
                tags.append('min_c<=0')
        reasons['+'.join(tags) or 'unknown'] += 1
    solved = [r for r in rows if r['solved'] and r['optimal']]
    positive = sorted(r['max_residual'] for r in solved if r['max_residual'] > 0)
    return dict(
        structures=n, stable=n - len(failed), stable_pct=100 * (n - len(failed)) / n, unstable=len(failed),
        failure_breakdown=dict(reasons),
        floating=sum(bool(r['has_floating_bricks']) for r in rows),
        collisions=sum(bool(r['has_collisions']) for r in rows),
        out_of_bounds=sum(bool(r['has_out_of_bounds']) for r in rows),
        solved=sum(bool(r['solved']) for r in rows), optimal=len(solved),
        solver_used=dict(Counter(r.get('solver') for r in rows)),
        solver_attempts=dict(Counter(r.get('solver_attempts') for r in rows)),
        structures_with_positive_max_residual=len(positive),
        positive_max_residuals_smallest=positive[:10], positive_max_residuals_largest=positive[-10:],
        max_force_ratio_quantiles={q: float(np.quantile([r['max_force_ratio'] for r in solved], float(q)))
                                   for q in ('0.5', '0.9', '0.99', '0.999', '1.0')},
        structures_force_ratio_above={str(t): sum(r['max_force_ratio'] >= t for r in solved)
                                      for t in (0.5, 0.9, 0.99, 1.0)},
        structures_force_bound_below_1=sum(r['force_ratio_bound'] < 1 for r in solved),
        max_complementarity_violation=max(r['max_complementarity_violation'] for r in solved),
        max_infeasibility=max(r['max_infeasibility'] for r in solved),
        bricks_total=sum(r['n_bricks'] for r in rows),
        tolerance_sweep={f'{t:g}': dict(stable=sum(_stable_at(r, t) for r in rows),
                                        stable_pct=100 * sum(_stable_at(r, t) for r in rows) / n) for t in SWEEP},
        sweep_consistent_with_port_at_default=sum(_stable_at(r, tol) == r['stable'] for r in rows),
        sweep_consistent_with_port_zero_tol=sum(_stable_at(r, 0.0) == r['stable_zero_tol'] for r in rows))


def run_reference(args):
    OUT.mkdir(parents=True, exist_ok=True)
    workers = min(args.workers, MAX_WORKERS)
    _init_reference()
    indices = list(range(len(_RECORDS)))[:args.limit or None]
    tol = port.RESIDUAL_TOL
    t0 = time.time()
    rows = []
    with Pool(workers, initializer=_init_reference) as pool:
        for row in pool.imap_unordered(_reference_one, [(i, tol, False) for i in indices], chunksize=2):
            rows.append(row)
            if len(rows) % 250 == 0:
                print(f'{len(rows)}/{len(indices)} layouts, {time.time() - t0:.0f} s, '
                      f'{sum(not r["stable"] for r in rows)} not stable', flush=True)
        rows.sort(key=lambda r: r['index'])
        wall = time.time() - t0
        summary = _reference_summary(rows, tol)
        summary.update(residual_tol=tol, workers=workers, wall_seconds=wall,
                       in_worker_ms=dict(median=1000 * float(np.median([r['seconds'] for r in rows])),
                                         mean=1000 * float(np.mean([r['seconds'] for r in rows])),
                                         max=1000 * float(np.max([r['seconds'] for r in rows]))))
        # Failing layouts: would another optimal force distribution give the other verdict, and what
        # does a second algorithm return?
        failed = [r['index'] for r in rows if not r['stable']]
        details = {r['index']: r for r in pool.imap_unordered(_reference_one, [(i, tol, True) for i in failed])}
        ipm = {r['index']: r for r in pool.imap_unordered(_reference_ipm, failed)}
        summary['failed_layouts'] = [
            dict(index=i, file=details[i]['file'], n_bricks=details[i]['n_bricks'],
                 max_residual=details[i].get('max_residual'), max_force_ratio=details[i].get('max_force_ratio'),
                 force_ratio_bound=details[i].get('force_ratio_bound'), unstable_bricks=details[i]['unstable_bricks'],
                 floating=details[i]['has_floating_bricks'], solver=details[i].get('solver'),
                 verdict_unique=details[i].get('verdict_unique'),
                 verdict_unique_reason=details[i].get('verdict_unique_reason'),
                 verdict_unique_force_ratio=details[i].get('verdict_unique_force_ratio'),
                 **{k: v for k, v in ipm[i].items() if k != 'index'}) for i in failed]
        # The sweep above is computed from max_residual and max_force_ratio of the default run. Confirm
        # it by really running the port at every tolerance on the layouts where it could matter (a
        # positive residual or a non-default solver) and on 40 others.
        rng = np.random.default_rng(0)
        sensitive = [r['index'] for r in rows if r['solved'] and (not r['optimal'] or r['max_residual'] > 0
                                                                 or r['solver_attempts'] > 1)]
        rest = sorted(set(indices) - set(sensitive))
        others = [int(i) for i in rng.choice(rest, size=min(40, len(rest)), replace=False)] if rest else []
        by_index = {r['index']: r for r in rows}
        mismatches, checked = [], 0
        jobs = [(i, t, False) for i in sensitive + others for t in SWEEP]
        for r in pool.imap_unordered(_reference_one, jobs, chunksize=4):
            checked += 1
            if r['stable'] != _stable_at(by_index[r['index']], r['residual_tol']):
                mismatches.append((r['index'], r['residual_tol'], r['stable']))
        summary['sweep_rerun_check'] = dict(layouts=len(sensitive) + len(others), sensitive_layouts=len(sensitive),
                                            runs=checked, mismatches=mismatches)
    suffix = f'_limit{args.limit}' if args.limit else ''
    _write_csv(OUT / f'reference_per_structure{suffix}.csv', rows)
    (OUT / f'reference_summary{suffix}.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def _uniqueness_one(job):
    index, max_lps = job
    record = _RECORDS[index]
    report = port.analyze_bricks(reference_layout(record), check_uniqueness=True, uniqueness_max_lps=max_lps)
    return dict(index=index, file=record['file'], n_bricks=report['n_bricks'], stable=report['stable'],
                max_force_ratio=report.get('max_force_ratio'), force_ratio_bound=report.get('force_ratio_bound'),
                verdict_unique=report['verdict_unique'], reason=report.get('verdict_unique_reason'),
                other_optimum_force_ratio=report.get('verdict_unique_force_ratio'),
                lps=report.get('verdict_unique_lps'), seconds=report.get('verdict_unique_seconds'))


def run_uniqueness(args):
    """Does the verdict of a reference layout depend on which optimal force distribution the solver returns?

    Uses the port's own diagnostic `verdict_is_unique` (extra LPs over the optimal face). With --max-lps the
    search for a flipping optimum of a stable layout stops after that many LPs and the layout counts as
    undetermined, so the number of non-unique stable verdicts is a lower bound.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    workers = min(args.workers, MAX_WORKERS)
    _init_reference()
    indices = list(range(len(_RECORDS)))[:args.limit or None]
    rows, t0 = [], time.time()
    with Pool(workers, initializer=_init_reference) as pool:
        for row in pool.imap_unordered(_uniqueness_one, [(i, args.max_lps) for i in indices]):
            rows.append(row)
            if len(rows) % 250 == 0:
                print(f'{len(rows)}/{len(indices)} layouts, {time.time() - t0:.0f} s', flush=True)
    rows.sort(key=lambda r: r['index'])
    summary = dict(structures=len(rows), max_lps=args.max_lps, wall_seconds=time.time() - t0)
    for label, flag in (('stable', True), ('unstable', False)):
        subset = [r for r in rows if r['stable'] == flag]
        summary[label] = dict(
            structures=len(subset), verdict_unique=sum(r['verdict_unique'] is True for r in subset),
            verdict_not_unique=sum(r['verdict_unique'] is False for r in subset),
            undetermined=sum(r['verdict_unique'] is None for r in subset),
            reasons=dict(Counter(re.sub(r'[0-9.e+-]{3,}', '#', r['reason'] or '') for r in subset)),
            not_unique=[r for r in subset if r['verdict_unique'] is False])
    suffix = f'_limit{args.limit}' if args.limit else ''
    _write_csv(OUT / f'reference_verdict_uniqueness{suffix}.csv', rows)
    (OUT / f'reference_verdict_uniqueness_summary{suffix}.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def run_timing(args):
    """One process, one layout at a time."""
    OUT.mkdir(parents=True, exist_ok=True)
    _init_reference()
    indices = list(range(len(_RECORDS)))[:args.limit or None]
    tol = port.RESIDUAL_TOL
    rows = []
    t0 = time.time()
    for n, index in enumerate(indices, 1):
        r = _reference_one((index, tol, False))
        rows.append(dict(index=index, file=r['file'], n_bricks=r['n_bricks'], num_vars=r['num_vars'],
                         stable=r['stable'], seconds=r['seconds'], solve_seconds=r['solve_seconds'],
                         solver=r.get('solver'), solver_attempts=r.get('solver_attempts'),
                         max_residual=r.get('max_residual'), max_force_ratio=r.get('max_force_ratio'),
                         objective=r.get('objective')))
        if n % 250 == 0:
            print(f'{n}/{len(indices)} layouts, {time.time() - t0:.0f} s', flush=True)
    seconds = np.array([r['seconds'] for r in rows])
    solve = np.array([r['solve_seconds'] for r in rows])
    first_try = np.array([r['solver_attempts'] == 1 for r in rows])
    summary = dict(structures=len(rows), processes=1, wall_seconds=time.time() - t0,
                   ms_median=1000 * float(np.median(seconds)), ms_mean=1000 * float(seconds.mean()),
                   ms_p90=1000 * float(np.quantile(seconds, 0.9)), ms_p99=1000 * float(np.quantile(seconds, 0.99)),
                   ms_max=1000 * float(seconds.max()), slowest_file=rows[int(seconds.argmax())]['file'],
                   solve_ms_median=1000 * float(np.median(solve)), solve_ms_mean=1000 * float(solve.mean()),
                   layouts_needing_fallback_solver=int((~first_try).sum()),
                   ms_mean_without_fallback_layouts=1000 * float(seconds[first_try].mean()),
                   stable=sum(bool(r['stable']) for r in rows),
                   note='seconds = analyze_bricks (conversion, pre-checks, LP build, solve, scoring); '
                        'loading the sample is excluded')
    parallel = OUT / 'reference_per_structure.csv'
    if parallel.exists() and not args.limit:
        with open(parallel) as f:
            other = {int(r['index']): r for r in csv.DictReader(f)}
        summary['verdicts_equal_to_parallel_run'] = sum(str(r['stable']) == other[r['index']]['stable'] for r in rows)
        summary['objectives_identical_to_parallel_run'] = sum(
            other[r['index']]['objective'] not in ('', None) and float(other[r['index']]['objective']) == r['objective']
            for r in rows)
    suffix = f'_limit{args.limit}' if args.limit else ''
    _write_csv(OUT / f'timing_single_process{suffix}.csv', rows)
    (OUT / f'timing_summary{suffix}.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('gurobi')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--random', type=int, default=400, help='random structures to offer')
    p.add_argument('--layout-stride', type=int, default=12, help='cut pieces from every n-th validation layout')
    p.add_argument('--packer-pieces', type=int, default=150, help='reference pieces handed to the packers')
    p.add_argument('--cap-per-category', type=json.loads, default={},
                   help='JSON, category -> largest number of structures to compare, e.g. {"random": 100}')
    p.set_defaults(run=run_gurobi, capacity_structures=25)
    p = sub.add_parser('model')
    p.add_argument('--workers', type=int, default=MAX_WORKERS)
    p.add_argument('--limit', type=int, default=0, help='smoke test: first N reference layouts only')
    p.set_defaults(run=run_model)
    p = sub.add_parser('selfcheck')
    p.set_defaults(run=run_selfcheck)
    p = sub.add_parser('reference')
    p.add_argument('--workers', type=int, default=MAX_WORKERS)
    p.add_argument('--limit', type=int, default=0, help='smoke test: first N layouts')
    p.set_defaults(run=run_reference)
    p = sub.add_parser('uniqueness')
    p.add_argument('--workers', type=int, default=MAX_WORKERS)
    p.add_argument('--max-lps', type=int, default=25)
    p.add_argument('--limit', type=int, default=0, help='smoke test: first N layouts')
    p.set_defaults(run=run_uniqueness)
    p = sub.add_parser('timing')
    p.add_argument('--limit', type=int, default=0, help='smoke test: first N layouts')
    p.set_defaults(run=run_timing)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
