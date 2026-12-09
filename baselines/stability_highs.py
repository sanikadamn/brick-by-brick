"""BrickGPT's physics stability analysis, solved with the open-source HiGHS LP solver.

This is a port of `stability_score` from
third_party/mesh2brick/mesh2brick/stability_analysis/stability_analysis.py (vendored, unmodified),
which needs a full Gurobi licence for structures of realistic size. The port builds the same
optimisation problem (same variables, bounds, force and torque balance rows, constants and
`StabilityConfig` defaults) and hands it to HiGHS through `scipy.optimize.linprog`.

Model (per brick): unknown contact forces at every stud connection and every side contact; the
five equilibrium residuals force x/y/z and torque 1/2 about the brick centre; minimise

    sum_bricks (|Fx| + |Fy| + |Fz| + |T1| + |T2|)                 "eq_obj"
    + alpha * sum_bricks max_k f_down[k]                          "sum_brick_max_f_down"
    + beta  * sum_contacts f_down[k]                              "sum_f_up"

A brick scores 1 (unstable) when one of its residuals is non-zero or one of its stud friction
forces reaches the capacity T; otherwise its score is (largest friction force) / T.

How the three non-linear pieces of the Gurobi model become a linear program
---------------------------------------------------------------------------
1. `a == gp.abs_(v)` (five per brick) becomes `a >= v` and `a >= -v`. Every `a` enters the
   objective through `eq_obj` with weight +1 in every code path, so it is pushed down onto |v|
   and the relaxation is tight at any optimum.
2. `m == gp.max_(f_down[k] ...)` (one per brick that has a bottom connection) becomes
   `m >= f_down[k]` for each k. `m` enters the objective with weight `alpha` whenever any
   `f_down` exists (`len(sum_f_list) > 0`), which is exactly when a max constraint exists, so
   with alpha > 0 the relaxation is tight. With alpha == 0 it may be slack, which is harmless
   because `m` is never read back: scores use the `f_down` values themselves. Bricks without a
   bottom connection have no max constraint in the original either; their `m` is a free
   variable with lower bound 0 and is simply driven to 0.
3. NOT covered by abs/max: the original also has one bilinear complementarity constraint per
   stud contact point, `n_down[k] * f_up[k] == 0` and `n_up[k] * f_down[k] == 0` (a contact
   point either pulls or pushes). These make the Gurobi model a non-convex QCP. They are
   dropped here, and that is exact, not an approximation: at a contact point the friction
   force f and the normal force n enter every force and torque row with the same lever arm and
   opposite sign, so only f - n matters for equilibrium. Subtracting min(f, n) from both
   keeps every linear constraint satisfied, leaves all residuals unchanged, cannot raise any
   per-brick max and lowers the objective by beta * min(f, n). Hence the LP optimum equals the
   optimum of the original problem, and for beta > 0 every LP optimum already satisfies the
   complementarity. To be robust to solver tolerances (beta is only 1e-6), that projection,
   f_down[k] - min(f_down[k], n_up[k]), is applied before scoring and the largest amount
   removed is reported as `max_complementarity_violation`.

alpha < 0 or beta < 0 would make the relaxations invalid and is rejected. The scores are only
meaningful with alpha > 0 and beta > 0 (the defaults). With alpha == 0 and beta == 0 nothing in
the objective limits the friction forces (a large f_down at one contact point can be balanced
by n_up at another), so scores and verdict are arbitrary, in the original as much as here:
on 44 random 2-4 brick structures the objectives of Gurobi and this port were equal on all 44
while the per-brick scores differed on 33. That configuration is accepted, as in the original,
but logged with a warning.

Other deliberate differences from the Gurobi model, none of which changes the feasible set or
the objective:
* Each action/reaction equality (`top_x_pos == bottom_x_neg` of the brick above, `f_up[k] ==
  f_down[k]`, `external_x_pos == external_x_neg` of the neighbour, ...) is written twice in the
  original, once from each of the two bricks. The duplicate row is omitted.
* The "brick is unstable when residual > 0" test becomes "residual > RESIDUAL_TOL", see below.
* `num_constr` in the return value counts the rows of this LP, not Gurobi's NumConstrs.
* When HiGHS does not end optimal, the same LP is retried with other solver settings before the
  original's "all scores 1" fallback is used (SOLVER_FALLBACKS; the dual simplex stalled on one
  of 743 validation reference layouts). The original has no retry.
* Brick ids "0", "1" and "13" raise a ValueError. The original skips them in every loop (no
  contact variables, no balance rows, score 0) and then fails with a KeyError as soon as such
  a brick touches another one. They are not in the vendored brick library, so this can only be
  reached with a custom `brick_library`.

What is unique at the optimum and what is not
---------------------------------------------
The objective value is unique. The per-brick scores are NOT: the objective fixes only the sum
over bricks of each brick's largest f_down (alpha term) and the total f_down (beta term). When
several bricks form parallel load paths, any split of the load between them is equally optimal,
and the score reports whichever optimal force distribution the solver returns. This is a
property of the original model, reproduced here, not an effect of the linearisation. Measured:
* Unmodified Gurobi model against this port on a 4-brick structure (1x1 pillars at (0,0,0) and
  (0,1,0), a 6x2 arm on them, an 8x1 on its tip): scores [0, 0.3205, 0.4406, 0.0985] against
  [0.1584, 0.1621, 0.4406, 0.0985] at the same objective 8.4451159450e-04.
* HiGHS dual simplex against HiGHS interior point on 101 validation reference layouts: equal
  objectives (1e-13 relative), per-brick scores differing on 16 of them, by up to 0.23.
* The stable/unstable verdict can depend on it. On a constructed 12-brick structure (two 1x1
  pillars, two 1x8 arms, eight 1x4 stacked across the tips) highs-ds returns a largest score of
  0.538 (stable) and highs-ipm 1.043 (unstable) at the same objective 2.051739809e-03.
* It happens on dataset layouts that sit at the friction capacity. Validation reference layout
  samples/018683.npz (index 1657 of val.jsonl, 105 bricks): highs-ds returns a largest
  f_down / T of 1.0477 on one brick (unstable), highs-ipm 0.9984 (stable), both with objective
  9.3606993580061e-03 and zero residuals; over the optimal face the largest f_down / T can be
  anything from 0.9924 to at least 1.07. It was the only such case among 303 validation
  layouts (101 each of reference, greedy and brickgpt_connectivity, every 30th from index 7).
* Which bricks carry the residual of an unstable structure is equally solver-dependent.
Consequences: (1) `method` stays fixed at 'highs-ds'; do not switch solver or algorithm for
speed without re-checking verdicts. (2) A comparison with Gurobi has to be made on quantities
that are unique, the objective value and the structure-level verdict; per-brick agreement is
only descriptive. (3) `solve_stability` returns `force_bound`, an upper bound on any f_down at
any optimum; when it is below T no optimal force distribution reaches the friction capacity.
(4) `verdict_is_unique` (opt-in, extra LPs) checks exactly whether another optimum would give
the opposite verdict. The verdict itself is always the one of the returned optimum, as in the
original; the check only reports.

Expected differences from Gurobi as it is run by the original (seen on small structures that
fit the size-limited licence, which for this non-convex model means at most 200 variables):
* Gurobi's default FeasibilityTol and OptimalityTol of 1e-6 are of the order of the torque rows
  (1e-5 N m) and of beta, so the objective it reports can be higher or lower than the true
  optimum. Example, 1x1 at (8,8,0), 1x1 at (8,8,1), 2x1 at (8,8,2): default Gurobi reports
  objective 1.9904535e-06 with a constraint violation (MaxVio) of 7.3e-06 and scores the middle
  brick 0; with both tolerances set to 1e-9 it reports 2.9242465e-06 with MaxVio 1.4e-14 and a
  score of 0.00095, which is what HiGHS returns. Compare objectives against Gurobi with
  tightened tolerances. The original, run at defaults, therefore enforces torque balance only
  to about 1e-6 to 1e-5 N m, and this port is slightly stricter on that point.
* Gurobi returns residuals of up to about 1e-9 on bricks that are in equilibrium (seen on 10 of
  360 random structures, at default and at tightened tolerances), which the original's exact
  "> 0" test turns into a score of 1. RESIDUAL_TOL removes that artefact, so the port is more
  lenient there.

Axis convention: upstream indexes voxels [x, y, z]; a brick's h runs along x and w along y. In
this project's brick dictionaries h = size_x, w = size_y, (x, y, z) = anchor_(x, y, z).
"""
import logging
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'third_party' / 'mesh2brick'))

from mesh2brick.data.brick_library import brick_library as BRICK_LIBRARY  # noqa: E402
# Importing the vendored module needs gurobipy to be importable (no licence is used).
from mesh2brick.stability_analysis.stability_analysis import StabilityConfig  # noqa: E402
from mesh2brick.stability_analysis.utils import construct_world_grid, out_boundary  # noqa: E402

logger = logging.getLogger(__name__)

# Feasibility tolerances handed to HiGHS (its default for both is 1e-7, its minimum 1e-10).
# 1e-9 keeps the dual tolerance three orders of magnitude below the smallest objective weight
# (beta = 1e-6) and the primal tolerance one order below RESIDUAL_TOL.
HIGHS_FEASIBILITY_TOL = 1e-9

# A brick is flagged unstable when one of its equilibrium residuals exceeds this value. Force
# residuals are in newtons, torque residuals in newton metres; as in the original, one threshold
# is used for both. The original tests "> 0".
#
# The tolerance exists only to absorb solver noise, so it is set from the solver, as small as
# that allows, and not from pass rates:
# * Solver noise (lower limit). HiGHS is asked for a point that satisfies bounds and rows to
#   HIGHS_FEASIBILITY_TOL = 1e-9. The dual tolerance bounds the objective error, and with it a
#   spurious residual, by 1e-9 times the total movement of the forces, so a spurious residual of
#   some 1e-9, at worst about 1e-8 on a large structure, cannot be excluded in theory. In
#   practice the dual simplex returns a basic solution in which the residual of a balanced brick
#   is exactly 0.0: in 14,000 random thin-column structures the 12,312 non-zero residual entries
#   were all above 1.7e-8, and the smallest is reproduced unchanged at feasibility tolerances
#   1e-7 and 1e-10, so it is not noise. 1e-8 is ten times the requested feasibility tolerance.
# * There is no gap to hide in on the physics side. An earlier version of this comment claimed
#   that genuine residuals cannot be smaller than about 2.6e-6 N m (weight on one stud times the
#   smallest lever arm). That is wrong, because loads partly cancel. LP-optimal residuals that
#   do not move when the solver tolerance (1e-7, 1e-9, 1e-10) is changed go down to 1.7e-8 on a
#   single brick, and whole structures exist whose ONLY violation is that small: 3.822e-7 for
#   eight 1x1 bricks stacked at (9,9,0..7) with a 1x8 across the top at (9,6,8), and 4.954e-8
#   for seven 1x1 at (9,9,0..6), a 2x2 at (9,8,7), a 1x4 (size_y 4) at (10,8,6) and a 4x2
#   (size_x 4) at (7,8,8), identical with highs-ds and highs-ipm. Each is unstable under the
#   original's "> 0" rule. A tolerance of 1e-7 calls the second one stable; 1e-8 does not. The
#   margin of 1e-8 over the smallest residual found is only a factor of 1.7, and smaller genuine
#   residuals presumably exist, so the choice follows the solver side: the smallest value that
#   still leaves a factor of ten over the feasibility tolerance.
# * On dataset layouts the value did not matter in the sample checked: on 303 validation layouts
#   (101 each of reference, greedy, brickgpt_connectivity) the stable counts are the same for
#   every tolerance in {0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4}, and no residual entry lies in
#   (0, 1e-8]; the smallest non-zero entry is 9.0e-7.
# * `analyze_bricks` also returns `stable_zero_tol`, the verdict under the exact "> 0" rule, and
#   `max_residual`, so that the sensitivity to this value can be reported for any run.
# The reasoning is for basic solutions (highs-ds, or highs-ipm as run by scipy, which returned
# the same exact zeros in the checks above). An interior point solution without crossover would
# carry residual noise of the order of its own tolerances.
RESIDUAL_TOL = 1e-8

# What to try, in this order, when the first solve does not end optimal: (method, feasibility
# tolerance or None for the caller's). Needed because the HiGHS dual simplex can stall on this
# degenerate LP: on validation reference layout samples/023957.npz (index 2143, 226 bricks,
# 16,615 variables) highs-ds runs into the 1,000,000 iteration limit after about 50 s at
# feasibility tolerances 1e-9 and 1e-8, while it solves in 0.5 s at 1e-10 (6,182 iterations), in
# 3 s at 1e-7, and highs-ipm solves in 0.5 s, all three with objective 1.8518691989583e-05 and a
# largest f_down / T below 0.01. Without a retry that plainly stable layout would get the
# original's "not optimal" fallback of all ones. A retry solves the same LP, so the optimum and
# everything that is unique at the optimum are unchanged; the result records which attempt
# succeeded (`solver`, `attempts`). Pass `fallbacks=()` to switch this off.
SOLVER_FALLBACKS = (('highs-ds', 1e-10), ('highs-ipm', None))

# Brick ids the original skips in all four of its loops; see the module docstring.
_SKIPPED_BRICK_IDS = ('0', '1', '13')

# Contact points of one stud connection: (offset along y, offset along x) in stud units,
# relative to the stud centre. Four points when the upper brick is 1 stud wide, else three.
_FOUR_PT = ((-0.25, 0.0), (0.0, -0.25), (0.25, 0.0), (0.0, 0.25))
_THREE_PT = ((-0.125, 0.125), (0.0, -0.25), (0.125, 0.125))


class _LP:
    """Minimal sparse LP builder: columns are ints, rows are lists of (column, coefficient)."""

    def __init__(self):
        self.lb = []
        self.eq = ([], [], [])
        self.eq_rhs = []
        self.le = ([], [], [])
        self.le_rhs = []

    def var(self, lb=0.0):
        self.lb.append(lb)
        return len(self.lb) - 1

    def vars(self, n, lb=0.0):
        start = len(self.lb)
        self.lb.extend([lb] * n)
        return range(start, start + n)

    def _row(self, store, rhs_store, terms, rhs):
        rows, cols, vals = store
        row = len(rhs_store)
        for col, val in terms:
            rows.append(row)
            cols.append(col)
            vals.append(val)
        rhs_store.append(rhs)

    def add_eq(self, terms, rhs=0.0):
        """sum(coef * x[col]) == rhs"""
        self._row(self.eq, self.eq_rhs, terms, rhs)

    def add_le(self, terms, rhs=0.0):
        """sum(coef * x[col]) <= rhs"""
        self._row(self.le, self.le_rhs, terms, rhs)

    def matrices(self):
        n = len(self.lb)

        def build(store, rhs):
            rows, cols, vals = store
            return sparse.csr_matrix((vals, (rows, cols)), shape=(len(rhs), n)), np.asarray(rhs, dtype=float)

        return build(self.eq, self.eq_rhs), build(self.le, self.le_rhs)


def _dims(brick, brick_library):
    brick_id = str(brick['brick_id'])
    if brick['ori'] == 0:
        return brick_library[brick_id]['height'], brick_library[brick_id]['width']
    return brick_library[brick_id]['width'], brick_library[brick_id]['height']


def solve_stability(brick_structure, brick_library=BRICK_LIBRARY, cfg=None, residual_tol=RESIDUAL_TOL,
                    feasibility_tol=HIGHS_FEASIBILITY_TOL, method='highs-ds', fallbacks=SOLVER_FALLBACKS):
    """Build and solve the stability LP. Returns a dict with voxel scores and diagnostics.

    `brick_structure` is upstream's JSON form: {"1": {brick_id, x, y, z, ori}, "2": ...} with
    keys "1".."n". The structure must be free of collisions and inside `cfg.world_dimension`.

    Keep `method` at 'highs-ds'. Per-brick scores are one optimal force distribution, not a
    unique quantity, and another algorithm can return a different one (module docstring).
    `fallbacks` are only used when that solve does not end optimal (see SOLVER_FALLBACKS); when
    every attempt fails, all scores are 1 as in the original.
    """
    cfg = StabilityConfig() if cfg is None else cfg
    g_ = cfg.g  # N/kg
    T_ = cfg.T / 1000 * g_  # N
    brick_unit_height = cfg.brick_unit_height
    brick_unit_length = cfg.brick_unit_length
    world_dim = cfg.world_dimension
    alpha = cfg.alpha
    beta = cfg.beta
    if alpha < 0 or beta < 0:
        raise ValueError('alpha and beta must be non-negative for the LP reformulation to be valid')
    if alpha == 0 and beta == 0:
        logger.warning('alpha == 0 and beta == 0: nothing limits the friction forces, so the scores and the '
                       'verdict are arbitrary (in the original model as well)')
    for key, brick in brick_structure.items():
        if str(brick['brick_id']) in _SKIPPED_BRICK_IDS:
            raise ValueError(f'Brick {key} has id {brick["brick_id"]}, which the original analysis skips; '
                             'not supported by this port')

    world_grid = construct_world_grid(brick_structure, world_dim, brick_library)
    n_bricks = len(brick_structure)
    t_start = time.time()

    lp = _LP()
    big_num = 100 * n_bricks

    # Variables, in the order of the original. Gurobi's default lower bound is 0, upper +inf.
    force_sum_x_pos = lp.vars(n_bricks, -big_num)
    force_sum_x_neg = lp.vars(n_bricks, -big_num)
    force_sum_x = lp.vars(n_bricks, -big_num)
    force_sum_y_pos = lp.vars(n_bricks, -big_num)
    force_sum_y_neg = lp.vars(n_bricks, -big_num)
    force_sum_y = lp.vars(n_bricks, -big_num)
    force_sum_z_pos = lp.vars(n_bricks, -big_num)
    force_sum_z_neg = lp.vars(n_bricks, -big_num)
    force_sum_z = lp.vars(n_bricks, -big_num)
    torque_sum_1_pos = lp.vars(n_bricks, -big_num)
    torque_sum_1_neg = lp.vars(n_bricks, -big_num)
    torque_sum_1 = lp.vars(n_bricks, -big_num)
    torque_sum_2_pos = lp.vars(n_bricks, -big_num)
    torque_sum_2_neg = lp.vars(n_bricks, -big_num)
    torque_sum_2 = lp.vars(n_bricks, -big_num)
    force_abs_sum_x = lp.vars(n_bricks)
    force_abs_sum_y = lp.vars(n_bricks)
    force_abs_sum_z = lp.vars(n_bricks)
    torque_abs_sum_1 = lp.vars(n_bricks)
    torque_abs_sum_2 = lp.vars(n_bricks)
    brick_max_f_down = lp.vars(n_bricks)

    # Upstream skips brick ids 0, 1 and 13; those were rejected above, so every brick is modelled.
    bricks = []
    for key, brick in brick_structure.items():
        h, w = _dims(brick, brick_library)
        bricks.append((int(key) - 1, brick['x'], brick['y'], brick['z'], h, w,
                       brick_library[str(brick['brick_id'])]['mass'] * g_))

    # Pass 1: side contacts with adjacent bricks on the same layer.
    force_dict = {}
    for _, brick_x, brick_y, brick_z, h, w, _ in bricks:
        four_pt_connections = 1 if min(w, h) < 2 else 0
        for x in range(brick_x, brick_x + h):
            for y in range(brick_y, brick_y + w):
                entry = force_dict.setdefault((x, y, brick_z), {})
                entry['four_pt_connection'] = four_pt_connections
                if (out_boundary([x - 1, y], brick_x, brick_y, h, w) and x - 1 >= 0
                        and world_grid[x - 1, y, brick_z] == 1):
                    entry['external_x_pos'] = lp.var()
                if (out_boundary([x + 1, y], brick_x, brick_y, h, w) and x + 1 < world_dim[0]
                        and world_grid[x + 1, y, brick_z] == 1):
                    entry['external_x_neg'] = lp.var()
                if (out_boundary([x, y - 1], brick_x, brick_y, h, w) and y - 1 >= 0
                        and world_grid[x, y - 1, brick_z] == 1):
                    entry['external_y_pos'] = lp.var()
                if (out_boundary([x, y + 1], brick_x, brick_y, h, w) and y + 1 < world_dim[1]
                        and world_grid[x, y + 1, brick_z] == 1):
                    entry['external_y_neg'] = lp.var()

    # Pass 2: stud connections above and below every occupied voxel.
    for _, brick_x, brick_y, brick_z, h, w, _ in bricks:
        k = brick_z
        for i in range(brick_x, brick_x + h):
            for j in range(brick_y, brick_y + w):
                entry = force_dict[(i, j, k)]
                if k < world_dim[2] - 1 and world_grid[i, j, k + 1] != 0:  # top knob is connected
                    n_points = 4 if force_dict[(i, j, k + 1)]['four_pt_connection'] == 1 else 3
                    entry['top_x_pos'] = lp.var()
                    entry['top_x_neg'] = lp.var()
                    entry['top_y_pos'] = lp.var()
                    entry['top_y_neg'] = lp.var()
                    entry['f_up'] = lp.vars(n_points)
                    entry['n_down'] = lp.vars(n_points)
                if k == 0 or world_grid[i, j, k - 1] != 0:  # bottom cavity is connected (or ground)
                    n_points = 4 if entry['four_pt_connection'] == 1 else 3
                    entry['bottom_x_pos'] = lp.var()
                    entry['bottom_x_neg'] = lp.var()
                    entry['bottom_y_pos'] = lp.var()
                    entry['bottom_y_neg'] = lp.var()
                    entry['f_down'] = lp.vars(n_points)
                    entry['n_up'] = lp.vars(n_points)

    # Pass 3: constraints.
    half_height = brick_unit_height / 2
    sum_f_list = []
    f_down_cols, n_up_cols, f_down_brick = [], [], []
    for index, brick_x, brick_y, brick_z, h, w, brick_weight in bricks:
        center_x = brick_x + (h - 1) / 2
        center_y = brick_y + (w - 1) / 2
        sum_x_pos, sum_x_neg, sum_y_pos, sum_y_neg, sum_z_pos, sum_z_neg = [], [], [], [], [], []
        torque1_pos, torque1_neg, torque2_pos, torque2_neg = [], [], [], []
        torque1_neg_const = 0.0
        torque2_pos_const = 0.0
        brick_f_down = []
        for i in range(brick_x, brick_x + h):
            for j in range(brick_y, brick_y + w):
                entry = force_dict[(i, j, brick_z)]

                # Horizontal presses from adjacent bricks. The action/reaction equality is added
                # once per contact (from the *_pos side); the original adds it from both sides.
                if 'external_x_pos' in entry:
                    var = entry['external_x_pos']
                    lp.add_eq([(var, 1.0), (force_dict[(i - 1, j, brick_z)]['external_x_neg'], -1.0)])
                    sum_x_pos.append((var, 1.0))
                    torque2_neg.append((var, half_height))
                if 'external_x_neg' in entry:
                    var = entry['external_x_neg']
                    sum_x_neg.append((var, 1.0))
                    torque2_pos.append((var, half_height))
                if 'external_y_pos' in entry:
                    var = entry['external_y_pos']
                    lp.add_eq([(var, 1.0), (force_dict[(i, j - 1, brick_z)]['external_y_neg'], -1.0)])
                    sum_y_pos.append((var, 1.0))
                    torque1_pos.append((var, half_height))
                if 'external_y_neg' in entry:
                    var = entry['external_y_neg']
                    sum_y_neg.append((var, 1.0))
                    torque1_neg.append((var, half_height))

                # Top knob is connected. All action/reaction equalities of a stud connection are
                # added here, from the lower brick; the original repeats them from the upper one.
                if 'f_up' in entry:
                    top = force_dict[(i, j, brick_z + 1)]
                    sum_x_pos.append((entry['top_x_pos'], 1.0))
                    sum_x_neg.append((entry['top_x_neg'], 1.0))
                    sum_y_pos.append((entry['top_y_pos'], 1.0))
                    sum_y_neg.append((entry['top_y_neg'], 1.0))
                    lp.add_eq([(entry['top_x_pos'], 1.0), (top['bottom_x_neg'], -1.0)])
                    lp.add_eq([(entry['top_x_neg'], 1.0), (top['bottom_x_pos'], -1.0)])
                    lp.add_eq([(entry['top_y_pos'], 1.0), (top['bottom_y_neg'], -1.0)])
                    lp.add_eq([(entry['top_y_neg'], 1.0), (top['bottom_y_pos'], -1.0)])
                    torque1_pos.append((entry['top_y_neg'], half_height))
                    torque1_neg.append((entry['top_y_pos'], half_height))
                    torque2_pos.append((entry['top_x_pos'], half_height))
                    torque2_neg.append((entry['top_x_neg'], half_height))
                    offsets = _FOUR_PT if top['four_pt_connection'] == 1 else _THREE_PT
                    for k, (dy, dx) in enumerate(offsets):
                        f_up, n_down = entry['f_up'][k], entry['n_down'][k]
                        sum_z_pos.append((f_up, 1.0))
                        sum_z_neg.append((n_down, 1.0))
                        # n_down * f_up == 0 is dropped, see module docstring.
                        lp.add_eq([(f_up, 1.0), (top['f_down'][k], -1.0)])
                        lp.add_eq([(n_down, 1.0), (top['n_up'][k], -1.0)])
                        arm_y = (j - center_y + dy) * brick_unit_length
                        arm_x = (i - center_x + dx) * brick_unit_length
                        torque1_pos.append((f_up, arm_y))
                        torque1_neg.append((n_down, arm_y))
                        torque2_neg.append((f_up, arm_x))
                        torque2_pos.append((n_down, arm_x))

                # Bottom cavity is connected (to a brick, or to the ground at z == 0).
                if 'f_down' in entry:
                    sum_x_pos.append((entry['bottom_x_pos'], 1.0))
                    sum_x_neg.append((entry['bottom_x_neg'], 1.0))
                    sum_y_pos.append((entry['bottom_y_pos'], 1.0))
                    sum_y_neg.append((entry['bottom_y_neg'], 1.0))
                    torque1_pos.append((entry['bottom_y_pos'], half_height))
                    torque1_neg.append((entry['bottom_y_neg'], half_height))
                    torque2_pos.append((entry['bottom_x_neg'], half_height))
                    torque2_neg.append((entry['bottom_x_pos'], half_height))
                    offsets = _FOUR_PT if entry['four_pt_connection'] == 1 else _THREE_PT
                    for k, (dy, dx) in enumerate(offsets):
                        n_up, f_down = entry['n_up'][k], entry['f_down'][k]
                        sum_z_pos.append((n_up, 1.0))
                        sum_z_neg.append((f_down, 1.0))
                        sum_f_list.append(f_down)
                        brick_f_down.append(f_down)
                        # n_up * f_down == 0 is dropped, see module docstring.
                        arm_y = (j - center_y + dy) * brick_unit_length
                        arm_x = (i - center_x + dx) * brick_unit_length
                        torque1_pos.append((n_up, arm_y))
                        torque1_neg.append((f_down, arm_y))
                        torque2_neg.append((n_up, arm_x))
                        torque2_pos.append((f_down, arm_x))
                        f_down_cols.append(f_down)
                        n_up_cols.append(n_up)
                        f_down_brick.append(index)

                # Gravity, spread uniformly over the studs (constant terms of the torque sums).
                torque1_neg_const += (j - center_y) * brick_unit_length * (brick_weight / (h * w))
                torque2_pos_const += (i - center_x) * brick_unit_length * (brick_weight / (h * w))

        def define(var, terms, const=0.0):
            # var == sum(terms) + const
            lp.add_eq([(var, 1.0)] + [(col, -coef) for col, coef in terms if coef != 0.0], const)

        define(force_sum_x_pos[index], sum_x_pos)
        define(force_sum_x_neg[index], sum_x_neg)
        define(force_sum_y_pos[index], sum_y_pos)
        define(force_sum_y_neg[index], sum_y_neg)
        define(force_sum_z_pos[index], sum_z_pos)
        define(force_sum_z_neg[index], sum_z_neg)
        define(force_sum_x[index], [(force_sum_x_pos[index], 1.0), (force_sum_x_neg[index], -1.0)])
        define(force_sum_y[index], [(force_sum_y_pos[index], 1.0), (force_sum_y_neg[index], -1.0)])
        define(force_sum_z[index], [(force_sum_z_pos[index], 1.0), (force_sum_z_neg[index], -1.0)], -brick_weight)
        define(torque_sum_1_pos[index], torque1_pos)
        define(torque_sum_1_neg[index], torque1_neg, torque1_neg_const)
        define(torque_sum_1[index], [(torque_sum_1_pos[index], 1.0), (torque_sum_1_neg[index], -1.0)])
        define(torque_sum_2_pos[index], torque2_pos, torque2_pos_const)
        define(torque_sum_2_neg[index], torque2_neg)
        define(torque_sum_2[index], [(torque_sum_2_pos[index], 1.0), (torque_sum_2_neg[index], -1.0)])

        # a == |v|  ->  v - a <= 0 and -v - a <= 0
        for a, v in ((force_abs_sum_x, force_sum_x), (force_abs_sum_y, force_sum_y),
                     (force_abs_sum_z, force_sum_z), (torque_abs_sum_1, torque_sum_1),
                     (torque_abs_sum_2, torque_sum_2)):
            lp.add_le([(v[index], 1.0), (a[index], -1.0)])
            lp.add_le([(v[index], -1.0), (a[index], -1.0)])
        # m == max_k f_down[k]  ->  f_down[k] - m <= 0
        for f_down in brick_f_down:
            lp.add_le([(f_down, 1.0), (brick_max_f_down[index], -1.0)])

    eq_obj = lp.var()
    lp.add_eq([(eq_obj, 1.0)] + [(col, -1.0) for group in (force_abs_sum_x, force_abs_sum_y, force_abs_sum_z,
                                                           torque_abs_sum_1, torque_abs_sum_2) for col in group])
    objective = {eq_obj: 1.0}
    if len(sum_f_list) > 0:
        sum_f_up = lp.var()
        sum_brick_max_f_down = lp.var()
        lp.add_eq([(sum_f_up, 1.0)] + [(col, -1.0) for col in sum_f_list])
        lp.add_eq([(sum_brick_max_f_down, 1.0)] + [(col, -1.0) for col in brick_max_f_down])
        objective[sum_brick_max_f_down] = alpha
        objective[sum_f_up] = beta

    num_vars = len(lp.lb)
    (a_eq, b_eq), (a_ub, b_ub) = lp.matrices()
    num_constr = a_eq.shape[0] + a_ub.shape[0]
    c = np.zeros(num_vars)
    for col, weight in objective.items():
        c[col] = weight
    bounds = np.column_stack([np.asarray(lp.lb, dtype=float), np.full(num_vars, np.inf)])

    t_solve_start = time.time()
    attempts = [(method, feasibility_tol)]
    for fallback_method, fallback_tol in fallbacks:
        attempt = (fallback_method, feasibility_tol if fallback_tol is None else fallback_tol)
        if attempt not in attempts:
            attempts.append(attempt)
    for n_attempts, (attempt_method, attempt_tol) in enumerate(attempts, 1):
        res = linprog(c, A_ub=a_ub if a_ub.shape[0] else None, b_ub=b_ub if a_ub.shape[0] else None,
                      A_eq=a_eq, b_eq=b_eq, bounds=bounds, method=attempt_method,
                      options=dict(primal_feasibility_tolerance=attempt_tol,
                                   dual_feasibility_tolerance=attempt_tol,
                                   maxiter=1000000,  # IterationLimit of the original
                                   disp=bool(cfg.print_log)))
        if res.status == 0:
            break
        logger.warning('Stability LP did not solve to optimality with %s at tolerance %g (attempt %d of %d). '
                       'HiGHS status %s: %s', attempt_method, attempt_tol, n_attempts, len(attempts),
                       res.status, res.message)
    t_end = time.time()
    solve_t = t_end - t_solve_start
    total_t = t_end - t_start

    result = dict(num_vars=num_vars, num_constr=num_constr, total_t=total_t, solve_t=solve_t,
                  status=int(res.status), optimal=res.status == 0, n_bricks=n_bricks, capacity=T_,
                  attempts=n_attempts, solver=f'{attempt_method}@{attempt_tol:g}')
    if res.status != 0:
        # Same fallback as the original: every voxel of the world is scored 1.
        result.update(scores=np.ones(world_dim), brick_scores=np.ones(n_bricks), objective=None)
        return result

    x = res.x
    residuals = np.stack([x[list(group)] for group in (force_abs_sum_x, force_abs_sum_y, force_abs_sum_z,
                                                       torque_abs_sum_1, torque_abs_sum_2)], axis=1) \
        if n_bricks else np.zeros((0, 5))
    max_f_down = np.zeros(n_bricks)
    violation = 0.0
    if f_down_cols:
        f_down = x[f_down_cols]
        slack = np.minimum(f_down, x[n_up_cols]).clip(min=0.0)  # zero when complementarity holds
        violation = float(slack.max())
        np.maximum.at(max_f_down, f_down_brick, f_down - slack)
    min_c = np.minimum(T_ - max_f_down, T_)  # the original starts from min_c = T_
    unstable = (residuals > residual_tol).any(axis=1) | (min_c <= 0)
    brick_scores = np.where(unstable, 1.0, 1 - min_c / T_)
    # Upper bound on any f_down at ANY optimal point x': f_down <= its brick's max variable m_b,
    # and alpha * m_b + beta * f_down <= alpha * sum(m) + beta * sum(f_down) = objective - eq_obj'
    # <= objective, because eq_obj' >= 0. Below T, no optimal force distribution reaches capacity.
    force_bound = float(res.fun) / (alpha + beta) if alpha + beta > 0 else float('inf')

    scores = np.zeros(world_dim)
    for index, brick_x, brick_y, brick_z, h, w, _ in bricks:
        scores[brick_x:brick_x + h, brick_y:brick_y + w, brick_z] = brick_scores[index]

    infeasibility = 0.0
    if a_eq.shape[0]:
        infeasibility = max(infeasibility, float(np.abs(a_eq @ x - b_eq).max()))
    if a_ub.shape[0]:
        infeasibility = max(infeasibility, float((a_ub @ x - b_ub).max()))
    infeasibility = max(infeasibility, float((bounds[:, 0] - x).max()))
    result.update(scores=scores, brick_scores=brick_scores, objective=float(res.fun), eq_obj=float(x[eq_obj]),
                  residuals=residuals, max_residual=float(residuals.max()) if n_bricks else 0.0,
                  max_f_down=max_f_down, max_complementarity_violation=violation,
                  max_infeasibility=max(infeasibility, 0.0), iterations=int(res.nit), solution=x,
                  force_bound=force_bound, residual_tol=residual_tol,
                  lp=dict(c=c, a_ub=a_ub, b_ub=b_ub, a_eq=a_eq, b_eq=b_eq, bounds=bounds, eq_obj=eq_obj,
                          abs_cols=np.concatenate([np.asarray(group, dtype=int) for group in (
                              force_abs_sum_x, force_abs_sum_y, force_abs_sum_z, torque_abs_sum_1,
                              torque_abs_sum_2)]) if n_bricks else np.zeros(0, dtype=int),
                          max_cols=np.asarray(brick_max_f_down, dtype=int)[np.unique(f_down_brick).astype(int)]))
    if cfg.print_log:
        print('Obj Val:', res.fun)
        print('Eq obj Val:', x[eq_obj])
        print('Num bricks: ', n_bricks)
        print('Total solve time: ', total_t, ' Optimization Solve Time: ', solve_t)
    return result


def verdict_is_unique(solved, feasibility_tol=HIGHS_FEASIBILITY_TOL, method='highs-ds', max_lps=None):
    """Would every optimal force distribution give the verdict that `solved` gives?

    `solved` is the result of `solve_stability` (optimal). The verdict is "no brick scores 1".
    Works on the optimal face {x feasible : objective(x) <= optimum + slack}:
    * Verdict stable. It could flip if some optimum has a residual above the tolerance or a
      brick whose largest f_down reaches T. One LP maximises eq_obj (the sum of all residuals)
      over the face; when `force_bound` >= T, one further LP per brick with a bottom connection
      maximises that brick's max variable.
    * Verdict unstable. It could flip if some optimum has every residual within the tolerance
      and every f_down below T. One LP: bound the residual variables by the tolerance and
      minimise the largest per-brick max variable.
    Returns dict(unique=True / False / None, reason, force_ratio, n_lps, seconds); None when an
    auxiliary LP did not solve or `max_lps` was exhausted. `force_ratio` is the f_down / T the
    reason refers to: for an unstable verdict the smallest attainable largest value (best case
    over the optimal face), for a flipped stable verdict the value some brick can reach.
    This is a diagnostic. It never changes a score.

    Cost: each auxiliary LP takes about as long as the main solve. An unstable verdict needs
    one. A stable verdict needs one when `force_bound` < T (95 of 100 stable reference layouts
    in a sample) and otherwise one per brick, which took up to 4 minutes for a 203-brick
    layout. `max_lps=1` limits the check to the cheap cases and returns None for the rest.
    """
    t_start = time.time()
    if not solved['optimal']:
        return dict(unique=None, reason='main LP not optimal', force_ratio=None, n_lps=0, seconds=0.0)
    lp, capacity, residual_tol = solved['lp'], solved['capacity'], solved['residual_tol']
    n = lp['c'].size
    if solved['n_bricks'] == 0:
        return dict(unique=True, reason='empty structure', force_ratio=None, n_lps=0, seconds=0.0)
    objective = solved['objective']
    face_rhs = objective + 1e-12 + 1e-9 * abs(objective)
    a_ub = sparse.vstack([lp['a_ub'], sparse.csr_matrix(lp['c'][None, :])], format='csr')
    b_ub = np.append(lp['b_ub'], face_rhs)
    options = dict(primal_feasibility_tolerance=feasibility_tol, dual_feasibility_tolerance=feasibility_tol,
                   maxiter=1000000)
    n_lps = 0

    def done(unique, reason, force_ratio=None):
        return dict(unique=unique, reason=reason, force_ratio=force_ratio, n_lps=n_lps,
                    seconds=time.time() - t_start)

    if solved['brick_scores'].max() < 1:
        cost = np.zeros(n)
        cost[lp['eq_obj']] = -1.0
        res = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=lp['a_eq'], b_eq=lp['b_eq'], bounds=lp['bounds'],
                      method=method, options=options)
        n_lps += 1
        if res.status != 0:
            return done(None, f'residual LP status {res.status}')
        if -res.fun > residual_tol:
            return done(False, f'an optimum with residual sum {-res.fun:.3g} exists')
        if solved['force_bound'] < capacity:
            return done(True, 'stable; force bound below capacity')
        # Bricks most loaded at the returned optimum first, so that a flip is found early.
        order = lp['max_cols'][np.argsort(-solved['solution'][lp['max_cols']])]
        for col in order:
            if max_lps is not None and n_lps >= max_lps:
                return done(None, 'max_lps reached')
            cost = np.zeros(n)
            cost[col] = -1.0
            res = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=lp['a_eq'], b_eq=lp['b_eq'], bounds=lp['bounds'],
                          method=method, options=options)
            n_lps += 1
            if res.status != 0:
                return done(None, f'brick LP status {res.status}')
            if -res.fun >= capacity:
                return done(False, f'an optimum with f_down / T = {-res.fun / capacity:.4f} exists',
                            -res.fun / capacity)
        return done(True, 'stable; no brick can reach capacity at any optimum')

    # Verdict unstable: look for an optimum without residuals and with every f_down below T.
    bounds = lp['bounds'].copy()
    bounds[lp['abs_cols'], 1] = residual_tol
    bounds = np.vstack([bounds, [0.0, np.inf]])  # extra column t >= every brick max variable
    k = lp['max_cols'].size
    a_ub_t = sparse.hstack([a_ub, sparse.csr_matrix((a_ub.shape[0], 1))], format='csr')
    if k:
        rows = sparse.csr_matrix((np.concatenate([np.ones(k), -np.ones(k)]),
                                  (np.tile(np.arange(k), 2), np.concatenate([lp['max_cols'], np.full(k, n)]))),
                                 shape=(k, n + 1))
        a_ub_t = sparse.vstack([a_ub_t, rows], format='csr')
    a_eq_t = sparse.hstack([lp['a_eq'], sparse.csr_matrix((lp['a_eq'].shape[0], 1))], format='csr')
    cost = np.zeros(n + 1)
    cost[n] = 1.0
    res = linprog(cost, A_ub=a_ub_t, b_ub=np.append(b_ub, np.zeros(k)), A_eq=a_eq_t, b_eq=lp['b_eq'],
                  bounds=bounds, method=method, options=options)
    n_lps += 1
    if res.status == 2:
        return done(True, 'unstable; every optimum has a residual above the tolerance')
    if res.status != 0:
        return done(None, f'flip LP status {res.status}')
    if res.fun >= capacity:
        return done(True, f'unstable; smallest attainable largest f_down / T = {res.fun / capacity:.4f}',
                    res.fun / capacity)
    return done(False, f'an optimum without residuals and with largest f_down / T = {res.fun / capacity:.4f} exists',
                res.fun / capacity)


def stability_score(brick_structure, brick_library=BRICK_LIBRARY, cfg=None, residual_tol=RESIDUAL_TOL):
    """Drop-in replacement for the vendored `stability_score`.

    Returns (analysis_score[x, y, z], num_vars, num_constr, total_t, solve_t). On a solve that
    does not end optimal the score array is all ones, as in the original.
    """
    out = solve_stability(brick_structure, brick_library, cfg, residual_tol)
    return out['scores'], out['num_vars'], out['num_constr'], out['total_t'], out['solve_t']


def bricks_to_json(bricks):
    """This project's brick dictionaries -> upstream's JSON structure (keys "1".."n")."""
    dims_to_id = {}
    for brick_id, properties in BRICK_LIBRARY.items():
        dims_to_id.setdefault((properties['height'], properties['width']), int(brick_id))
    out = {}
    for n, brick in enumerate(bricks, 1):
        h, w = int(brick['size_x']), int(brick['size_y'])  # h runs along x, w along y
        if brick.get('size_z', 1) != 1:
            raise ValueError(f'Only 1-layer bricks are supported: {brick}')
        if (min(h, w), max(h, w)) not in dims_to_id:
            raise ValueError(f'No brick in the library with footprint {h}x{w}')
        out[str(n)] = dict(brick_id=dims_to_id[(min(h, w), max(h, w))], x=int(brick['anchor_x']),
                           y=int(brick['anchor_y']), z=int(brick['anchor_z']), ori=1 if h > w else 0)
    return out


def analyze_bricks(bricks, world_dim=20, cfg=None, residual_tol=RESIDUAL_TOL, solve_if_floating=False,
                   check_uniqueness=False, uniqueness_max_lps=None):
    """Stability of one structure given as this project's brick dictionaries.

    Mirrors `BrickStructure.is_stable`: unstable without solving when a brick floats (nothing
    directly below or above it and not on the ground) or bricks collide; otherwise stable when
    the largest per-brick score is below 1. Out-of-bounds bricks, which upstream rejects with a
    ValueError, are reported as unstable.

    Returns a dict with
      stable            every brick passes and the pre-checks are clean
      brick_scores      list aligned with `bricks` (1 = unstable), or None when not solved
      max_score         largest brick score, or None when not solved
      has_floating_bricks, has_collisions, has_out_of_bounds, floating_bricks (indices)
      solved, optimal, solve_seconds, total_seconds, num_vars, num_constr
      max_residual, max_complementarity_violation, max_infeasibility (solver diagnostics)
      solver, solver_attempts   which solve produced the result; attempts > 1 means the first
                        one did not end optimal and a fallback was used (SOLVER_FALLBACKS)
      max_force_ratio   largest f_down / T at the returned optimum
      force_ratio_bound upper bound on f_down / T over all optimal force distributions; below 1,
                        no optimum reaches the friction capacity
      stable_zero_tol   the verdict under the original's exact "residual > 0" rule, for a
                        sensitivity check of `residual_tol`
      verdict_unique    only with `check_uniqueness=True` (extra LPs, see `verdict_is_unique`):
                        True when every optimal force distribution gives the same `stable`,
                        False when another optimum would flip it, None when undetermined.
                        `uniqueness_max_lps=1` keeps this to one extra LP per structure. With
                        it come verdict_unique_reason, verdict_unique_force_ratio,
                        verdict_unique_lps and verdict_unique_seconds.
    Per-brick scores are one optimal force distribution and are not unique (module docstring).
    `solve_if_floating=True` runs the LP even when bricks float (their score is then 1).
    """
    t_start = time.time()
    cfg = StabilityConfig(world_dimension=(world_dim,) * 3) if cfg is None else cfg
    dim_x, dim_y, dim_z = cfg.world_dimension
    structure = bricks_to_json(bricks)
    boxes = [(int(b['anchor_x']), int(b['anchor_y']), int(b['anchor_z']), int(b['size_x']), int(b['size_y']))
             for b in bricks]
    out_of_bounds = any(x < 0 or y < 0 or x + h > dim_x or y + w > dim_y or not 0 <= z < dim_z
                        for x, y, z, h, w in boxes)
    result = dict(stable=False, stable_zero_tol=False, brick_scores=None, max_score=None, has_floating_bricks=None,
                  has_collisions=None, has_out_of_bounds=out_of_bounds, floating_bricks=None,
                  solved=False, optimal=None, solve_seconds=0.0, num_vars=0, num_constr=0, n_bricks=len(bricks),
                  verdict_unique=True if check_uniqueness else None)  # the pre-checks involve no solver
    if not out_of_bounds:
        occupancy = np.zeros((dim_x, dim_y, dim_z), dtype=int)
        for x, y, z, h, w in boxes:
            occupancy[x:x + h, y:y + w, z] += 1
        floating = [n for n, (x, y, z, h, w) in enumerate(boxes)
                    if z != 0 and not occupancy[x:x + h, y:y + w, z - 1].any()
                    and not (z != dim_z - 1 and occupancy[x:x + h, y:y + w, z + 1].any())]
        collisions = bool((occupancy > 1).any())
        result.update(has_floating_bricks=bool(floating), has_collisions=collisions, floating_bricks=floating)
        if not collisions and (not floating or solve_if_floating):
            solved = solve_stability(structure, BRICK_LIBRARY, cfg, residual_tol)
            scores = solved['brick_scores']
            max_score = float(scores.max()) if len(scores) else 0.0
            result.update(
                solved=True, optimal=solved['optimal'], brick_scores=[float(s) for s in scores],
                max_score=max_score, stable=bool(not floating and max_score < 1),
                solve_seconds=solved['solve_t'], num_vars=solved['num_vars'], num_constr=solved['num_constr'],
                max_residual=solved.get('max_residual'), eq_obj=solved.get('eq_obj'),
                objective=solved.get('objective'),
                max_complementarity_violation=solved.get('max_complementarity_violation'),
                max_infeasibility=solved.get('max_infeasibility'),
                solver=solved['solver'], solver_attempts=solved['attempts'])
            if solved['optimal']:
                capacity = solved['capacity']
                max_force = float(solved['max_f_down'].max()) if len(scores) else 0.0
                result.update(
                    max_force_ratio=max_force / capacity, force_ratio_bound=solved['force_bound'] / capacity,
                    stable_zero_tol=bool(not floating and max_force < capacity and solved['max_residual'] <= 0))
            if check_uniqueness and not floating:  # with a floating brick the verdict is unstable regardless
                unique = verdict_is_unique(solved, max_lps=uniqueness_max_lps)
                result.update(verdict_unique=unique['unique'], verdict_unique_reason=unique['reason'],
                              verdict_unique_force_ratio=unique['force_ratio'],
                              verdict_unique_lps=unique['n_lps'], verdict_unique_seconds=unique['seconds'])
    result['total_seconds'] = time.time() - t_start
    return result


if __name__ == '__main__':
    import argparse
    import json

    parser = argparse.ArgumentParser(description='Stability of one layout (HiGHS port of BrickGPT\'s analysis).')
    parser.add_argument('--bricks', type=Path, help='JSON list of brick dictionaries')
    parser.add_argument('--sample', type=Path, help='Prepared sample NPZ; uses its reference bricks')
    args = parser.parse_args()
    if args.sample:
        with np.load(args.sample) as data:
            layout = [dict(size_x=int(sx), size_y=int(sy), anchor_x=int(x), anchor_y=int(y), anchor_z=int(z))
                      for sx, sy, x, y, z in data['bricks']]
    else:
        layout = json.loads(args.bricks.read_text())
    report = analyze_bricks(layout)
    scores = report.pop('brick_scores')
    print(json.dumps(report, indent=2))
    if scores is not None:
        print('unstable bricks:', [n for n, s in enumerate(scores) if s >= 1])
