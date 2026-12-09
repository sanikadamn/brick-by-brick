# Constraint-aware structural loss (joint85 head)

New files: `structural_losses.py`, `train_structural.py`, `joint_augment.py`,
`tests/test_structural.py`, `scripts/train_structural.sh`. One existing file gained optional
methods and two decode options: `baselines/evaluate_packers.py` (`joint85_refined`,
`joint85_refined_repaired`, `--mask-votes`, `--fill-gaps`; its default methods and their
numbers are unchanged). `shrink_bricks.py` gained a `fill=True` option. The model class and
the checkpoint format are unchanged, so a checkpoint trained here loads in
`baselines/evaluate_packers.py`, `evaluate_joint.py`, `audit_checkpoint.py` and
`compare_validation.py` exactly like a joint85 checkpoint.

## Why

`joint_losses.py` trains every voxel with cross-entropy against the one StableText2Brick
layout. Any other valid layout of the same shape is penalised, and nothing asks neighbouring
voxels to agree, so the raw votes overlap heavily. The symptom on validation (the 10-epoch
checkpoint `joint85_c32_wd1e2`, 3011 structures, argmax votes, clean shape): about 0.75
voxels under a foreign brick per voxel, almost no raw layout overlap-free. The repair
(`shrink_bricks`) then has to cut many bricks, which opens gaps.

The structural loss scores a prediction by the geometry of the layout it decodes to, not by
agreement with a reference layout. The only supervision it uses is the shape.

## Decoder that the loss models

`brick_audit.decode_votes` with `min_votes=1`: every shape voxel casts one vote, the class
`k = (type, rx, ry)` names the brick `b(v,k)` of that type anchored at `(x - rx, y - ry, z)`,
a vote for a brick that does not fit the 20-cube is rejected, and a brick is placed as soon
as one of its cells votes for it. The loss replaces the argmax vote by an independent draw
from the softmax `p_v(k)`.

## Terms

Each is a mean over shape voxels (stability: over voxel pairs) and then over the batch. The
log terms are divided by `-log(eps)`, `eps = 1e-6`, so an event of probability `eps` costs 1.
All logs are computed in log space without a floor, so the gradient never vanishes, however
confident a wrong vote is.

1. **Overlap.** A brick is foreign on `v` when some other voxel votes for it and `v` does not.
   Let `free_u(v)` be the probability that the vote of voxel `u` places no brick on `v` (it
   votes a brick that misses `v`, or a brick that leaves the grid, which the decoder rejects).
   For independent votes:

       P(no foreign brick on v) = sum_k p_v(k) * prod_{u != v} [ free_u(v) + p_u(b(v,k)) ]
       overlap = -log P(no foreign brick on v)

   The bracket is the chance that `u` does no harm given `v` votes `k`: either `u` misses `v`,
   or `u` joins the very brick `v` voted for. This is the **exact** probability for independent
   votes; `tests/test_structural.py::test_overlap_likelihood_is_exact_for_independent_votes`
   checks it against enumerating every joint outcome through the real decoder. It is 1 exactly
   when `v` lies in the one brick it votes for.
2. **Cover.** `-log P(v votes for a brick that lies entirely inside the shape)`. A vote for a
   brick that leaves the shape (or the grid) is the only way the decoded union can differ from
   the shape, so this is coverage in both directions (no missing voxel, no extra voxel).
3. **Connectivity.** `same(u, v)` for side-by-side voxels is the probability that both vote
   for the same brick and that this brick lies inside the shape. In the voxel graph with free
   vertical edges (two stacked shape voxels are always joined by a stud) and horizontal edges
   of cost `-log same(u, v)`, let `d(v)` be the shortest-path distance to the ground layer
   `z = 0`. The term is `cap * (1 - exp(-d / cap))`, `cap = 4`: linear near zero, bounded, and
   never flat. It is zero exactly when `v` has a stud path to the baseplate. On validation the
   HiGHS stability solver's verdict is almost exactly "grounded", so this term, not the
   stability term, is the one that tracks physical stability.
4. **Stability.** A side-by-side pair is a seam with probability `1 - same`. The term is the
   expected fraction of pairs that are a seam and whose pair directly above and directly below
   is also a seam or does not exist: seams that no brick bridges (the stacked-joint rule). The
   baseplate bridges every seam of the ground layer. This term is an interlock preference, and
   it is also the force that keeps the overlap term from dissolving bricks into single studs.

`total = w_occ * BCE(occupancy) + w_joint * CE(reference) + w_overlap * overlap + w_cover * cover
+ w_conn * connectivity + w_stab * stability`

Defaults: `w_occ = 1`, `w_overlap = 1`, `w_cover = 5`, `w_conn = 1`, `w_stab = 0.5`,
`w_joint = 0`. Setting `w_joint = 1` with the four structural weights at 0 gives a plain
cross-entropy continuation, used as a control; the structural terms are still logged but carry
no gradient.

With argmax votes the same code returns counts: the fraction of voxels under a foreign brick,
with an infeasible vote, without a stud path to the ground, the single-stud vote share, and
the fraction of unbridged pairs. The trainer logs them every epoch as `hard_*`.

## Two decode options, and the pipeline the trainer validates on

Both are off by default so earlier numbers reproduce.

- `--mask-votes` (`structural_losses.masked_votes`): each shape voxel takes its best class
  among bricks that lie inside the shape. The one-stud brick always qualifies, so no vote is
  rejected and the raw bricks cover the shape exactly and never leave it. This removes
  infeasible votes with no training; it uses the input shape, not the occupancy head.
- `--fill-gaps` (`shrink_bricks(fill=True)`): after shrinking a brick to remove an overlap,
  the cells it still owns are tiled by further pieces of it. The union is then preserved, so
  the repair opens no gap. With both options a repaired layout is always an exact, overlap-free
  cover of the shape, and the only thing left to get right is grounding.

`train_structural.py` runs the real decode, repair and audit on a validation subset every
epoch (`--pipeline-val-batches`). It reports the **deployed** pipeline (plain argmax vote,
`shrink_bricks`) and, as an upper bound, the **mask+fill** pipeline. `best.pt` is selected on
the deployed pipeline's invalid rate (`--select-metric pipeline_invalid_structures`), so a
drift that the mask+fill decoder would hide still counts against the checkpoint. The hard-vote
`hard_*` proxies are logged but not used for selection: they are computed on the clean shape
and do not equal the pipeline's numbers.

## Results of fine-tuning (from `joint85_c32_wd1e2`, stability 0.5, D4 augmentation)

A 2-epoch probe (500 train batches per epoch, 240 validation structures) already shows the
effect; the full 10-epoch run is reported in the paper. "valid" is a complete, overlap-free,
fully grounded layout.

| | start (wd1e2) | epoch 1 | epoch 2 |
|---|---:|---:|---:|
| raw foreign claims per voxel | 0.74 | 0.25 | 0.20 |
| deployed pipeline complete | 18% | 38% | 44% |
| deployed pipeline valid | 14% | 29% | 35% |
| mask+fill valid (upper bound) | 60% | 62% | 60% |

The loss more than doubles the deployed pipeline's validity by making the raw votes
self-consistent, so the overlap repair opens far fewer gaps. The mask+fill decode reaches
about 60% with no training at all, because it forces a complete overlap-free cover and the
strong checkpoint is already mostly grounded; the loss adds little on top of that oracle
decode. The two results are complementary: the loss improves the learned votes, the decode
options are a cheap guarantee on top.

## Test-time refinement

The terms need no labels, so they can also be lowered for one given shape after the network
has run: `structural_losses.refine_votes` takes the predicted logits and does a few hundred
Adam steps on them. `baselines/evaluate_packers.py --methods joint85_refined
joint85_refined_repaired --refine-steps 200` evaluates this (about 6 s per structure on one
CPU core).

## What the stress test changed

The loss was checked by optimising the votes of single shapes directly (no network), by short
fine-tuning probes, and by a multi-reviewer pass. Findings and fixes:

- **Overlap is now the exact per-voter likelihood.** The first version was a sum over bricks,
  `-sum_b log(none_b + p_v(b))`; a voxel claimed by two confident bricks rested at a 50/50 vote
  with zero gradient and direct optimisation stalled at 14.7% of voxels overlapped. A second
  version multiplied per-brick factors `R_j(v)`, which treats one voter's votes for different
  bricks as independent and overcounts: a neighbour split 0.5/0.5 between two bricks that both
  cover `v` was charged 0.25 where the true probability of a clean `v` is 0. The current form
  conditions on the voter's whole vote and matches enumeration exactly. The 50/50 stall form is
  kept as `--overlap-form brick` and the expected-count form as `--overlap-form expected`, both
  for ablation only.
- **The baseplate bridges ground-layer seams.** Two bricks side by side on the baseplate are
  held by it; the stability term no longer charges their seam.
- **Validation runs the real pipeline, not a proxy.** The earlier trainer selected `best.pt`
  on the soft loss total, which charges an overlapped voxel about 0.17 instead of 1 and can
  rank an overlapping state above a valid one. Selection is now on the decoded, repaired,
  audited layout.
- **Masked decode and gap-filling repair.** Infeasible votes become floating slivers after a
  plain shrink, and a plain shrink opens gaps; the mask and the fill option remove both without
  training and are reported alongside the plain pipeline.
- **Initialise from the 10-epoch checkpoint.** The earlier baseline `joint85_c32_wd1e3` is an
  epoch-2 snapshot; more cross-entropy training alone beats it on every target, so the
  fine-tune starts from and is compared against the 10-epoch `wd1e2`.
- **Floors inside the logs removed; distance squashed, not clipped; agreement only inside the
  shape.** A floor kills the gradient where a confident wrong vote sits; a clipped distance
  gives far voxels no gradient; agreeing on a brick that sticks out of the shape earns no
  connection.
- **Overlap and cover alone collapse to single studs.** Connectivity and stability are what
  keep bricks large; the size term of the first version rewarded infeasible votes and was
  dropped.

## Claims the tests check

- C1. The vectorised terms match a loop-over-bricks reference on random soft votes, for all
  three overlap forms.
- C2. The overlap likelihood is exact: it equals the fraction of decoded outcomes in which a
  brick `v` did not vote for lands on `v`, over every joint outcome of a few voxels.
- C3. With the decoder's votes (plain argmax, and the masked decode), the foreign-brick count
  of a voxel equals the audit's coverage count minus one, the claims on empty cells equal the
  audit's coverage there, and the masked decode leaves zero infeasible and zero extra cells.
  After `shrink_bricks(fill=True)` a masked layout is a complete, overlap-free cover.
- C4. A valid layout scores 0 on overlap, cover and connectivity; stability is a preference,
  not a constraint.
- C5. A contested voxel makes a confident brick back off (regression test for the stall), and
  a vote split over one neighbour is charged in full while the per-brick form lets it hedge.
- C6. With argmax votes of an overlap-free layout, the number of ungrounded voxels equals the
  number of voxels in bricks that the audit reports without a path to the baseplate.
- C7. The terms are unchanged under the eight symmetries of the horizontal plane, and
  `joint_augment.py` moves the reference labels consistently.
- C8. Values and gradients are finite for logit scales from 0.1 to 400; a cross-entropy
  control run (all four structural weights 0) matches `JointVoxelLoss`.
- C9. The trainer warm-starts, resumes, runs the real pipeline every epoch, and writes
  checkpoints that the joint85 tools load.

## What the terms do not capture

- Physical stability beyond grounding. On validation the HiGHS port of BrickGPT's analysis
  (`baselines/stability_highs.py`) calls a layout stable almost exactly when it is grounded;
  the remaining cases are friction-capacity failures that no term models. The stability term
  is the stacked-joint heuristic, not a force balance.
- Shapes that cannot be built (a one-layer plate wider than the largest brick) keep a non-zero
  connectivity and stability cost whatever the votes.
- The loss uses the clean shape. With input corruption the decoder uses the predicted
  occupancy instead, which the BCE term trains separately.
- Gradient descent does not reach every valid layout: fixing the last conflicts can need
  several bricks to change at once. Direct optimisation of single shapes ends with about 1% of
  voxels still in conflict.
