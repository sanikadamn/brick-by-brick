# Brick-type colors and legend

`render_bricks.py` defines `SIZE_COLORS` and `size_color`. These are the single source of truth for the eight selected colors from Paul Tol's muted qualitative scheme (https://sronpersonalpages.nl/~pault/#sec:qualitative). The scheme was chosen for color-vision accessibility. Lighting alters displayed shades; labels remain necessary, and these are not official LEGO plastic colors.

| Footprint | Color | Hex |
|---|---|---|
| 1 × 1 | Rose | #CC6677 |
| 1 × 2 | Sand | #DDCC77 |
| 1 × 4 | Indigo | #332288 |
| 1 × 6 | Green | #117733 |
| 2 × 2 | Cyan | #88CCEE |
| 2 × 4 | Wine | #882255 |
| 2 × 6 | Teal | #44AA99 |
| 1 × 8 | Olive | #999933 |

Rotated footprints share their base color. Render with:

```sh
python -m brickbybrick.reconstruct.render path/to/bricks.json --color-by size --out assembly.svg
python scripts/plot_brick_types.py --all-types --scale 1.2 --out legend.svg
```

Rendering defaults to size-based colors matching the legend. `COLORS` uses the same selected palette; the former blue palette is retained as a comment. Optional `--color-by position` assigns these colors by location instead of footprint.

The poster layout has four bricks per row, both rows centered by visible width. Its SVG uses a 1000-square canvas to accommodate macOS Quick Look. To reproduce the poster PNG, export at width 1800 and crop the top 1800 × 1296 pixels; the bottom of the SVG is blank padding. The verified PNG matches the existing poster legend pixel for pixel.
