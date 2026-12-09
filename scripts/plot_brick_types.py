"""Draw the assembly's distinct brick footprints with its SVG palette."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brickbybrick.reconstruct.render import shade, stud, polygon, SIZE_COLORS, size_color

def visible_polygon(project, points, fill):
    a, b, c = [project(*point) for point in points[:3]]
    area = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    return polygon(project, points, fill) if area < 0 else ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bricks', type=Path, nargs='?', help='Assembly JSON; optional with --all-types')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--all-types', action='store_true', help='Include every footprint in the shared color legend')
    parser.add_argument('--scale', type=float, default=1.0)
    args = parser.parse_args()
    if not args.bricks and not args.all_types:
        parser.error("Supply bricks.json or --all-types")
    if not math.isfinite(args.scale) or args.scale <= 0:
        parser.error("Scale must be positive and finite")
    bricks = json.loads(args.bricks.read_text()) if args.bricks else []
    sizes = sorted({tuple(sorted((b['size_x'], b['size_y']))) for b in bricks},
                   key=lambda s: (s[0], s[1]))
    if args.all_types:
        sizes = list(SIZE_COLORS)
    cols = 4
    rows = math.ceil(len(sizes) / cols)
    width, height = 1000, rows * 360
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{width}" viewBox="0 0 {width} {width}">',
             '<rect width="100%" height="100%" fill="white"/><defs>']
    for color in dict.fromkeys(SIZE_COLORS.values()):
        parts.append(f'<linearGradient id="top{color[1:]}" x2=".4" y2="1"><stop stop-color="{shade(color, 1.19)}"/><stop offset="1" stop-color="{color}"/></linearGradient>')
    parts.append('</defs>')
    az, el = math.radians(-55), math.radians(28)
    ca, sa, ce, se = math.cos(az), math.sin(az), math.cos(el), math.sin(el)
    for i, (sx, sy) in enumerate(sizes):
        row, col = divmod(i, cols)
        row_count = min(cols, len(sizes) - row * cols)
        # Center each row by its visible widths with equal edge-to-edge gaps.
        widths = [max(90, 43 * args.scale * (abs(sa) * x + abs(ca) * y))
                  for x, y in sizes[row * cols:row * cols + row_count]]
        gap = min(70, (width - 80 - sum(widths)) / max(1, row_count - 1))
        left = (width - sum(widths) - gap * (row_count - 1)) / 2
        cx = left + sum(widths[:col]) + gap * col + widths[col] / 2
        cy = row * 360 + 175
        color = size_color(sx, sy)
        def project(x, y, z):
            dx, dy, dz = x - sx / 2, y - sy / 2, (z - .5) * 1.2
            return cx + 43 * args.scale * (-sa * dx + ca * dy), cy + 43 * args.scale * (se * (ca * dx + sa * dy) - ce * dz)
        a, b, c, d = (0, 0, 1), (sx, 0, 1), (sx, sy, 1), (0, sy, 1)
        for points, factor in [((b,(sx,0,0),(sx,sy,0),c),.69),
                               ((d,(0,sy,0),(0,0,0),a),.69),
                               ((c,(sx,sy,0),(0,sy,0),d),.88),
                               ((a,(0,0,0),(sx,0,0),b),.88)]:
            parts.append(visible_polygon(project, points, shade(color, factor)))
        parts.append(polygon(project, (a,b,c,d), shade(color,1.04)))
        positions = sorted(((x,y) for x in range(sx) for y in range(sy)), key=lambda p: ca*p[0]+sa*p[1])
        for x,y in positions:
            parts.extend(stud(project,x,y,1,color))
        parts.append(f'<text x="{cx}" y="{row*360+322}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="30" fill="#30343b">{sx} × {sy}</text>')
    parts.append('</svg>')
    args.out.write_text('\n'.join(parts))


if __name__ == '__main__':
    main()
