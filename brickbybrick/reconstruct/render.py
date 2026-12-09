"""Render an audit's decoded brick list as a perspective three-quarter product view."""

import argparse
import json
import math
from pathlib import Path


#COLORS = ('#ed6b57', '#efad43', '#508bc7', '#55a98e', '#da7850', '#9c7cc0')
# COLORS = ('#2c5282', '#3767a3', '#447ec4', '#508bc7', '#6da1d6', '#8eb8e3')
# Eight colors from Paul Tol's muted qualitative (colorblind-friendly) scheme.
# https://sronpersonalpages.nl/~pault/#sec:qualitative
# Footprints are rotation-invariant; lighting changes shades, not base colors.
SIZE_COLORS = {
    (1, 1): '#CC6677',  # rose
    (1, 2): '#DDCC77',  # sand
    (1, 4): '#332288',  # indigo
    (1, 6): '#117733',  # green
    (2, 2): '#88CCEE',  # cyan
    (2, 4): '#882255',  # wine
    (2, 6): '#44AA99',  # teal
    (1, 8): '#999933',  # olive
}


COLORS = tuple(SIZE_COLORS.values())

def size_color(size_x, size_y):
    return SIZE_COLORS[tuple(sorted((size_x, size_y)))]


# Neighboring occupied cells meet without artificial spacing in the render.
GAP = 0.0
LAYER = 1.2


def camera(cells, azimuth=33, elevation=24):
    lower = [min(cell[i] for cell in cells) for i in range(3)]
    upper = [max(cell[i] for cell in cells) + 1 for i in range(3)]
    center = [(lo + hi) / 2 for lo, hi in zip(lower, upper)]
    center[2] *= LAYER
    span = max(upper[0]-lower[0], upper[1]-lower[1], LAYER*(upper[2]-lower[2]))
    azimuth, elevation = map(math.radians, (azimuth, elevation))
    ca, sa = math.cos(azimuth), math.sin(azimuth)
    ce, se = math.cos(elevation), math.sin(elevation)
    distance = 3.4 * span

    def depth(x, y, z):
        return distance - ((x-center[0])*ca*ce + (y-center[1])*sa*ce + (z*LAYER-center[2])*se)

    def project(x, y, z):
        scale = 1500 / depth(x, y, z)
        dx, dy, dz = x-center[0], y-center[1], z*LAYER-center[2]
        return scale*(-sa*dx + ca*dy), scale*(se*(ca*dx + sa*dy) - ce*dz)

    return project, depth


def shade(color, factor):
    channels = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    return '#' + ''.join(f'{min(255, round(value * factor)):02x}' for value in channels)


def polygon(project, points, fill):
    projected = (project(*point) for point in points)
    coordinates = ' '.join(f'{x:.2f},{y:.2f}' for x, y in projected)
    # Cover antialiasing hairlines between touching cell polygons without
    # changing the brick geometry. The stroke matches each face's fill.
    return (f'<polygon points="{coordinates}" fill="{fill}" stroke="{fill}" '
            'stroke-width="0.35" stroke-linejoin="round"/>')


def visible_polygon(project, points, fill):
    """Cull an outward-wound face after projection (SVG's Y axis points down)."""
    a, b, c = [project(*point) for point in points[:3]]
    area = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    return polygon(project, points, fill) if area < 0 else ''


def stud(project, x, y, z, color):
    # Sample both rims so each stud follows the same perspective as its brick.
    rim = [(x+.5+.30*math.cos(i*math.tau/32), y+.5+.30*math.sin(i*math.tau/32))
           for i in range(32)]
    top = [(px, py, z+.18) for px, py in rim]
    sides = []
    for i, (px, py) in enumerate(rim):
        j = (i+1) % len(rim)
        face = [(px, py, z), (*rim[j], z), top[j], top[i]]
        a, b, c = [project(*point) for point in face[:3]]
        if (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]) >= 0:
            continue
        angle = (i+.5)*math.tau/32
        highlight = max(0, math.cos(angle-1.2))
        sides.append(polygon(project, face, shade(color, .68+.28*highlight+.28*highlight**18)))
    sides.append(polygon(project, top, f'url(#top{color[1:]})'))
    return sides


def render(bricks, azimuth=33, elevation=24, color_by="size", allow_overlaps=False):
    if color_by not in ("position", "size"):
        raise ValueError("color_by must be position or size")
    if not math.isfinite(azimuth) or not math.isfinite(elevation) or not 0 < elevation < 90:
        raise ValueError('Use a finite azimuth and elevation between 0 and 90 degrees.')
    if not bricks:
        raise ValueError('The brick list is empty.')

    palette = tuple(SIZE_COLORS.values())
    cells = {}
    draw_cells = []
    for index, brick in enumerate(bricks):
        x, y, z = (brick[f'anchor_{axis}'] for axis in 'xyz')
        sx, sy = (brick[f'size_{axis}'] for axis in 'xy')
        if any(type(value) is not int or value < 0 for value in (x, y, z, sx, sy)):
            raise ValueError(f'Brick {index} needs nonnegative integer anchors and integer sizes.')
        if sx == 0 or sy == 0 or brick.get('size_z', 1) != 1:
            raise ValueError(f'Brick {index} needs a positive footprint and height of one layer.')

        color = size_color(sx, sy) if color_by == 'size' else palette[(x + 2 * y + 3 * z) % len(palette)]
        for row in range(y, y + sy):
            for col in range(x, x + sx):
                cell = (col, row, z)
                if cell in cells and not allow_overlaps:
                    raise ValueError(f'Bricks overlap at {cell}. Use an overlap-free decoded list.')
                cells[cell] = (x, y, x + sx, y + sy, color)
                draw_cells.append((cell, cells[cell]))

    project, depth = camera(cells, azimuth, elevation)
    floor = min(z for x, y, z in cells)
    bounds = [project(x+dx, y+dy, z+dz) for x, y, z in cells
              for dx in (0, 1) for dy in (0, 1) for dz in (0, 1.18)]
    xs, ys = zip(*bounds)
    margin = 65
    left, top = min(xs)-margin, min(ys)-margin
    width, height = max(xs)+margin-left, max(ys)+margin-top
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="{left} {top} {width} {height}" role="img">',
        '<title>Decoded brick assembly in three-quarter perspective</title><defs>',
        '<linearGradient id="studio" x2="0" y2="1"><stop stop-color="#e1e2e3"/>'
        '<stop offset=".66" stop-color="#f6f4ef"/><stop offset="1" stop-color="#e8e5df"/></linearGradient>',
        '<filter id="soft" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="6"/></filter>',
    ]
    for color in dict.fromkeys(palette):
        svg.append(f'<linearGradient id="top{color[1:]}" x2=".4" y2="1">'
                   f'<stop stop-color="{shade(color, 1.19)}"/><stop offset="1" stop-color="{color}"/></linearGradient>')
    svg.extend(['</defs>', f'<rect x="{left}" y="{top}" width="{width}" height="{height}" fill="url(#studio)"/>',
                '<g filter="url(#soft)" opacity=".23">'])
    for x, y in sorted({(x, y) for x, y, z in cells}):
        svg.append(polygon(project, [(x+dx+.18, y+dy-.16, floor)
                                     for dx, dy in ((0,0),(1,0),(1,1),(0,1))], '#493e35'))
    svg.append('</g>')
    for (x, y, z), (bx, by, ex, ey, color) in sorted(draw_cells, key=lambda item: depth(*item[0]), reverse=True):
        x0, x1 = max(x, bx + GAP), min(x + 1, ex - GAP)
        y0, y1 = max(y, by + GAP), min(y + 1, ey - GAP)
        z0, z1 = z, z + 1 - GAP
        a, b, c, d = (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)
        if x + 1 == ex:
            svg.append(visible_polygon(project, (b, (x1, y0, z0), (x1, y1, z0), c), shade(color, .69)))
        if x == bx:
            svg.append(visible_polygon(project, (d, (x0, y1, z0), (x0, y0, z0), a), shade(color, .69)))
        if y + 1 == ey:
            svg.append(visible_polygon(project, (c, (x1, y1, z0), (x0, y1, z0), d), shade(color, .88)))
        if y == by:
            svg.append(visible_polygon(project, (a, (x0, y0, z0), (x1, y0, z0), b), shade(color, .88)))
        svg.append(polygon(project, (a, b, c, d), shade(color, 1.04)))
        if (x, y, z + 1) not in cells:
            svg.extend(stud(project, x, y, z1, color))

    return '\n'.join([*svg, '</svg>', ''])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bricks', type=Path, help='Path to decoded bricks.json')
    parser.add_argument('--out', type=Path, required=True, help='Output SVG path')
    parser.add_argument('--azimuth', type=float, default=33, help='Camera angle around Z, in degrees')
    parser.add_argument('--elevation', type=float, default=24, help='Camera angle above horizontal, in degrees')
    parser.add_argument('--color-by', choices=('position', 'size'), default='size')
    args = parser.parse_args()
    try:
        drawing = render(json.loads(args.bricks.read_text(encoding='utf-8')), args.azimuth, args.elevation, args.color_by)
    except (KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    args.out.write_text(drawing, encoding='utf-8')


if __name__ == '__main__':
    main()
