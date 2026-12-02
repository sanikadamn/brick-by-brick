"""Rasterize opaque 3D faces with a depth buffer into a Matplotlib axes view.

The existing Matplotlib projection supplies camera/axes placement; visibility is
resolved per pixel rather than by mplot3d's average polygon depth ordering.
"""
import numpy as np
from matplotlib.colors import LightSource, to_rgba_array
from mpl_toolkits.mplot3d import proj3d
from PIL import Image


def rasterize_triangle(image, depth, triangle, color):
    """Draw one screen-space XYZ triangle. Smaller projected Z is nearer."""
    height, width = depth.shape
    low = np.maximum(np.floor(triangle[:, :2].min(axis=0)).astype(int), 0)
    high = np.minimum(np.ceil(triangle[:, :2].max(axis=0)).astype(int), [width-1, height-1])
    if np.any(low > high):
        return
    a, b, c = triangle
    denom = (b[1]-c[1])*(a[0]-c[0]) + (c[0]-b[0])*(a[1]-c[1])
    if abs(denom) < 1e-12:
        return
    yy, xx = np.mgrid[low[1]:high[1]+1, low[0]:high[0]+1].astype(float)
    xx += .5
    yy += .5
    wa = ((b[1]-c[1])*(xx-c[0]) + (c[0]-b[0])*(yy-c[1])) / denom
    wb = ((c[1]-a[1])*(xx-c[0]) + (a[0]-c[0])*(yy-c[1])) / denom
    wc = 1-wa-wb
    zz = wa*a[2] + wb*b[2] + wc*c[2]
    region = np.s_[low[1]:high[1]+1, low[0]:high[0]+1]
    keep = (wa >= -1e-9) & (wb >= -1e-9) & (wc >= -1e-9) & (zz < depth[region])
    depth[region][keep] = zz[keep]
    image[region][keep] = color


def save_depth_render(ax, faces, colors, output, dpi=200, supersample=2):
    """Save a shaded, antialiased orthographic render with the axes intact."""
    if ax._focal_length != np.inf:
        raise ValueError('Depth renderer currently requires orthographic projection')
    fig = ax.figure
    fig.set_dpi(dpi * supersample)
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba()).copy()
    height, width = image.shape[:2]
    depth = np.full((height, width), np.inf, dtype=np.float32)
    vertices = np.concatenate(faces)
    px, py, pz = proj3d.proj_transform(*vertices.T, ax.get_proj())
    screen = ax.transData.transform(np.column_stack([px, py]))
    screen[:, 1] = height - screen[:, 1]
    projected = np.column_stack([screen, pz])
    normals = np.array([np.cross(face[1]-face[0], face[2]-face[0]) for face in faces])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    brightness = .65 + .35 * (normals @ LightSource(azdeg=315, altdeg=45).direction)
    rgba = to_rgba_array(colors)
    rgba[:, :3] *= brightness[:, None]
    rgba = np.round(255 * rgba).clip(0, 255).astype(np.uint8)
    polygons = []
    offset = 0
    for face, color in zip(faces, rgba):
        polygon = projected[offset:offset+len(face)]
        polygons.append(polygon)
        offset += len(face)
        for i in range(1, len(polygon)-1):
            rasterize_triangle(image, depth, polygon[[0, i, i+1]], color)
    # Outline only edges that pass the same visibility test. Do not draw the
    # internal fan triangles, or hidden edges through the front of the model.
    edge_color = np.array([51, 51, 51, 255], dtype=np.uint8)
    for polygon in polygons:
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
            count = max(2, int(np.ceil(np.max(np.abs(b[:2]-a[:2])) * 2)))
            samples = np.linspace(a, b, count)
            xy = np.floor(samples[:, :2]).astype(int)
            inside = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
            xy, zz = xy[inside], samples[inside, 2]
            visible = zz <= depth[xy[:, 1], xy[:, 0]] + 2e-4
            xy = xy[visible]
            image[xy[:, 1], xy[:, 0]] = edge_color
    result = Image.fromarray(image)
    result = result.resize((width//supersample, height//supersample), Image.Resampling.LANCZOS)
    result.save(output)
