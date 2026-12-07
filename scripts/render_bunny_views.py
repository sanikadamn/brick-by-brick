"""Blender: render overlapping upright views and exact foreground alpha masks.

blender -b --python scripts/render_bunny_views.py -- --mesh object.ply --out views
"""
import argparse
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--mesh', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--views', type=int, default=8)
args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
if not args.mesh.is_file() or args.views < 2:
    parser.error('Supply an existing mesh and at least two views')
if args.out.exists():
    raise FileExistsError('Choose a new output directory')
args.out.mkdir(parents=True)
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
bpy.ops.wm.ply_import(filepath=str(args.mesh.resolve()))
obj = bpy.context.object
for face in obj.data.polygons:
    face.use_smooth = True
corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
center = sum(corners, Vector()) / 8
span = max(obj.dimensions)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 24
scene.cycles.use_denoising = True
scene.render.resolution_x = scene.render.resolution_y = 518
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.film_transparent = True
scene.world.color = (0.6, 0.6, 0.6)
mat = bpy.data.materials.new('bunny_clay')
mat.diffuse_color = (0.55, 0.32, 0.16, 1)
obj.data.materials.clear()
obj.data.materials.append(mat)
for location, energy in [((2, -3, 4), 1500), ((-3, 1, 2), 900)]:
    bpy.ops.object.light_add(type='AREA', location=center + Vector(location) * span)
    light = bpy.context.object
    light.data.energy = energy * (span / 2)**2
    light.data.shape = 'DISK'
    light.data.size = span * 3
    light.rotation_euler = (center-light.location).to_track_quat('-Z', 'Y').to_euler()
bpy.ops.object.camera_add()
cam = bpy.context.object
cam.data.lens = 50
scene.camera = cam
records = []
for i in range(args.views):
    angle = 2 * math.pi * i / args.views
    cam.location = center + Vector((math.sin(angle), -math.cos(angle), 0.3)) * (2.4 * span)
    cam.rotation_euler = (center-cam.location).to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = str((args.out / f'view_{i:02d}.png').resolve())
    bpy.ops.render.render(write_still=True)
    records.append(dict(file=f'view_{i:02d}.png', camera_to_world=[list(row) for row in cam.matrix_world]))
(args.out / 'rendering.json').write_text(json.dumps(dict(mesh=str(args.mesh.resolve()),
    source_credit='Stanford University Computer Graphics Laboratory', views=records), indent=2))
