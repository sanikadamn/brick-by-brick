try:
    from .mesh2brick import Mesh2Brick
except ImportError:  # Local change: open3d is only needed for mesh input, not for voxel2brick.
    Mesh2Brick = None
