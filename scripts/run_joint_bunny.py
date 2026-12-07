"""Compare joint checkpoints on the prepared bunny mesh and voxel grid."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints', type=Path, nargs='+')
    p.add_argument('--input-dir', type=Path, required=True,
                   help='Prepared directory containing object.ply and voxels.npz')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--branch', choices=('direct', 'vggt'), default='direct',
                   help='Input provenance label for output folders and plots')
    p.add_argument('--model-grid', type=int, choices=(20, 32), default=20)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError('Choose a fresh output directory')
    branch = a.branch
    checkpoints = [c.resolve(strict=True) for c in a.checkpoints]
    input_dir = a.input_dir.resolve(strict=True)
    for filename in ('object.ply', 'voxels.npz'):
        if not (input_dir / filename).is_file():
            p.error(f'Missing input file: {input_dir / filename}')
    a.out.mkdir(parents=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    def run(*args):
        subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, check=True)
    summary = []
    for index, checkpoint in enumerate(checkpoints, 1):
        name = f'{index:02d}_{checkpoint.parent.name}_{checkpoint.stem}'
        out = a.out.resolve() / name
        out.mkdir()
        (out / branch).mkdir()
        for filename in ('object.ply', 'voxels.npz'):
            shutil.copy2(input_dir / filename, out / branch / filename)
        for metadata in ('reconstruction.json', 'preparation.json'):
            if (input_dir / metadata).is_file():
                shutil.copy2(input_dir / metadata, out / branch / metadata)
        start = time.perf_counter()
        run('audit_checkpoint.py', '--input', out / branch / 'voxels.npz',
            '--checkpoint', checkpoint, '--out', out / f'{branch}_audit',
            '--device', 'cpu', '--threads', 4, '--model-grid', a.model_grid)
        run('shrink_bricks.py', '--audit-dir', out / f'{branch}_audit', '--out', out / f'{branch}_repaired')
        inference_repair_seconds = time.perf_counter() - start
        run('render_bricks.py', out / f'{branch}_repaired/bricks.json', '--out',
            out / f'{branch}_repaired/assembly.svg', '--azimuth=-65', '--elevation=16')
        run('scripts/plot_bunny_pipeline.py', '--root', out, '--branch', branch, '--title', name)
        report = json.loads((out / f'{branch}_repaired/repair_report.json').read_text())
        with checkpoint.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        summary.append(dict(name=name, checkpoint=str(checkpoint), sha256=digest,
                            input_dir=str(input_dir), branch=branch, model_grid=a.model_grid,
                            inference_repair_seconds=inference_repair_seconds,
                            raw=report['before'], repaired=report['after'],
                            pipeline_png=str(out / f'{branch}_pipeline.png')))
        (a.out / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
