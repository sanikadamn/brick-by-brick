from pathlib import Path
import csv,html
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]; O=R/'report_figure_review'
rows=list(csv.DictReader((R/'artifacts/real_multiview/scan65/voxel_resolution/brick_predictions/benchmark/results.csv').open()))
x=[int(r['grid']) for r in rows]
fig,axs=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
for ax,key,title,ylabel in zip(axs,['assembly_vs_mesh128_iou_pct','repaired_bricks','total_s'],['Geometry fidelity','Assembly size','Brick-stage runtime'],['IoU with VGGT mesh reference (%)','Bricks','Seconds']):
 y=[float(r[key]) for r in rows];ax.plot(x,y,'o-',color='#332288');ax.set(title=title,xlabel='Grid side length',ylabel=ylabel,xticks=x);ax.grid(alpha=.2)
 for a,b in zip(x,y):ax.annotate(f'{b:,.0f}' if key=='repaired_bricks' else f'{b:.2f}',(a,b),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
 ax.margins(y=.2)
fig.suptitle('Skull resolution study — joint85_c32_wd1e2')
fig.savefig(O/'skull_resolution_metrics.png',dpi=220)
fig.savefig(O/'skull_resolution_metrics.pdf')
items=[
('Skull resolution metrics','skull_resolution_metrics.png','New plot of existing measured results. IoU is against the VGGT mesh sampled on a shared 128³ grid, NOT ground truth. Runtime: warm CPU inference + decoding + repair; excludes VGGT, loading, voxelization and rendering.',True),
('Multiple real objects','artifacts/real_multiview/real_multiview_comparison.png','Strong addition: real multiview inputs and outputs across building, skull and animal figurine.',False),
('Four models × two geometry sources','artifacts/bunny/eight_pipelines/all_eight_pipelines.png','Model variants on direct Stanford mesh and VGGT mesh. Keep those input sources explicitly separate.',False),
('Before and after repair','artifacts/bunny/wd1e3_before_after_seamless/preview.png','Repair illustration uses joint85_c32_wd1e3, NOT our main wd1e2 checkpoint. Zero overlap does not establish stability.',False),
('Alignment and scale','artifacts/syncdreamer/bunny_output/alignment_scale_experiment/comparison_blue.png','Synthetic FlowEdit → SyncDreamer views, not real multiview photos. Changes in scale also change occupancy and brick count.',False),
('External reconstruction models','artifacts/real_multiview_comparison/dtu_scan65/comparison_table.png','Out-of-domain qualitative stress test. LegoFormer and Pix2Vox outputs use our added greedy brick packer; not native image-to-LEGO competitors.',False),
('Real LEGO duck pipeline','artifacts/lego_multiview/duck0/joint85_c32_wd1e2/pipeline.png','Real photographs of an existing LEGO object. Different input category from ordinary objects.',False),
('Duck assembly stages','artifacts/lego_multiview/duck0/build_sequence/duck_build_sequence_6_stages.png','Assembly visualization; do not describe this as a physically validated construction sequence.',False),
('Independent style-transfer views','artifacts/flowedit/generated_views_montage.png','Useful for illustrating cross-view inconsistency of independently edited images.',False),
('Skull multiview comparison — already selected','skull_comparison.png','Same checkpoint at 20³, 32³, 40³ and 64³; higher resolutions are outside the training grid size.',False),
('Brick-size legend','artifacts/bunny/eight_pipelines/brick_types_legend.png','Colorblind-friendly size palette. Blue-shaded renderings use decorative colors instead of this size mapping.',False)]
body=['<!doctype html><meta charset="utf-8"><title>Report figure review</title><style>body{font:17px system-ui;max-width:1200px;margin:35px auto;background:#eee}section{background:white;padding:24px;margin:24px 0}img{max-width:100%;max-height:850px;object-fit:contain}p{line-height:1.5}code{overflow-wrap:anywhere}</style><h1>Report figure candidates</h1><p>Click any figure to open its full-resolution original. Existing report and poster files are unchanged.</p>']
for i,(title,p,note,local) in enumerate(items,1):
 path=(O if local else R)/p
 if not path.exists():continue
 url=path.as_uri();body.append(f'<section><h2>{i}. {html.escape(title)}</h2><p>{html.escape(note)}</p><a href="{url}"><img src="{url}" loading="lazy"></a><p><code>{html.escape(str(path))}</code></p></section>')
(O/'index.html').write_text('\n'.join(body))
print(O/'index.html')
