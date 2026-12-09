python -m brickbybrick.viz.audit_checkpoint \
  --checkpoint "$HOME/brick-by-brick/brick_runs/joint85_c32_wd1e3/best.pt" \
  --data /opt/dlami/nvme/brick-by-brick/prepared_joint85 \
  --split test \
  --index 0 \
  --out "$HOME/brick-by-brick/brick_audits/joint85_test0" \
  --device cuda
  
  
  