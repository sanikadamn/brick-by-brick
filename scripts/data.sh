# Download the dataset
python scripts/download.py \
    --out /opt/dlami/nvme/brick-by-brick/raw

# Convert it into voxel inputs and targets
python -m brickbybrick.voxel.prepare \
    --raw /opt/dlami/nvme/brick-by-brick/raw \
    --out /opt/dlami/nvme/brick-by-brick/prepared

# Validate the prepared samples
python -m brickbybrick.voxel.validate_data \
    --data /opt/dlami/nvme/brick-by-brick/prepared

# Generate three sample visualizations
python -m brickbybrick.viz.visualize \
    --data /opt/dlami/nvme/brick-by-brick/prepared \
    --out /opt/dlami/nvme/brick-by-brick/previews \
    --count 3

# Check batching and a forward/backward pass
python -m brickbybrick.voxel.example_batch \
    --data /opt/dlami/nvme/brick-by-brick/prepared \
    --batch-size 8
    
python -m brickbybrick.joint.prepare \
  --data /opt/dlami/nvme/brick-by-brick/prepared \
  --out /opt/dlami/nvme/brick-by-brick/prepared_joint85