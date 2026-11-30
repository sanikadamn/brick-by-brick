# Download the dataset
python download.py \
    --out /opt/dlami/nvme/brick-by-brick/raw

# Convert it into voxel inputs and targets
python prepare.py \
    --raw /opt/dlami/nvme/brick-by-brick/raw \
    --out /opt/dlami/nvme/brick-by-brick/prepared

# Validate the prepared samples
python validate_data.py \
    --data /opt/dlami/nvme/brick-by-brick/prepared

# Generate three sample visualizations
python visualize.py \
    --data /opt/dlami/nvme/brick-by-brick/prepared \
    --out /opt/dlami/nvme/brick-by-brick/previews \
    --count 3

# Check batching and a forward/backward pass
python example_batch.py \
    --data /opt/dlami/nvme/brick-by-brick/prepared \
    --batch-size 8
    
python prepare_joint.py \
  --data /opt/dlami/nvme/brick-by-brick/prepared \
  --out /opt/dlami/nvme/brick-by-brick/prepared_joint85