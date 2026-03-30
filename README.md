# Task 1 PointNet baseline (depth -> point cloud -> 10-class classification)

## Files
- `dataloader.py`: depth-only dataset, converts depth maps to point clouds
- `model.py`: PointNet classifier with input transform and feature transform
- `train.py`: training script
- `test.py`: evaluation script

## Expected dataset layout
This code assumes the same layout as the original coursework loader, except that Task 1 only uses `depth` images:

```text
root_dir/
  .../
    G01_call/
      depth/
        frame_0001.png
        frame_0002.png
    G02_dislike/
      depth/
        frame_0001.png
```

## Train
```bash
python src/train.py \
  --root_dir dataset \
  --save_dir runs/task1_pointnet \
  --epochs 50 \
  --batch_size 64 \
  --num_points 4096 \
  --feature_transform
```

```bash
python src/train.py \
  --root_dir dataset \
  --save_dir runs/task1_pointnet2 \
  --epochs 100 \
  --batch_size 16 \
  --num_points 1024 \
  --model modified \
  --resume runs/task1_pointnet2/last_model.pth
```

```bash
python src/train.py \
  --root_dir dataset \
  --save_dir runs/task1_pointnet2 \
  --epochs 50 \
  --batch_size 64 \
  --num_points 4096 \
  --model modified 
  ```
  
## Evaluate
```bash
python src/train.py \
  --root_dir dataset \
  --model modified \
  --test_only \
  --ckpt runs/task1_pointnet2/best_model.pth \
  --eval_split val
```

## Notes
- This is a baseline PointNet implementation in the style of the ModelNet tutorial.
- Because no camera intrinsics are provided here, the point cloud uses normalized image coordinates `(x, y)` plus normalized depth `z`.
- If your depth PNG is metric 16-bit depth, update the normalization rule in `load_depth()`.


## viualize and debug
python src/visualize_dataloader_extraction.py --root_dir dataset --split val --random_n 10

python src/visualize_misclassified.py --root_dir dataset --ckpt runs/task1_pointnet2/best_model.pth --model modified --split val --max_show 50 --save_dir runs/task1_pointnet2/mis_vis --no_show



## two layer test
python src/analyze_depth_two_layer_structure.py \
  --root_dir dataset \
  --save_details

python src/visualize_depth_two_layer_results.py \
  --analysis_json runs/depth_two_layer_analysis/per_sample_results.json \
  --show_good 10 \
  --show_bad 10