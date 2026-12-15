# Optimized Minimal 4D Gaussian Splatting

Minseo Lee*, Byeonghyeon Lee*, Lucas Yunkyu Lee, Eunsoo Lee, Sangmin Kim, Seunghyeon Song, Joo Chan Lee, Jong Hwan Ko, Jaesik Park, and Eunbyung Park†

[Project Page](https://minshirley.github.io/OMG4/) &nbsp; [Paper](https://arxiv.org/abs/2510.03857)

![Teaser](https://github.com/MinShirley/OMG4/blob/main/assets/teaser.jpg?raw=true)

Our code is built based on [4D-GS](https://github.com/fudan-zvg/4d-gaussian-splatting)


## Setup
We ran the experiments in the following environment:
```
- ubuntu: 20.04
- python: 3.11
- cuda: 12.1
- pytorch: 2.5.1  ( > 2.5.0 is required for svq)
- GPU: RTX 3090
```
The code has also been tested with CUDA 12.8 / PyTorch 2.7.1 on NVIDIA B200.

###  1. Installation
```
conda create -n OMG4 python=3.11
conda activate OMG4
pip install "setuptools<75"
pip install -r requirements.txt
```
The CUDA rasterizer (`diff-gaussian-rasterization`) is compiled automatically on the first run.

Then, please download the pretrained 4D-GS weight and gradients.  
You can download the weights from [Google Drive](https://drive.google.com/drive/folders/1WB7WYOUlvemfYZE35lkl_WV4fiF3p68v?usp=sharing).


### 2. Data preparation

#### N3DV
Download a scene from [Neural 3D Video](https://github.com/facebookresearch/Neural_3D_Video) and place it under `data/N3V/$scene_name`:
```
data/N3V/$scene_name
├── cam00.mp4
├── cam01.mp4
├── ...
└── poses_bounds.npy
```

Data preprocessing follows the method used in [4D-GS](https://github.com/fudan-zvg/4d-gaussian-splatting):
```
python script/npy2pose.py data/N3V/$scene_name
```

After running the script, the directory structure will look like this:
```
data/N3V/$scene_name
├── cam00.mp4
├── cam01.mp4
├── ...
├── poses_bounds.npy
├── transforms_train.json
├── transforms_test.json
└── images
    ├── cam00_0000.png
    ├── cam00_0001.png
    ├── ...
```
The N3DV configs train and evaluate at half resolution (1352x1014, `resolution: 2`).

#### ENeRF-Outdoor
Request the dataset from [ENeRF](https://github.com/zju3dv/ENeRF/blob/master/docs/enerf_outdoor.md) and place a sequence under `data/enerf_outdoor_raw/$scene_name`:
```
data/enerf_outdoor_raw/$scene_name
├── images
│   ├── 00
│   │   ├── 000000.jpg
│   │   ├── ...
│   ├── ...
│   └── 17
└── optimized
    ├── intri.yml
    └── extri.yml
```

Each sequence is split into 300-frame chunks (`--start 0, 300, 600, 900`). Undistort a chunk with:
```
python script/enerf2undistorted.py \
  --src data/enerf_outdoor_raw/$scene_name \
  --dst data/enerf_outdoor/$scene_name \
  --start 0 --num_frames 300
```

which produces:
```
data/enerf_outdoor/$scene_name
├── undistorted
│   ├── c000_f000000.png
│   ├── ...
├── dense_manual
│   ├── cameras.txt
│   └── images.txt
└── colmap_0
    └── dense
        └── points3d.ply
```
View 8 is held out as the test view.

### 3. Training
Gradient (2D mean, t) should be calculated in advance to sample important Gaussians.
If you want to compute gradients, run the following command
```
python compute_gradient.py \
  --config ./configs/dynerf/cook_spinach.yaml \
  --start_checkpoint PATH_TO_4DGS_PRETRAINED \
  --out_path PATH_TO_GRADIENT
```

Once you compute gradients (or download provided gradients), please set --grad to your gradient path, not to compute them repeatedly.
```
python train.py \
  --config ./configs/dynerf/cook_spinach.yaml \
  --start_checkpoint PATH_TO_4DGS_PRETRAINED \
  --grad PATH_TO_GRADIENT \
  --out_path ./cook_spinach_comp
```
You can check the result (w/ various metrics, encoded model size, etc.) at **./res.txt**

The sampling ratio and pruning threshold are read from the config (`keep_ratio`, `v_cutoff`, `t_cutoff`) and can be overridden with `--GS` and `--GP`.

For ENeRF-Outdoor, pretrained 4D-GS weights are not provided; train a 4D-GS model on each 300-frame chunk first.
Pass the first frame of the chunk with `--start_frame`. If `--grad` is omitted, the gradients are computed at the start of training (or use `compute_gradient.py` with the same `--start_frame`):
```
python train.py \
  --config ./configs/enerf/actor1_4.yaml \
  --start_checkpoint PATH_TO_4DGS_PRETRAINED \
  --out_path ./actor1_4_frame0_comp \
  --start_frame 0 --GS 0.2 --GP 0.9 --beta 3000 --merge_skip_ops \
  --net_lr 0.001 --net_feature_lr 0.0025
```

### 4. Evaluation
At the end of training, the evaluation process is implemented. Or you can evaluate the trained model with the encoded "comp.xz" file with the following command
```
python test.py \
--config ./configs/dynerf/cook_spinach.yaml \
--comp_checkpoint ./cook_spinach_comp/comp.xz
```

For ENeRF-Outdoor:
```
python test.py \
--config ./configs/enerf/actor1_4.yaml \
--comp_checkpoint ./actor1_4_frame0_comp/comp.xz \
--start_frame 0
```

The weights reported in our paper are available for download on [Google Drive](https://drive.google.com/drive/folders/15uj27s0G25wePbT5zL4PRe6CWbeTrbKJ?usp=sharing):
```
OMG4_RTGS_weights
├── N3DV
│   ├── Large
│   │   ├── coffee_martini.xz
│   │   ├── cook_spinach.xz
│   │   └── ...
│   ├── Medium
│   ├── Small
│   └── Tiny
└── ENeRF
    ├── actor1_4_frame0.xz
    ├── actor1_4_frame300.xz
    └── ...
```
The N3DV models come in four sizes, trained with the following sampling ratio (`--GS`) / pruning threshold (`--GP`):

| Model | `--GS` | `--GP` |
|---|---|---|
| Large | 0.2 | 0.7 |
| Medium | 0.2 | 0.8 |
| Small | 0.3 | 0.9 |
| Tiny | 0.2 | 0.9 |

ENeRF-Outdoor checkpoints are named `$scene_frame$start`; evaluate them with the matching `--start_frame`:
```
python test.py \
--config ./configs/dynerf/cook_spinach.yaml \
--comp_checkpoint ./OMG4_RTGS_weights/N3DV/Large/cook_spinach.xz

python test.py \
--config ./configs/enerf/actor1_4.yaml \
--comp_checkpoint ./OMG4_RTGS_weights/ENeRF/actor1_4_frame300.xz \
--start_frame 300
```

To evaluate OMG4-FTGS using a trained model, you can use the provided checkpoints.
The checkpoints are available on [Google Drive](https://drive.google.com/drive/folders/1PeAm26s6p-VvZyH2TP7wLodXENk5w8QJ?usp=sharing):
```
OMG4_FTGS_weights
└── N3DV
    ├── Large
    │   ├── coffee_martini.xz
    │   ├── cook_spinach.xz
    │   └── ...
    ├── Medium
    ├── Small
    └── Tiny
```

| Model | `--GS` | `--GP` |
|---|---|---|
| Large | 0.5 | 0.6 |
| Medium | 0.7 | 0.8 |
| Small | 0.5 | 0.8 |
| Tiny | 0.4 | 0.8 |

```
python -m OMG4_FTGS.test \
    --comp_checkpoint ./OMG4_FTGS_weights/N3DV/Large/cook_spinach.xz \
    --data_path data/N3V/cook_spinach
```

For ENeRF-Outdoor, use the data produced by `script/enerf2undistorted.py` and pass the first frame of the chunk with `--start_frame`:
```
python -m OMG4_FTGS.test \
    --comp_checkpoint PATH_TO_FTGS_CHECKPOINT \
    --data_path data/enerf_outdoor/actor1_4 \
    --start_frame 0
```
OMG4-FTGS renders with [gsplat](https://github.com/nerfstudio-project/gsplat), whose CUDA kernels are compiled on the first run.
