# SU-YOLO Space: SNN-based Satellite Detection with Event Camera Input

Adapted from [SU-YOLO](https://www.sciencedirect.com/science/article/pii/S0925231225009828) for ground-based space situational awareness (SSA) using event cameras (DVS).

## Architecture Changes from Original SU-YOLO

| Component | Original (Underwater) | Space/Event Version |
|---|---|---|
| Input | 3ch RGB, 320x320 | 2ch ON/OFF event histogram, 640x640 |
| Detection heads | 2 heads (stride 8, 16) | 3 heads: P1(stride-2, 32ch), P2(stride-4, 64ch), P3(stride-8, 256ch) |
| reg_max | 16 | 4 (satellites span 1-5px, narrow size range) |
| Preprocessing | Underwater denoiser (Denoise/FindPoints) | Local contrast normalization (suppress star background) |
| Bias init | 5 objects/image | 1 object/image (sparse satellite scenes) |
| DFL range | 0-64px | 0-16px at stride-4 |

## Key Design Decisions

- **P1 head (stride-2, 320x320 feature map)**: Critical for ground-based SSA where satellites are 1-5 pixel point sources. A 3px satellite becomes ~1.5 feature pixels at P1.
- **Dropped P4 (stride-16)**: No large objects exist in SSA domain. Reallocated compute to high-resolution heads.
- **32 channels at P1**: Satellites are binary signals (event cluster vs background). Rich features unnecessary.
- **Event camera advantage**: Stars are stationary (zero events), satellites move (clean ON/OFF spikes). SNR is orders of magnitude better than frame-based.

## Requirements

```
python == 3.8 or 3.9
cuda >= 11.8
pytorch >= 2.0.0
torchvision>=0.15.1
numpy >= 1.21.0
spikingjelly >= 0.0.0.0.12
```

## Usage

### Installation
```shell
pip install -r requirements.txt
```

### Training
```shell
python train.py --workers 4 --device 0 --batch 8 --data ./data/spark.yaml --img 640 --cfg models/detect/su-yolo-event.yaml --name satellite-det --epochs 300 --time-step 4
```

### Testing
```shell
python val.py --device 0 --batch 16 --data ./data/spark.yaml --img 640 --name satellite-det --weights './checkpoint.pt'
```

### Detection
```shell
python detect.py --device 0 --data ./data/spark.yaml --img 640 --weights './checkpoint.pt' --source ./path/to/event/frames
```

## Dataset

Event data pipeline: SPARK 3D renders -> Blender animation -> v2e (realistic DVS conversion) -> 2-channel ON/OFF histograms.

## Citation

```
@article{LI2025130310,
title = {SU-YOLO: Spiking neural network for efficient underwater object detection},
journal = {Neurocomputing},
volume = {644},
pages = {130310},
year = {2025},
issn = {0925-2312},
doi = {https://doi.org/10.1016/j.neucom.2025.130310},
url = {https://www.sciencedirect.com/science/article/pii/S0925231225009828},
author = {Chenyang Li and Wenxuan Liu and Guoqiang Gong and Xiaobo Ding and Xian Zhong},
}
```

Based on SU-YOLO by [Chenyang Li](https://github.com/CaoJu600). Original contact: `chenyang@ctgu.edu.cn` and `lwxfight@126.com`.
