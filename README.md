# EdgeFace ONNX

[![Downloads](https://img.shields.io/github/downloads/yakhyo/edgeface-onnx/total.svg?label=Downloads)](https://github.com/yakhyo/edgeface-onnx/releases)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![GitHub](https://img.shields.io/badge/GitHub-yakhyo-black.svg?logo=github)](https://github.com/yakhyo)

> [!TIP]
> The models and functionality in this repository are **integrated into [UniFace](https://github.com/yakhyo/uniface)**, a unified face analysis library for Python.<br>
> [![PyPI Version](https://img.shields.io/pypi/v/uniface.svg)](https://pypi.org/project/uniface/) [![GitHub Stars](https://img.shields.io/github/stars/yakhyo/uniface)](https://github.com/yakhyo/uniface/stargazers) [![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

ONNX Runtime inference for [EdgeFace](https://github.com/otroshi/edgeface) face recognition. Uses [UniFace](https://github.com/yakhyo/uniface) for face detection and alignment.

## Models

ONNX weights exported from official PyTorch weights. Download via `bash download.sh` or from [Releases](https://github.com/yakhyo/edgeface-onnx/releases/tag/weights).

| Model | LFW(%) | CALFW(%) | CPLFW(%) | CFP-FP(%) | AgeDB30(%) | Size | Download |
| ----- | ------ | -------- | -------- | --------- | ---------- | ---- | -------- |
| EdgeFace-XXS | 99.57 | 94.83 | 90.27 | 93.63 | 94.92 | 4.9 MB | [Link](https://github.com/yakhyo/edgeface-onnx/releases/download/weights/edgeface_xxs.onnx) |
| EdgeFace-XS (γ=0.6) | 99.73 | 95.28 | 91.58 | 94.71 | 96.08 | 6.9 MB | [Link](https://github.com/yakhyo/edgeface-onnx/releases/download/weights/edgeface_xs_gamma_06.onnx) |
| EdgeFace-S (γ=0.5) | 99.78 | 95.55 | 92.48 | 95.74 | 97.03 | 14 MB | [Link](https://github.com/yakhyo/edgeface-onnx/releases/download/weights/edgeface_s_gamma_05.onnx) |
| EdgeFace-Base | 99.83 | 96.07 | 93.75 | 97.01 | 97.60 | 70 MB | [Link](https://github.com/yakhyo/edgeface-onnx/releases/download/weights/edgeface_base.onnx) |

## Installation

```bash
pip install -r requirements.txt
bash download.sh  # Download model weights
```

## Demo

### Aligned Faces (112x112)

| Einstein | Einstein | Marie Curie |
| :------: | :------: | :---------: |
| ![Einstein 1](assets/samples/einstein1_aligned.jpg) | ![Einstein 2](assets/samples/einstein2_aligned.jpg) | ![Marie Curie](assets/samples/curie_aligned.jpg) |

### Similarity Matrix

|    | p1   | p2   | p3    |
| -- | ---- | ---- | ----- |
| p1 | 1.00 | 0.55 | 0.02  |
| p2 | 0.55 | 1.00 | 0.07  |
| p3 | 0.02 | 0.07 | 1.00  |

> p1 and p2 are the same person (similarity: **0.55**), p3 is different.

## Usage

### CLI

```bash
python main.py assets/samples/einstein1.jpg assets/samples/einstein2.jpg
```

### Python API

```python
import cv2
from model import EdgeFace
from uniface import compute_similarity
from uniface.detection import SCRFD

detector = SCRFD()
recognizer = EdgeFace("weights/edgeface_xxs.onnx")

image1 = cv2.imread("image1.jpg")
image2 = cv2.imread("image2.jpg")
emb1 = recognizer.get_normalized_embedding(image1, detector.detect(image1)[0].landmarks)
emb2 = recognizer.get_normalized_embedding(image2, detector.detect(image2)[0].landmarks)

similarity = compute_similarity(emb1, emb2, normalized=True)
```

## Reference

- [EdgeFace](https://github.com/otroshi/edgeface) - Original PyTorch implementation
- [UniFace](https://github.com/yakhyo/uniface) - Face detection and alignment


## License

MIT License
