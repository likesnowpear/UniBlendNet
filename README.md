# UniBlendNet – NTIRE 2026 Ambient Lighting Normalization Challenge

This repository provides the official inference code for our NTIRE 2026 submission. 

## 1. Download Pretrained Weights

Please download the required weights from the following Google Drive link:

https://drive.google.com/drive/folders/1H77yspvu-7FMP0OPlz7aIbrItxaaTiok

After downloading, place the files into the `weights` directory with the following structure:

```
UniBlendNet/
├── weights/
│   ├── checkpoint.pt
│   └── uniconvnet_xl.pth
```

## 2. Prepare Test Data

Place all test images into a folder named `test` under the project root directory:

```
UniBlendNet/
├── test/
│   ├── 0001.png
│   ├── 0002.png
│   └── ...
```

The output images will be saved with identical filenames.


## 3. Environment Setup

We recommend using Python 3.10.

Install required dependencies:

```
pip install -r requirements.txt
```

## 4. Install DCNv3 (Required)

This project depends on DCNv3 (Deformable Convolution v3). Please compile and install it manually:

```
cd ops_dcnv3
python setup.py install
```

Important notes:
- CUDA must be correctly installed and compatible with PyTorch.
- Compilation must succeed; otherwise inference will fail.


## 5. Run Inference

After preparing the environment, weights, and test data, run:

```
python inference.py
```

## 6. Output

The enhanced results will be saved in:

```
UniBlendNet/
├── results/
│   ├── 0001.png
│   ├── 0002.png
│   └── ...
```

Each output corresponds directly to the input image with the same filename.


## 7. Notes for Evaluation

- Ensure that the weights are correctly placed before running inference.
- Ensure DCNv3 is successfully compiled.
- The code is designed for single-GPU inference but also supports DataParallel automatically if multiple GPUs are available.
- No training code or additional dependencies are required for evaluation.


## 8. Contact

If there are any issues regarding reproducibility, please contact the authors.