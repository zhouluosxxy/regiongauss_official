# RegionGaussian

RegionGaussian is a distractor-free 3D scene reconstruction method built on 3D Gaussian Splatting. It uses cross-view opacity cues and SAM region labels to reduce the influence of inconsistent content.

## Project page and results

Visit the [RegionGaussian project page](https://zhouluosxxy.github.io/regiongauss_official/) for results on the RobustNeRF and NeRF On-the-go datasets. Each scene card links to its 30k checkpoint for download and a complete report where you can view the training and held-out rendered views.

## Requirements

- Linux or Windows (Linux is recommended for building the CUDA extensions)
- NVIDIA GPU and a CUDA toolkit compatible with the installed PyTorch version
- Conda, Git, and 7-Zip (`7z`) for the Corner example

## Install

```bash
git clone https://github.com/zhouluosxxy/regiongauss_official.git
cd regiongauss_official

conda create -n regiongauss python=3.11 -y
conda activate regiongauss
```

Install the PyTorch and torchvision build matching your CUDA setup using the [official selector](https://pytorch.org/get-started/locally/), then install the project dependencies and CUDA extensions:

```bash
pip install -r requirements.txt
pip install --no-build-isolation git+https://github.com/graphdeco-inria/diff-gaussian-rasterization.git
pip install --no-build-isolation git+https://gitlab.inria.fr/bkerbl/simple-knn.git
```

Check that PyTorch can access the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Download the example data

Download `corner_amg.rar` from the **Data & Results** link on the [project page](https://zhouluosxxy.github.io/regiongauss_official/), place it in the repository root, and extract it:

```bash
7z x corner_amg.rar -odata
```

The extracted scene contains the input images, COLMAP reconstruction, and SAM region labels expected by the training command.

## Train

```bash
python train.py -s data/corner_amg -m output/corner_amg --sam_root data/corner_amg/mask --eval --disable_viewer --report_every 30000
```

Training runs for 30,000 iterations by default. The final checkpoint and HTML report are written under `output/corner_amg/`.

## Render and evaluate (optional)

```bash
python render.py -m output/corner_amg --skip_train
python metrics.py -m output/corner_amg
```

## License

Research and non-commercial use only. See [LICENSE.md](LICENSE.md).
