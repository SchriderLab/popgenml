# popgenml

A repo with tools to simulate population genetic scenarios, apply popular inference routines such as Relate and SINGER, and to train machine learning inference models all from within Python. 


Includes support for popular popgen simulators:

* [msprime](https://github.com/tskit-dev/msprime)
* [SLiM](https://github.com/MesserLab/SLiM)
* [discoal](https://github.com/kr-colab/discoal)

Python wrappings for popular tree sequence inference routines:

* [Relate](https://myersgroup.github.io/relate/index.html) 
* [SINGER](https://github.com/popgenmethods/SINGER) 

Formatting routines:

* Computation of windowed population genetic statistics (such as LD or the site frequency spectrum)
* Seriation
* Linear sum assignment for subpopulations
* FW encoding of inferred or ground truth genealogical trees (https://www.pnas.org/doi/10.1073/pnas.1922851117)
* Conversions between TSKit trees and distance matrices and graphs (node and edge sets)

Inference models:

* ResNet for inference on genotype matrices
* UNet from (https://pmc.ncbi.nlm.nih.gov/articles/PMC9979274/)
* GCN models from (https://academic.oup.com/mbe/article/41/11/msae223/7845315)

See the [tutorials](https://github.com/SchriderLab/popgenml/tree/main/tutorials/) folder for examples as Jupyter notebooks.  The documentation and API reference can be found at https://popgenml.readthedocs.io/en/latest/

## Installation

### Linux

To run simulations and inference routines utilizing SLiM, Relate, and SINGER, you must have their C++ binaries installed. We provide an automated installation script that compiles and installs these tools to your local user environment (`~/.local/bin`).

We recommend installing through Anaconda (https://www.anaconda.com/docs/getting-started/anaconda/install/linux-install).

First, ensure you have standard C++ build tools and Rust (`cargo`, via [rustup.rs](https://rustup.rs/), needed to compile the bundled `popgenml.pgml` extension) installed on your system. For Debian/Ubuntu:

```bash
sudo apt-get update
sudo apt-get install build-essential cmake git zlib1g-dev
```

Then, create a fresh environment with Python 3.10 or greater and run the provided installation script from the root of this repo:

```bash
conda create -n "popgenml" python=3.10
conda activate popgenml

# make sure to run the shell script from within your conda environment
chmod +x setup.sh
./setup.sh
```

### Docker

Prebuilt images with Python 3.10, PyTorch, PyTorch Geometric, the Rust `pgml` extension, `popgenml`, and all external binaries (`SLiM`, `Relate`, `SINGER`, and `discoal`) are hosted on GitHub Container Registry:

* **GPU (CUDA 12.4):** `ghcr.io/schriderlab/popgenml:latest`
* **CPU-only:** `ghcr.io/schriderlab/popgenml:cpu`

#### Pull and Run Prebuilt Images

```bash
# GPU image (requires NVIDIA Container Toolkit on the host)
docker pull ghcr.io/schriderlab/popgenml:latest
docker run --rm -it --gpus all -v "$(pwd):/workspace/work" -w /workspace/work \
  ghcr.io/schriderlab/popgenml:latest

# CPU-only image
docker pull ghcr.io/schriderlab/popgenml:cpu
docker run --rm -it -v "$(pwd):/workspace/work" -w /workspace/work \
  ghcr.io/schriderlab/popgenml:cpu
```

Verify the environment inside the container:

```bash
python -c "import torch, popgenml; from popgenml import pgml; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"
which slim Relate singer_master discoal
```

To launch JupyterLab (`http://localhost:8888`) using the prebuilt image:

```bash
docker run --rm -it --gpus all -p 8888:8888 \
  -v "$(pwd):/workspace/work" -w /workspace/work \
  ghcr.io/schriderlab/popgenml:latest \
  jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NotebookApp.token=''
```

#### Build Locally

A [Dockerfile](Dockerfile) and [docker-compose.yml](docker-compose.yml) are also provided if you want to build the image from source:

```bash
# Build GPU image (default: CUDA 12.4)
docker build -t popgenml:latest .

# Or build a CPU-only image
docker build -t popgenml:cpu \
  --build-arg BASE_IMAGE=ubuntu:22.04 \
  --build-arg TORCH_CUDA=cpu .

# Launch JupyterLab via docker compose
docker compose up jupyter
```

Optional build arguments:
* `INSTALL_SLIM=0`, `INSTALL_RELATE=0`, `INSTALL_SINGER=0`: skip compiling/installing specific external tools.
* `TORCH_VERSION` / `TORCH_CUDA`: override the PyTorch version or CUDA wheel index (default `2.5.1` / `cu124`).


