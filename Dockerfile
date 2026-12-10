# syntax=docker/dockerfile:1

ARG BASE_IMAGE=nvidia/cuda:12.4.1-devel-ubuntu22.04
FROM ${BASE_IMAGE}

ARG TORCH_VERSION=2.5.1
ARG TORCH_CUDA=cu124
ARG INSTALL_SLIM=1
ARG INSTALL_RELATE=1
ARG INSTALL_SINGER=1

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH="/root/.cargo/bin:/usr/local/bin:${PATH}"

# -----------------------------------------------------------------------------
# 1. System dependencies, Python 3.10, C/C++ toolchain, and Rust (for pgml)
# -----------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        ninja-build \
        git \
        curl \
        ca-certificates \
        pkg-config \
        zlib1g-dev \
        libbz2-dev \
        liblzma-dev \
        libcurl4-openssl-dev \
        libssl-dev \
        libgsl-dev \
        tabix \
        python3.10 \
        python3.10-dev \
        python3-pip \
        python3-venv \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 \
    && python3 -m pip install --upgrade pip setuptools wheel maturin \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# 2. External C++ population genetics tools: SLiM, Relate, SINGER
# -----------------------------------------------------------------------------
WORKDIR /opt/popgen_src

RUN if [ "${INSTALL_SLIM}" = "1" ]; then \
        git clone --depth 1 https://github.com/MesserLab/SLiM.git \
        && mkdir -p SLiM/build && cd SLiM/build \
        && cmake -DCMAKE_INSTALL_PREFIX=/usr/local .. \
        && make -j"$(nproc)" \
        && make install \
        && cd /opt/popgen_src && rm -rf SLiM; \
    fi

RUN if [ "${INSTALL_RELATE}" = "1" ]; then \
        git clone --depth 1 https://github.com/MyersGroup/relate.git \
        && mkdir -p relate/build && cd relate/build \
        && cmake .. -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
        && make -j"$(nproc)" \
        && cp -a /opt/popgen_src/relate/bin/* /usr/local/bin/ \
        && cd /opt/popgen_src && rm -rf relate; \
    fi

RUN if [ "${INSTALL_SINGER}" = "1" ]; then \
        git clone --depth 1 https://github.com/kilmoretrout/SINGER.git \
        && cd /opt/popgen_src/SINGER/SINGER/SINGER \
        && g++ -std=c++17 -O3 -DNDEBUG -ffp-contract=off -flto=auto *.cpp -o singer \
        && chmod +x singer singer_master convert_to_tskit \
        && cp -a singer singer_master convert_to_tskit index_vcf.py merge_ARG.py /usr/local/bin/ \
        && cd /opt/popgen_src && rm -rf SINGER; \
    fi

# -----------------------------------------------------------------------------
# 3. PyTorch & PyTorch Geometric
# -----------------------------------------------------------------------------
RUN if [ "${TORCH_CUDA}" = "cpu" ]; then \
        pip install "torch==${TORCH_VERSION}" torchvision torchaudio \
            --index-url https://download.pytorch.org/whl/cpu; \
    else \
        pip install "torch==${TORCH_VERSION}" torchvision torchaudio \
            --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"; \
    fi \
    && pip install torch_geometric \
    && pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
        -f "https://data.pyg.org/whl/torch-${TORCH_VERSION}+${TORCH_CUDA}.html"

# -----------------------------------------------------------------------------
# 4. Python requirements
# -----------------------------------------------------------------------------
WORKDIR /workspace/popgenml
COPY requirements.txt ./
RUN pip install -r requirements.txt \
    && pip install \
        h5py \
        networkx \
        newick \
        POT \
        prettytable \
        scikit-learn \
        scipy \
        seaborn \
        seriate \
        tqdm \
        jupyterlab \
        ipykernel

# -----------------------------------------------------------------------------
# 5. Copy repo, compile discoal + Rust pgml extension, and install popgenml
# -----------------------------------------------------------------------------
COPY . /workspace/popgenml

# Compile discoal C binary into /usr/local/bin
RUN cd /workspace/popgenml/simulators/discoal \
    && make clean \
    && make \
    && cp discoal /usr/local/bin/discoal \
    && chmod +x /usr/local/bin/discoal

# Install popgenml (with bundled Rust extension popgenml.pgml via maturin)
RUN pip install --no-deps --no-build-isolation -e /workspace/popgenml \
    && rm -rf /workspace/popgenml/pgml/target

# Verify installation
RUN which discoal \
    && ( [ "${INSTALL_SLIM}" != "1" ] || which slim ) \
    && ( [ "${INSTALL_RELATE}" != "1" ] || which Relate ) \
    && ( [ "${INSTALL_SINGER}" != "1" ] || which singer ) \
    && python3 -c "import popgenml, torch, torch_geometric; from popgenml import pgml; print('popgenml environment ready!')"

EXPOSE 8888
CMD ["/bin/bash"]
