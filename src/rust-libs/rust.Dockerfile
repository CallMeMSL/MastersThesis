FROM python:3.11

RUN apt-get update && \
    apt-get install -y curl && \
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y

ENV PATH="/root/.cargo/bin:${PATH}" \
    CARGO_HOME="/root/.cargo" \
    RUSTUP_HOME="/root/.rustup"

RUN curl -L https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.1.0%2Bcpu.zip -o libtorch.zip && \
    unzip -q libtorch.zip && \
    rm libtorch.zip

ENV LIBTORCH="/libtorch"
ENV LD_LIBRARY_PATH="${LIBTORCH}/lib:${LD_LIBRARY_PATH}"

RUN rustc --version && cargo --version

WORKDIR /app

CMD ["bash"]