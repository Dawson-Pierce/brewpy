ARG BREW_IMAGE=brew:local
FROM ${BREW_IMAGE}

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-dev python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH="/app/brewpy" \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app/brewpy
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY . .
# Headers, annotations, and archive all come from the same BREW image.
RUN ln -s /opt/brew brew
ARG BUILD_JOBS=2
RUN cmake -S . -B /tmp/brewpy-build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DBREW_PREBUILT_LIBRARY=/opt/brew/lib/libbrew.a \
        -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
        -DPython3_EXECUTABLE=/opt/venv/bin/python \
    && cmake --build /tmp/brewpy-build --parallel ${BUILD_JOBS} \
    && rm -rf /tmp/brewpy-build
CMD ["python", "test.py"]
