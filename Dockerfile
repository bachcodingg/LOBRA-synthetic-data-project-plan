# Reproducible runs for lobra-synth (Technical Plan v2: Docker).
#   docker build -t lobra-synth .                          # full stack (SDV, CTGAN on CPU)
#   docker build --build-arg WITH_GEN=0 -t lobra-synth .   # core only (fast, used by CI)
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/results:/app/results" lobra-synth make all
FROM python:3.12-slim

ARG WITH_GEN=1
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
#run the update 
RUN apt-get update \
 && apt-get install -y --no-install-recommends make git libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
#check requiremetns 
COPY requirements*.txt ./
RUN pip install -r requirements.txt \
 && if [ "$WITH_GEN" = "1" ]; then \
      pip install torch --index-url https://download.pytorch.org/whl/cpu \
      && pip install -r requirements-gen.txt; \
    fi

COPY . .

# Real data is mounted at runtime into /app/data; it is never baked into the image.
CMD ["make", "test", "audit-fixture"]
# Full image: docker run --rm lobra-synth make e2e-fixture
