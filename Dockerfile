FROM pgvector/pgvector:pg17

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        postgresql-server-dev-17 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /tmp/pg_maxsim
COPY . .

# Portable -O3 build by default for multi-arch Docker; pass --build-arg OPTFLAGS="-O3 -mavx2 -mfma -mpopcnt" on x86_64 AVX2 hosts
ARG OPTFLAGS="-O3"
RUN make OPTFLAGS="${OPTFLAGS}" install \
    && rm -rf /tmp/pg_maxsim

WORKDIR /
