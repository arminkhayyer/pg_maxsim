# PostgreSQL + pgvector + pg_maxsim
#   docker build -t pg_maxsim .
#   docker build --build-arg PG_MAJOR=18 -t pg_maxsim:pg18 .
ARG PG_MAJOR=17

FROM pgvector/pgvector:pg${PG_MAJOR} AS build
ARG PG_MAJOR
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential "postgresql-server-dev-${PG_MAJOR}" \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
# SIMD kernels are selected at runtime, so this build runs on any CPU of the target architecture.
ARG OPTFLAGS="-O3"
RUN make OPTFLAGS="${OPTFLAGS}" -j"$(nproc)" \
    && make OPTFLAGS="${OPTFLAGS}" install DESTDIR=/out

FROM pgvector/pgvector:pg${PG_MAJOR}
COPY --from=build /out/ /
