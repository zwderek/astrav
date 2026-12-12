# Air-Gapped HPC Apptainer Deployment

Academic SLURM clusters run unprivileged **Apptainer** containers on air-gapped compute nodes without outbound internet access. Because `sandbox-runtime` pre-bakes offline `astropy.cfg` (`allow_internet = False`), bundles `astropy-iers-data`, seeds Matplotlib font caches into `/tmp/mpl` in `<2 ms`, and sets `chmod -R a+rX /app/.venv /opt/astrav`, it converts directly to an Apptainer `.sif` image with zero Dockerfile changes.

## 1. Build `.sif` Image

From an OCI registry on an HPC login node:

```bash
apptainer build astrav-sandbox.sif docker://ghcr.io/astrav-org/astrav-sandbox:dev
```

Or from a local OCI archive exported on a workstation:

```bash
docker buildx build --platform linux/amd64 --target sandbox-runtime \
  -t astrav-sandbox:local --output type=oci,dest=astrav-sandbox.oci.tar -f docker/Dockerfile .
apptainer build astrav-sandbox.sif oci-archive://astrav-sandbox.oci.tar
```

## 2. Execute Offline Batch on SLURM Compute Nodes

```bash
mkdir -p "${SLURM_TMPDIR}/tmp"
apptainer exec \
  --containall \
  --no-home \
  --cleanenv \
  --env OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,PYTHONHASHSEED=0,ASTROPY_ALLOW_INTERNET=False \
  --bind "${SLURM_TMPDIR}/tmp:/tmp:rw" \
  --bind "${SCRATCH}/inputs:/inputs:ro" \
  --bind "${SCRATCH}/outputs:/outputs:rw" \
  astrav-sandbox.sif \
  /usr/local/bin/sandbox-entrypoint.sh astrav-sandbox run-batch /inputs/batch.json /outputs
```

Select the packaged `hpc_slurm` runtime profile (`ASTRAV_PROFILE=hpc_slurm`) to activate `ApptainerHpcSandboxRunner`, `SlurmShardStateStore`, and offline-only tool routing.
