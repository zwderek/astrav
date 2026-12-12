#!/bin/sh
set -eu

# Prepare writable scratch directories on tmpfs (Docker) or $SLURM_TMPDIR (Apptainer)
mkdir -p /tmp/mpl /tmp/astropy_cache /tmp/.cache

# Seed pre-baked Matplotlib fontlist into writable /tmp/mpl (<2 ms) so os.W_OK passes offline
if [ -d /opt/astrav/seed/matplotlib ]; then
    cp -rn /opt/astrav/seed/matplotlib/. /tmp/mpl/ 2>/dev/null \
        || cp -r /opt/astrav/seed/matplotlib/. /tmp/mpl/ 2>/dev/null \
        || true
fi

exec "$@"
