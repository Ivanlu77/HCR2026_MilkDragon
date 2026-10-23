#!/usr/bin/env bash
# Install server deps into the lerobot env and verify.
source ~/miniforge3/etc/profile.d/conda.sh
conda activate lerobot
echo "pip installing..."
pip install -r ~/webctl/requirements.txt
echo "--- verify ---"
python - <<'PY'
import importlib.util as u
ok = bool(u.find_spec("fastapi") and u.find_spec("uvicorn"))
print("RESULT:", "HAVE fastapi+uvicorn" if ok else "MISSING")
PY
echo "SETUP_DONE"
