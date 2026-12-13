#!/usr/bin/env bash
# One-time setup: venv, packages, ImageNet weights, public datasets. Idempotent.
set -e
export RAMAN_ROOT=${RAMAN_ROOT:-/workspace/raman}
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$RAMAN_ROOT"
[ -d venv ] || python3 -m venv --system-site-packages venv
source venv/bin/activate
pip install -q -r "$HERE/requirements.txt"
python - <<'PY'
import torchvision.models as m
for f,w in [(m.vgg16,"IMAGENET1K_V1"),(m.alexnet,"IMAGENET1K_V1"),(m.resnet50,"IMAGENET1K_V1"),(m.vit_b_16,"IMAGENET1K_V1"),(m.swin_t,"IMAGENET1K_V1")]:
    f(weights=w); print("weights ok", f.__name__)
from raman_data import raman_data as rd
for n in ["covid19_salvia","alzheimer","parkinson","comfile_stroke","liver_cancer_raman"]:
    rd(n); print("dataset ok", n)
PY
