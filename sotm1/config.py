"""Local data paths (uncommitted): JSON file named by $SOTM1_PATHS
(default /workspace/sot_m1_work/paths.json); see paths.example.json."""
import json
import os

WORK = os.environ.get("SOTM1_WORK", "/workspace/sot_m1_work")
PATHS = json.load(open(os.environ.get("SOTM1_PATHS", os.path.join(WORK, "paths.json"))))
NU_ROOT = PATHS["nuscenes_root"]
TRACKER_CSV = {tuple(k.split("/")): v for k, v in PATHS["dumps"].items()}
