"""T1 paso 1: shas, versiones, registro de desviacion. Solo lectura."""
import hashlib
import json
import sys

REPO = "/mnt/datos/encargos/forja/cawi_v02/repo/experiments/v0_1_minimal/"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


for p in ["deviations/run_cawi_v0min.py.pre_b1fix_175c7df9", "code/run_cawi_v0min.py",
          "code/cawi_core.py", "code/cawi_data_verifiers.py", "code/cawi_g5_runner.py", "code/cawi_g5_worker.py"]:
    print(sha(REPO + p)[:16], p)

try:
    import torch
    print("torch", torch.__version__)
except Exception as e:
    print("torch NO:", e)
try:
    import transformers
    print("transformers", transformers.__version__)
except Exception as e:
    print("transformers NO:", e)
print(sys.version)

d = json.load(open(REPO + "deviations/deviation_record.json"))
print(json.dumps(d, indent=1)[:3500])
res = json.load(open(REPO + "results/resultados_v0min.json"))
print("meta keys:", list(res.get("metadata", {}).keys()))
print({k: v for k, v in res.get("metadata", {}).items() if "sha" in k or "version" in k})
