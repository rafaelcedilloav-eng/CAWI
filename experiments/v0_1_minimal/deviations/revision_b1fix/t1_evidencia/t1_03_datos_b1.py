"""T1 paso 3: lo que dejaron las corridas reales de B1 / B2 / B3a, para contrastar con la definicion de B1.
Solo lectura de resultados_v0min.json. Imprime estructura primero y luego agregados.
"""
import json
import collections

R = "/mnt/datos/encargos/forja/cawi_v02/repo/experiments/v0_1_minimal/results/resultados_v0min.json"
d = json.load(open(R))
print("claves nivel 1:", list(d.keys()))


def find_runs(o, path=""):
    """Devuelve dicts con 'baseline' y 'seed' y 'commit_logs'."""
    out = []
    if isinstance(o, dict):
        if "baseline" in o and "commit_logs" in o:
            out.append((path, o))
        else:
            for k, v in o.items():
                out += find_runs(v, path + "/" + str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            out += find_runs(v, path + f"[{i}]")
    return out


runs = find_runs(d)
print("n corridas adaptativas encontradas:", len(runs))
for path, r in sorted(runs, key=lambda x: (x[1]["baseline"], x[1]["seed"])):
    dec = collections.Counter(c["decision"] for c in r["commit_logs"])
    fro = [c["fro_norm"] for c in r["commit_logs"]]
    print(
        f"{r['baseline']:>3} s{r['seed']}: decisiones={dict(dec)} "
        f"stale_accepted={r['stale_accepted']} stale_discarded={r['stale_discarded']} "
        f"rechazos={r['commits_rejected']} rollbacks={r['rollbacks_triggered']} "
        f"fisher_info={'None' if r['fisher_info'] is None else 'presente'} "
        f"max_stick={r['max_master_stick_active_frac']} mean_sub_half_ulp={r['mean_sub_half_ulp_active_frac']} "
        f"fro_mean={sum(fro)/len(fro):.4f} fro_max={max(fro):.4f} n_commits={len(fro)}"
    )
