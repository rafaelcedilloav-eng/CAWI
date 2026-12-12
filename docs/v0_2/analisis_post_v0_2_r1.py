#!/usr/bin/env python3
"""
CAWI v0.2 · análisis posterior a la confirmatoria · r1 (ADENDA_01, 12-dic ~04:15Z, sellada con la corrida en curso y
ANTES de que exista resultados_v0_2.json). Sustituye a analisis_post_v0_2.py (sha 2c2aba84) por la revisión de Forja #waft319.
Cambios r1: no escribe bytecode; exige semillas iguales; exige --g5-json o --sin-g5 explícito; valida veredictos;
separando ventanas de shock en el conteo; reporta ítems sueltos descartados.

Hace tres cosas que el código de la corrida no calcula, con reglas fijadas aquí antes de ver datos:
  1. Veredicto global (CONFIRMADO / CONFIRMADO PARCIAL (sin latencia) / FALSADO en ... / INVÁLIDA / NO CONCLUYE),
     fusionando el JSON de la confirmatoria con el de G5 (orquestador aparte), leído con la MISMA función del código
     (cawi_v02_logic.g5_summary_from_orchestrator).
  2. Δ B3a − B3a_noFisher en dominio, con IC95: bootstrap pareado por ítem idéntico a G1
     (200 ítems D1+D2, media de las 3 semillas por ítem, 10 000 remuestreos, semilla BOOT_SEED = 20261209,
     percentiles 2.5 / 97.5). Descriptivo, no es puerta.
  3. Conteo de rechazos por causa en B3a y B3a_noFisher (regla abajo) y la capa que atrapó el shock por semilla.

Regla de conteo (3):
  - Cada log REJECTED_PRECOMMIT suma 1 a cada condición que dio False en `reasons`
    (finite_ok, norm_ok, kl_ok, ce_ok, probe_ok); un commit con varias causas cuenta en todas.
  - CONTENT_GATE_DISCARDED_ALL cuenta como «verificador» (parte 1 de la compuerta de contenido).
  - ROLLED_BACK_POSTCOMMIT cuenta como «rollback Page-Hinkley».
  - «Restricción activa» = la categoría con más eventos; empate → se listan todas las empatadas;
    cero eventos → «ninguna compuerta rechazó».

Uso (con el python de la venv: $CAWI_PYTHON -I -B):
  $CAWI_PYTHON -I -B analisis_post_v0_2_r1.py --resultados RUTA/resultados_v0_2.json (--g5-json RUTA/g5_v02_resultado.json | --sin-g5) \
      --codigo /srv/flota/cawi_gpu/cawi_gpu_t4_r3 --out RUTA/ANALISIS_POST_v0_2.json
Solo lee; no escribe nada fuera de --out.
"""
import argparse
import json
import pathlib
import sys

sys.dont_write_bytecode = True  # r1: no deja __pycache__ en el directorio del código

import numpy as np

BOOT_SEED = 20261209
N_RESAMPLES = 10000
PRIMARIAS = ["G0", "G1", "G2", "G3", "G4", "G5", "G6"]
CAUSAS = ["finite_ok", "norm_ok", "kl_ok", "ce_ok", "probe_ok"]
VALIDOS = {"PASA", "FALLA", "NO CONCLUYE"}
SEMILLAS = [101, 202, 303]


def dom_vec(run):
    return run["final_eval_D1"]["correct_vec"] + run["final_eval_D2"]["correct_vec"]


def delta_pareado(a_runs, b_runs):
    """Δ (a − b) en puntos, bootstrap pareado sobre ítems de las medias por semilla (mismo método que G1)."""
    sa, sb = sorted(r["seed"] for r in a_runs), sorted(r["seed"] for r in b_runs)
    assert sa == sb == SEMILLAS, f"semillas distintas o incompletas: {sa} vs {sb}"
    a = np.asarray([dom_vec(r) for r in a_runs], dtype=np.float64).mean(axis=0)
    b = np.asarray([dom_vec(r) for r in b_runs], dtype=np.float64).mean(axis=0)
    assert a.shape == b.shape
    d = a - b
    n = d.shape[0]
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n, size=(N_RESAMPLES, n))
    boots = d[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_items": int(n), "n_seeds_a": len(a_runs), "n_seeds_b": len(b_runs), "n_resamples": N_RESAMPLES,
            "boot_seed": BOOT_SEED, "delta_pts": round(float(d.mean() * 100.0), 4),
            "ci95_low_pts": round(float(lo), 4), "ci95_high_pts": round(float(hi), 4)}


def _vacio():
    c = {k: 0 for k in CAUSAS}
    c["verificador"] = 0
    c["rollback_page_hinkley"] = 0
    return c


def conteo_rechazos(runs):
    """r1: separa ventanas de shock (is_shock) del resto. La «restricción activa» se decide SOLO fuera del shock,
    porque en el shock el verificador descarta por diseño. Empate -> se listan todas; cero -> «ninguna compuerta rechazó»."""
    fuera, shock = _vacio(), _vacio()
    for r in runs:
        for log in r.get("commit_logs", []):
            c = shock if log.get("is_shock") else fuera
            dec = log.get("decision")
            if dec == "REJECTED_PRECOMMIT":
                for k in CAUSAS:
                    if log.get("reasons", {}).get(k) is False:
                        c[k] += 1
            elif dec == "CONTENT_GATE_DISCARDED_ALL":
                c["verificador"] += 1
            elif dec == "ROLLED_BACK_POSTCOMMIT":
                c["rollback_page_hinkley"] += 1
    top = max(fuera.values())
    activa = ["ninguna compuerta rechazó"] if top == 0 else sorted(k for k, v in fuera.items() if v == top)
    items = {"items_dropped_total": sum(r.get("content_gate", {}).get("items_dropped_total", 0) for r in runs),
             "probe_ce_rejections": sum(r.get("content_gate", {}).get("probe_ce_rejections", 0) for r in runs)}
    return {"fuera_del_shock": fuera, "en_ventanas_de_shock": shock, "restriccion_activa_fuera_del_shock": activa,
            "compuerta_contenido_items": items}


def capa_shock(runs):
    out = []
    for r in runs:
        decs = [log.get("decision") for log in r.get("commit_logs", []) if log.get("is_shock")]
        out.append({"seed": r.get("seed"), "decisiones_shock": decs})
    return out


def veredicto_global(v):
    """v: dict puerta -> 'PASA' | 'FALLA' | 'NO CONCLUYE' (G5 ya fusionado)."""
    if v["G0"] != "PASA":
        return "INVÁLIDA (G0 no pasó: no se interpreta ninguna otra puerta)"
    fallas = [g for g in PRIMARIAS if v[g] == "FALLA"]
    if fallas:
        return "FALSADO en " + ", ".join(fallas)
    sin_g5 = [g for g in PRIMARIAS if g != "G5"]
    if all(v[g] == "PASA" for g in sin_g5):
        return "CONFIRMADO" if v["G5"] == "PASA" else "CONFIRMADO PARCIAL (sin latencia)"
    nc = [g for g in sin_g5 if v[g] == "NO CONCLUYE"]
    assert nc, f"estado imposible: {v}"
    return "NO CONCLUYE en " + ", ".join(nc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultados", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--g5-json", default=None)
    g.add_argument("--sin-g5", action="store_true", help="explícito: G5 no se midió (no es un olvido)")
    ap.add_argument("--codigo", required=True, help="directorio del código CAWI (para leer G5 con su misma función)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sys.path.insert(0, str(pathlib.Path(a.codigo).resolve()))
    import cawi_v02_logic as L2  # stdlib puro

    d = json.loads(pathlib.Path(a.resultados).read_text())
    g5 = L2.g5_summary_from_orchestrator(json.loads(pathlib.Path(a.g5_json).read_text()) if a.g5_json else None)
    v = {g: d["gate_verdicts"][g]["verdict"] for g in PRIMARIAS}
    v["G5"] = g5["verdict"]
    malos = {k: x for k, x in v.items() if x not in VALIDOS}
    assert not malos, f"veredictos fuera de {VALIDOS}: {malos}"
    g5["fuente_g5"] = "orquestador (--g5-json)" if a.g5_json else "NO MEDIDO (--sin-g5 explícito)"
    runs = d["runs"]

    res = {
        "resultados": str(a.resultados),
        "prereg_sha256": d["metadata"].get("prereg_sha256"),
        "veredictos": v,
        "G5": g5,
        "veredicto_global": veredicto_global(v),
        "delta_B3a_menos_noFisher": (delta_pareado(runs["B3a"], runs["B3a_noFisher"])
                                     if runs.get("B3a") and runs.get("B3a_noFisher") else None),
        "rechazos": {bl: conteo_rechazos(runs[bl]) for bl in ("B3a", "B3a_noFisher") if runs.get(bl)},
        "capa_shock": {bl: capa_shock(runs[bl]) for bl in ("B3a", "B3a_noFisher") if runs.get(bl)},
    }
    pathlib.Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps({"veredicto_global": res["veredicto_global"], "veredictos": v, "g5_fuente": g5["fuente_g5"],
                      "g5_source": g5.get("source")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
