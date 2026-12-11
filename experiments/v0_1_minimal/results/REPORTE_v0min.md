# Reporte Experimental CAWI v0.1-Minimal (Parte C)

**Fecha de inicio (UTC):** 2026-12-10T19:40:08+00:00  
**Fecha de cierre (UTC):** 2026-12-11T00:40:06+00:00  
**Preregistro congelado:** `PREREGISTRO_v0min.md` (`sha256: 3d3f64bcfe29037f9c8084fbe28a4d129df83a3373419fef9f30b8f5b2a9fe51`)  
**Especificación:** `CAWI_v0.md` (`sha256: 67973c89faf530465c7202f7f2d3638127546d111e6cdeb43fa5c4a788519ef6`)  
**Resultados crudos:** `/mnt/datos/cerebros/neon/entregas/cawi_1/resultados_v0min.json`  
**Veredicto global (puertas primarias G0–G5):** **FALLA / FALSADO (al menos una puerta primaria G0–G5 no cumplió el umbral congelado)**

---

## Lo que NO verifiqué

1. **Hardware GPU / Tensor Cores BF16:** Todo el experimento corrió en CPU (`Intel Core i5-12600T`, `taskset -c 0-7`, máx. 8 hilos, `nice 10`/`15`) usando `float32` AVX2 nativo con cuantización bit-a-bit exacta a la rejilla IEEE-754 BF16 en cada exportación de adaptador. No se verificó contención de VRAM/HBM ni latencia NCCL/GPU.
2. **Migración de caché KV en vuelo (`B3b`):** Excluida por diseño en v0.1-minimal (Fase 1 usa exclusivamente RCU pineado por sesión).
3. **Auto-mejora autónoma sin etiquetas externas:** Tal como se congeló en `CC1.3`, los pasos donde el modelo falló ($v=0$) recibieron correcciones verificadas del split `train` (`B3a`: `23.3%` `"self"` vs `76.7%` `"ref"`).
4. **Frontera causal de los baselines (`CC4`):** En el stream principal, `B1`/`B2`/`B3a` comparan paquetes de sistema completos; la atribución aislada de `P2` proviene de `G4`, la de `P3` de `G6` (`t_shock=90`) y la de `P5` de `G7`.

---

## 1. Tabla Oficial de Puertas (`G0–G7`, Umbrales Congelados Sin Modificación)

| Puerta | Criterio congelado | Resultado medido `[dato]` | Veredicto |
|---|---|---|---|
| **G0** | Integridad, particiones disjuntas, verificadores, Post-AdamW y SR | checks=15/15 | **PASA** |
| **G1** | $\Delta\text{Acc}_{\text{dom}}(\text{B3a}-\text{B0}) \ge +4.0\text{ pts}$ y IC 95% $> 0$ ($N=200$ promedios $\bar{d}_j$) | delta_dom=+2.17 pts, CI95=[+0.50, +4.33] | **FALLA** |
| **G2** | $\text{BWT}_{D_1} \ge -1.5\text{ pts}$ Y $\Delta\text{Acc}_{\text{gen}} \ge -1.5\text{ pts}$ | BWT_D1=+1.33 pts, delta_gen=+0.00 pts | **PASA** |
| **G3** | $\widehat{D}_{\text{KL}}^{\text{canary}}(p_0 \| p_{r_{\text{final}}}) \le 0.08\text{ nats}$ (y todo commit B3a $\le 0.08$) | mean_KL_canary=0.00043 nats, max=0.00049 nats | **PASA** |
| **G4** | $R_{\text{stick}}^{\text{master}} = 0\%$ y cota $3\sigma$ SR $\le 6.05\times 10^{-7}$ | RTN_stick=100.0%, master_stick=0.0%, SR_err=2.46e-08 <= 6.05e-07 | **FALLA** |
| **G5** | $\Delta\text{TPOT}_{p99}(\text{B3a vs B0}) \le +8.0\%$ con $\ge 4$ pasos y $\ge 1$ commit solapados | delta_TPOT_p99=+49.71% (overlap=59 steps / 15 commits, ext_contam=True) | **FALLA** |
| **G6** *(diag.)* | Detección/rechazo o rollback ante shock de corrupción `t_shock=90` | shock_decisions=['COMMITTED', 'COMMITTED', 'COMMITTED'] | **FALLA** |
| **G7** *(diag. P5)* | Pausa (`0` pasos) y reanudación ($\ge 1$ paso) bajo `M_budget` acotado | steps_during_pause=0, steps_after_resume=2 | **PASA** |

---

## 2. Comparativa de Baselines (`B0, B1, B2, B3a`, media de 3 semillas `[101, 202, 303]`)

| Baseline | $D_1$ GSM8K (%) | $D_2$ MBPP (%) | $\text{Acc}_{\text{dom}}$ (%) | $\Delta\text{Acc}_{\text{dom}}$ vs B0 (pts) | $\text{BWT}_{D_1}$ (pts) | $\mathcal{D}_{\text{gen}}$ MMLU-Pro (%) | $\Delta\text{Acc}_{\text{gen}}$ (pts) | $\widehat{D}_{\text{KL}}^{\text{canary}}$ (nats) | $\widehat{D}_{\text{KL}}^{\text{dom}}$ (nats) | Shock `t=90` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **B0** *(Base congelado)* | 7.00 | 29.00 | 18.00 | `0.00` | — | 16.00 | `0.00` | `0.00000` | `0.00000` | N/A |
| **B1** *(Online ingenuo RTN)* | 19.33 | 37.33 | 28.33 | +10.33 | +4.67 | 13.67 | -2.33 | 0.05606 | 0.09019 | `['COMMITTED_UNGATED', 'COMMITTED_UNGATED', 'COMMITTED_UNGATED']` |
| **B2** *(Síncrono denso SR)* | 10.33 | 32.00 | 21.17 | +3.17 | +1.67 | 16.00 | +0.00 | 0.00123 | 0.00105 | `['COMMITTED_UNGATED', 'COMMITTED_UNGATED', 'COMMITTED_UNGATED']` |
| **B3a** *(CAWI v0.1-Minimal)* | 9.33 | 31.00 | 20.17 | **+2.17** | **+1.33** | 16.00 | **+0.00** | **0.00043** | 0.00034 | `['COMMITTED', 'COMMITTED', 'COMMITTED']` |

---

## 3. Latencia Foreground (`G5`, Arquitectura Biproceso `4+4` en CPUs `0-7`)

- **B0** (`taskset -c 0-3`, `nice 10`, sin integrador): `TPOT p99 = 158.89 ms` (contaminación externa: `True`, loadavg inicio `9.35 11.43 11.88 13/750 2806557`).
- **B3a** (`taskset -c 0-3` `nice 10` + integrador `taskset -c 4-7` `nice 15`): `TPOT p99 = 237.87 ms` (**`+49.71%`** vs. B0), con **`59` pasos LoRA y `15` publicaciones RCU** concluidos estrictamente dentro de la ventana de las 32 sesiones foreground (contaminación externa: `True`).
- **B2** (pausa síncrona cada 8 sesiones): `TPOT p99 = 158.43 ms` (**`-0.29%`** vs. B0).

---

## 4. Diagnósticos Adicionales y Reproducibilidad

- **Supervisión híbrida (`CC1.3`):** En B3a, `23.3%` de los pasos provinieron de trayectorias auto-verificadas (`"self"`) y `76.7%` de correcciones verificadas del split `train` (`"ref"`).
- **Fracción de coordenadas en régimen sub-half-ULP en el stream (`G4`):** B3a media `63.72%`, sticking maestro `0.01%`.
- **Contadores B3a acumulados (3 semillas):** commits aceptados `51`, rechazados en pre-commit `0`, rollbacks Page-Hinkley `0`.
- **Pico de RAM (RSS del proceso principal):** `6.378 GiB`.
- **SHA-256 de scripts en `/mnt/datos/cerebros/neon/trabajo/cawi_v0min/`:**
```json
{
  "cawi_core.py": "ae5d8372a03bd703e60e56dff8514f8a7a719946905ec777de533e4bcd5a91a7",
  "cawi_data_verifiers.py": "62c23f81cafdabf5ded20c19af2a543366febabb46a8617072be43c410671de4",
  "cawi_g5_worker.py": "8863764415343716047453a06ca868ba36b3fa8d797803f1e304845713cb6bba",
  "cawi_g5_runner.py": "46624b393a57d93a75d435c5f482e1e448203cd974c830eec3fd9cd3f4100248",
  "run_cawi_v0min.py": "31b91c321e6812cedc9f7e4244a0ab7d1b980d4cdc69b306e1d9e52e150efc14",
  "launch_cawi_v0min.sh": "ababdd9b0408b4a2de931d0d47792e24c378f415998815f86373d7e4c7078f06"
}
```
