# G5 v0.2: reporte de latencia con guardia de carga y bloques intercalados

**Veredicto: NO CONCLUYE** (umbral delta p99 <= +8.0%; calculado solo con sesiones limpias)

Motivos de NO CONCLUYE:
- plan incompleto: bloque 0 B0=failed, bloque 1 B3a=not_started, bloque 2 B0=not_started, bloque 3 B3a=not_started
- anti-vacuidad no cumplida en todos los bloques B3a (>= 4 pasos y >= 1 commits)
- B0: 0 sesiones limpias < minimo 32
- B3a: 0 sesiones limpias < minimo 32

- delta p99 B3a vs B0, **solo sesiones limpias**: n/d %
- delta p99 B3a vs B0, todas las sesiones (informativo, NO es la puerta): n/d %

Guardia: max_loadavg_1(solo antes del 1er bloque)=1.0, max_foreign_pct=5.0, guard_window_s=2.0, nucleos_vigilados=0-3,8-11, fg_cores=0,1,8,9, bg_cores=2,3,10,11, fg_nice=10, bg_nice=15, threads=4, backend=torch, plan=B0,B3a,B0,B3a, n_sessions=32, gen_tokens=64, spacing_s=0.5

Entorno: hostname=pc-flota, kernel=6.8.0-155-generic, python=3.12.3, cpu_model=AMD Ryzen 7 5700X 8-Core Processor, cpu_count=16, ts_utc=2026-12-12T08:08:13Z

## Por condicion (todos los bloques juntos)

| condicion | sesiones | limpias | contaminadas | p99 limpias (ms) | p99 todas (ms) |
|---|---|---|---|---|---|
| B0 | 0 | 0 | 0 | None | None |
| B3a | 0 | 0 | 0 | None | None |

## Por bloque (orden de ejecucion)

| bloque | modo | estado | loadavg_1 previo | sesiones | limpias | contaminadas | p99 limpias | p99 todas | pasos/commits solapados |
|---|---|---|---|---|---|---|---|---|---|
| 0 | B0 | failed | 0.44 | 0 | 0 | 0 | None | None | - |
| 1 | B3a | not_started | None | 0 | 0 | 0 | None | None | None/None |
| 2 | B0 | not_started | None | 0 | 0 | 0 | None | None | - |
| 3 | B3a | not_started | None | 0 | 0 | 0 | None | None | None/None |

## Pares intercalados (B0_k vs B3a_k, sesiones limpias; informativo)

| par | bloque B0 | bloque B3a | p99 B0 | p99 B3a | delta % |
|---|---|---|---|---|---|
| 0 | 0 | 1 | None | None | None |
| 1 | 2 | 3 | None | None | None |

## Bloques con motivos registrados

- bloque 0 B0 (failed): el runner salio con rc=1
- bloque 1 B3a (not_started): plan cortado antes: el bloque 0 (B0) fallo rc=1
- bloque 2 B0 (not_started): plan cortado antes: el bloque 0 (B0) fallo rc=1
- bloque 3 B3a (not_started): plan cortado antes: el bloque 0 (B0) fallo rc=1
