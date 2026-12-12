# G5 v0.2: reporte de latencia con guardia de carga y bloques intercalados

**Veredicto: FALLA** (umbral delta p99 <= +8.0%; calculado solo con sesiones limpias)

- delta p99 B3a vs B0, **solo sesiones limpias**: 42.64 %
- delta p99 B3a vs B0, todas las sesiones (informativo, NO es la puerta): 42.64 %

Guardia: max_loadavg_1(solo antes del 1er bloque)=1.0, max_foreign_pct=5.0, guard_window_s=2.0, nucleos_vigilados=0-3,8-11, fg_cores=0,1,8,9, bg_cores=2,3,10,11, fg_nice=10, bg_nice=15, threads=4, backend=torch, plan=B0,B3a,B0,B3a, n_sessions=32, gen_tokens=64, spacing_s=0.5

Entorno: hostname=pc-flota, kernel=6.8.0-155-generic, python=3.12.3, cpu_model=AMD Ryzen 7 5700X 8-Core Processor, cpu_count=16, ts_utc=2026-12-12T08:26:01Z

## Por condicion (todos los bloques juntos)

| condicion | sesiones | limpias | contaminadas | p99 limpias (ms) | p99 todas (ms) |
|---|---|---|---|---|---|
| B0 | 64 | 64 | 0 | 81.112 | 81.112 |
| B3a | 64 | 64 | 0 | 115.698 | 115.698 |

## Por bloque (orden de ejecucion)

| bloque | modo | estado | loadavg_1 previo | sesiones | limpias | contaminadas | p99 limpias | p99 todas | pasos/commits solapados |
|---|---|---|---|---|---|---|---|---|---|
| 0 | B0 | ok | 0.24 | 32 | 32 | 0 | 80.965 | 80.965 | - |
| 1 | B3a | ok | 1.13 | 32 | 32 | 0 | 115.44 | 115.44 | 132/33 |
| 2 | B0 | ok | 2.15 | 32 | 32 | 0 | 81.241 | 81.241 | - |
| 3 | B3a | ok | 1.01 | 32 | 32 | 0 | 115.872 | 115.872 | 131/33 |

## Pares intercalados (B0_k vs B3a_k, sesiones limpias; informativo)

| par | bloque B0 | bloque B3a | p99 B0 | p99 B3a | delta % |
|---|---|---|---|---|---|
| 0 | 0 | 1 | 80.965 | 115.44 | 42.58 |
| 1 | 2 | 3 | 81.241 | 115.872 | 42.627 |
