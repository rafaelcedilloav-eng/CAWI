# ADENDA 01 · Preregistro CAWI v0.2 (sha 71f62d9c…) · análisis posterior r1

**Fecha:** 2026-12-12, ~04:20Z. La confirmatoria va en curso: arrancó a las 04:02:48Z y está en la evaluación de B0. **Todavía no existe `resultados_v0_2.json`.** Esta adenda se escribe, se sella con su sha y se sube a GitHub antes de que exista un solo resultado.
**Qué cambia:** solo la herramienta descriptiva del §4, `analisis_post_v0_2.py` (sha 2c2aba84…), que se sustituye por **`analisis_post_v0_2_r1.py` (sha 4c859a0518a93f5f48165b073e5d6cb34f40fc33bdfabe89ff7e31fb6e594d45)**. Ninguna puerta, umbral, métrica ni semilla de la corrida cambia. El preregistro congelado no se toca.
**Por qué:** la revisión independiente de Forja (#waft319) no encontró errores de cálculo; el bootstrap es idéntico a `paired_bootstrap_ci95`. Sí señaló cinco huecos de robustez:

| # | hueco (Forja) | arreglo en r1 |
|---|---|---|
| 1 | el `import` del código podía crear `__pycache__` en su directorio | `sys.dont_write_bytecode`; se corre con `$CAWI_PYTHON -I -B` |
| 2 | si a una línea base le faltaba una semilla, el Δ salía sin error | se exige que B3a y noFisher tengan las semillas {101, 202, 303} |
| 3 | sin `--g5-json` salía «CONFIRMADO PARCIAL» sin aviso; un veredicto con otro texto caía mal | `--g5-json` o `--sin-g5` son obligatorios y excluyentes; se validan los veredictos contra {PASA, FALLA, NO CONCLUYE}; se imprime la fuente de G5 |
| 4 | con el shock `corrupt`, el verificador descarta por diseño, lo que empataba la «restricción activa» | los conteos se separan en ventanas de shock y resto; la **restricción activa se decide solo fuera del shock**; se reportan además los ítems sueltos descartados (`content_gate.items_dropped_total`) y `probe_ce_rejections` |
| 5 | `REJECTED_PRECOMMIT` nunca se había ejercitado con datos | se probó con un JSON sintético (abajo) |

**Pruebas hechas en pc-flota** (JSON de dev 5e-2 convertido a 3 semillas, sobre una copia del código):
1. sin flag de G5: error de argparse;
2. con `--sin-g5`: «CONFIRMADO PARCIAL (sin latencia)» con la fuente «NO MEDIDO»;
3. con un G5 sintético PASA: «CONFIRMADO»;
4. con una semilla faltante: AssertionError;
5. con un veredicto «QUIZA»: AssertionError;
6. dos `REJECTED_PRECOMMIT` sintéticos (norm+kl, kl): contados como norm 1 y kl 2;
7. noFisher idéntico a B3a: Δ = 0 [0, 0];
8. la carpeta del código quedó sin `__pycache__`.

**G7** sigue siendo diagnóstica: no está en las primarias, ni en el código (`run_cawi_v0_2.py:1175`) ni en el §4. Las dos coinciden.
