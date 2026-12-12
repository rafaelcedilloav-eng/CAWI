# CAWI v0.2 · Resultado de la confirmatoria

**Veredicto global: FALSADO en G1 y G5.**
Lo compuso `analisis_post_v0_2_r1.py` (sha `4c859a05…`, ADENDA 01), con el procedimiento del preregistro congelado (sha `71f62d9ccf3f5ea65165ded979024adc6c24d6807938a0489428d3d95c91a87c`, §4). La predicción escrita antes de correr fue «G1 probablemente FALLA».

Etiquetas: [dato] sale de los archivos de `confirmatoria/`; [hipótesis] es una lectura nuestra que no se probó.

## Corridas
| qué | cuándo (UTC) | dónde | archivo (sha256, 16 primeros) |
|---|---|---|---|
| confirmatoria: B0, B3a, B3a_noFisher, B2 y B1 × semillas 101/202/303 | 2026-12-12 04:02:50 a 08:06:16 | pc-flota, GPU RX 6650 XT | `confirmatoria/resultados_v0_2.json` (`d524df8eb0eabd4a`) |
| G5, plan B0, B3a, B0, B3a, por CPU con la GPU quieta | 2026-12-12 ~08:09 a 08:26 | pc-flota, Ryzen 7 5700X | `confirmatoria/g5/g5_v02_resultado.json` (`ca6bec5131ac122f`) |
| análisis final con G5 | 2026-12-12 ~08:27 | pc-flota | `confirmatoria/analisis_post_con_g5.json` (`f270fd07888a7997`) |

Antes de lanzar, el lanzador corrió dos dry-runs: el sha bueno dio rc=0 y un sha falso dio rc=1 (`confirmatoria/dryrun_*`). [dato]

**Primer intento de G5, descartado.** Falló al cargar el modelo porque faltaba `HF_HOME=/srv/flota/cawi_gpu/hf_cache`: el bloque 0 no midió nada y el orquestador salió con exit 4 y NO CONCLUYE. Se conserva en `confirmatoria/g5_intento0_sin_HF_HOME_fallo_carga/`. El intento válido usó la misma configuración más ese `HF_HOME` y `CUDA_VISIBLE_DEVICES`/`HIP_VISIBLE_DEVICES` vacíos. [dato]

## Puertas
| puerta | veredicto | medido |
|---|---|---|
| G0 | PASA | 26/26 checks [dato] |
| **G1** | **FALLA** | Δ dominio B3a − B0 = **+3.00 pts**, IC95 **[−0.33, +6.33]**; umbral Δ ≥ 4 con IC > 0 [dato] |
| G2 | PASA | BWT D1 +1.00; Δ general −1.00 pts, IC95 pareado [−3.00, 0.00] [dato] |
| G3 | PASA | KL canario medio 0.00873 nats, máximo 0.01095, con KL_gate 0.02 [dato] |
| G4 | PASA | (a) SR_err 2.46e-08 ≤ cota 6.05e-07; (b) el maestro de B3a no se atoró en ninguna coordenada (0/38 614 848); B1 se atoró en 1.429e-01 [dato] |
| **G5** | **FALLA** | ΔTPOT p99 B3a − B0 = **+42.64 %** con solo sesiones limpias (umbral ≤ +8 %); 64/64 sesiones limpias por condición; pares intercalados +42.58 % y +42.63 % [dato] |
| G6 | PASA | en las 3 semillas, la decisión del shock fue `CONTENT_GATE_DISCARDED_ALL` [dato] |
| G7 | PASA | 0 pasos durante la pausa y 2 después de reanudar [dato] |

## Comparativa (media de 3 semillas)
| baseline | Δ dominio vs B0 | BWT D1 | Δ general [IC95] | KL canario |
|---|---:|---:|---|---:|
| B1 ingenuo RTN | +4.00 | −10.67 | −2.33 [−6.33, +1.33] | 0.10842 |
| B2 síncrono denso SR | +5.33 | +1.33 | −2.33 [−5.33, 0.00] | 0.02400 |
| **B3a CAWI** | **+3.00** | +1.00 | −1.00 [−3.00, 0.00] | 0.00873 |
| B3a sin Fisher | +3.33 | +2.00 | −1.33 [−3.67, 0.00] | 0.00996 |
[dato: `confirmatoria/REPORTE_v0_2.md` §2]

- Δ B3a − noFisher = **−0.33 pts**, IC95 [−2.0, +1.5] (10 000 remuestreos, BOOT_SEED 20261209). [dato]
- Rechazos de B3a fuera del shock: 1 rollback por Page-Hinkley; norma, KL, CE y probe en 0. Dentro del shock, el verificador rechazó 3. La compuerta de contenido tiró 96 ítems y rechazó 0 candidatos por CE en D_probe. [dato]
- B3a sin Fisher: 4 rechazos por norma fuera del shock. [dato]

## Lectura según las ramas selladas (preregistro §5)
- **G1 con el IC tocando 0, «sin evidencia de ganancia»:** FALSADO en G1. Lo sellado pide mirar la ablación noFisher y qué compuerta limitó, como hipótesis para v0.3, y prohíbe elegir otra `eps` y volver a correr.
  - La ablación no muestra un efecto de Fisher distinguible de cero. [dato]
  - Fuera del shock, ninguna guardia de norma ni de KL actuó sobre B3a. [dato] Lo que limita la ganancia no parece ser la compuerta sino el tamaño del paso o la señal de aprendizaje. [hipótesis]
- **G5, «el integrador estorba a la latencia»:** FALSADO en G5, no NO CONCLUYE. Lo sellado pide una arquitectura alterna según el diseño §2.4 en v0.3 y prohíbe mover el +8 %.
  - El integrador corrió en núcleos físicos separados (fg 0-1, bg 2-3, con SMT) y aun así el p99 subió +42.6 %, de forma estable entre los dos pares. [dato]
  - El 5700X tiene un solo CCD con L3 y memoria compartidos. La interferencia sería de caché o de ancho de banda, no de núcleos. [hipótesis: no se midió]
- Lo que sí aguantó: G2, G3, G4 y G6. CAWI no degradó el modelo, el KL quedó 12 veces abajo del de B1, el maestro FP32 eliminó el atasco de RTN y la compuerta de contenido frenó el shock corrupto en las 3 semillas. [dato] Esto se reporta igual en el preprint.

## Lo que NO verifiqué
- G5 se midió en una CPU de escritorio (5700X), no en un dispositivo edge, y con una sola semilla de sesiones (101). [dato: preregistro §0 y `confirmatoria/g5/REPORTE_G5_v02.md`]
- No medí la causa del +42.6 % (L3, ancho de banda, frecuencia). [hipótesis arriba]
- La tabla de la GPU no se compara bit a bit con las corridas en CPU. [dato: `confirmatoria/REPORTE_v0_2.md`, «Lo que NO verifiqué» 1]
- Los números no salen de la flota y no se publican hasta el preprint, que necesita el sí de Rafael.
