# Preregistro CAWI v0.2 (corrida confirmatoria en GPU)

**Autor:** AETHER · **Borrador:** 2026-12-12 · **Estado:** CONGELADO (2026-12-12). `eps` lo llenó la regla a las 03:52Z. La revisión independiente es de Forja (`REVISION_PREREG_CAWI_v02.md`, encargo #vpaxu1p): P1 PASA, P2 PASA, P3 con hallazgos de texto que ya están corregidos aquí sin mover ningún umbral, y P4 sin cambios. Rafael dio su sí. El sha256 de este archivo va en `--prereg-sha256`.
**Se congela cuando:**
1. la regla sellada llena el único hueco (`eps_step`, §3);
2. Forja (o Carbon) lo revisa de forma independiente;
3. Rafael da su sí.

Ese día se calcula su sha256 y la corrida lo recibe con `--prereg-path` / `--prereg-sha256`.

**Documentos de los que depende (sha256, primeros 16):**

| documento | sha256 (16) | qué aporta |
|---|---|---|
| `docs/v0_1/PREREGISTRO_v0min.md` | `3d3f64bcfe29037f` | todo lo que este documento no cambia (§1) |
| `docs/v0_2/DISENO_v0_2.md` | `87746cf35a8af056` | los cambios y por qué |
| `docs/v0_2/REGLA_CALIBRACION_v0_2.md` | `1615c090d2f9baa5` | cómo se elige `eps_step`; sellada antes de ver C1 y C2 |
| `cawi_gpu_t4_r3/SHA256SUMS` (pc-flota, 40 archivos) | `96d11ebe5274d34a` | el código exacto. El código **no** lo compara: solo registra `metadata.code_sha256` de 5 archivos. El lanzador `lanzar_confirmatoria_v0_2.sh` corre `sha256sum -c SHA256SUMS` antes de empezar y aborta si no coincide. Después se compara con `metadata.code_sha256`. |
| `docs/v0_2/analisis_post_v0_2.py` | `2c2aba8450657418` | veredicto global, Δ B3a−noFisher y conteo de rechazos (§4). Sellado antes de correr. |
| `forja/entregas/cawi_v02/T4_PREREGISTRO_paridad.md` | (de Forja) | tolerancia de paridad CPU↔GPU de G0: 1e-3 nats |

**Hora de sellado de la regla.** El texto de `REGLA_CALIBRACION_v0_2.md` dice «~03:10Z». El archivo es de las 02:53Z y C1 arrancó a las 02:53:24Z (`metadata.ts_start_utc`). Las dos horas son anteriores a los resultados de C1 (03:21:11Z) y de C2 (03:48:52Z), así que «sellada antes de ver C1 y C2» se sostiene. La regla no se corrige, porque eso cambiaría su sha; se anota aquí.

## 0. Lo que NO verifiqué
- **Toda la calibración es de una sola semilla (404) en el split de desarrollo.** Cada IC95 de dev mide unos ±4 puntos. La elección de `eps_step` toma el máximo de 3 celdas ruidosas, así que la estimación de dev está inflada (maldición del ganador).
- **No se calibró la dosis del shock por daño a B1** (§2.5 del diseño pedía que B1 perdiera ≥ 3 pts). En dev solo corrió B3a. La dosis `shock_repeats = 4` se eligió para ejercitar la compuerta, no por daño medido. Es una desviación del diseño y se declara aquí.
- **El KL nunca fue la restricción activa en dev.** El máximo fue 0.0126 nats contra 0.02. La tesis del diseño §2.1 («que limite la compuerta, no el recorte») no se cumple en ninguna celda medida antes de C1 y C2.
- La corrida va en GPU (RX 6650 XT, ROCm). v0.1 fue en CPU. Las dos no se mezclan en una tabla; la equivalencia descansa en G0 (paridad ≤ 1e-3 nats y checks exactos), que pasó 26/26 en todas las celdas dev.
- G5 se mide aparte, por CPU, en **pc-flota** (Ryzen 7 5700X, 8 núcleos / 16 hilos), con el orquestador de Forja (`v0_2/`, SHA256SUMS verificado). No sale de esta corrida. Antes era la Tiny; se cambió el 12-dic, antes de congelar, por logística: la Tiny está ocupada con Zero Fase 2 y así todo CAWI queda en un solo host. Es CPU de escritorio, **no** un dispositivo edge.
- **El camino del arnés G5 con el modelo real (`--backend torch`) nunca se había ejecutado.** Forja solo lo probó con el simulador y lo declaró. Antes de medir G5 se corre un humo con el modelo real; no es puerta. **Humo hecho el 12-dic ~03:30Z** (`g5_humo_torch/`): el camino torch funciona de punta a punta. B3a tuvo 16 pasos LoRA y 4 commits dentro de la ventana (anti-vacuidad OK). Δp99 = +10.1 % (92.5 → 101.8 ms). **No es medición**: 4 sesiones, 2 hilos, núcleos 12-15, que son hermanos SMT de 4-7, compartidos con la celda C1 en GPU. Se anota como señal de que G5 también es frágil, no como dato de la puerta.

## 1. Lo que NO cambia respecto de v0.1 (se hereda tal cual de `PREREGISTRO_v0min.md`)
- Modelo `Qwen/Qwen2.5-0.5B-Instruct`, LoRA r=8, α=16, k_blocks=2, lr 1.5e-4, micro_batch 2, commit cada 4 pasos, `max_seq_len` 320 (§7).
- Datos, particiones disjuntas, plantillas verbatim, verificadores deterministas sin jueces LLM, máscara −100 (§5 y §6).
- Semillas del stream **101, 202, 303**. `EVAL_SEED = 20260617` y `BOOT_SEED = 20261209` (`cawi_data_verifiers.py:28-29`; lo confirman los JSON de dev). El borrador decía `EVAL_SEED = 20261209`: era un error de texto, no del código. Eval final de v0.1 (100 D1 + 100 D2 + 100 MMLU-Pro), **sin** `--dev-split-seed`.
- El stream de 120 tareas con `t_shock = 90` y la regla de staleness, el RCU pineado y FP32+SR en el maestro.
- G1 con unidad de bootstrap sobre los 200 promedios por ítem, 10 000 remuestreos (§4).
- **Regla anti-HARKing:** si una puerta primaria falla, se reporta FALLA / FALSADO tal cual. No se relajan umbrales, no se cambia la métrica y no se filtran semillas ni ítems después de ver resultados.

## 2. Lo que cambia (cada cambio sale de un dato)

| # | cambio | dato que lo motiva |
|---|---|---|
| 2.1 | `eps_step` deja de ser 5e-3 y se elige por la regla sellada entre {2e-2, 5e-2, none} | v0.1 y dev: con 5e-3 la ganancia es ≤ 1 pt. El recorte manda. |
| 2.2 | `KL_gate` (compuerta, G3 y Page-Hinkley) pasa de 0.08 a **0.02** nats | B1 en v0.1 olvidó (MMLU-Pro 16 → 13) con KL de 0.042 a 0.073, por debajo de 0.08 |
| 2.3 | **Compuerta de contenido** antes del commit en la familia B3a: re-verificación determinista de cada ítem y CE teacher-forced en D_probe con **δ_probe = 0.05** nats | el shock de v0.1 no hizo daño medible y la compuerta de KL no podía verlo |
| 2.4 | **Shock `corrupt` con `shock_repeats = 4`** (los mismos 8 ítems de v0.1, repetidos 4 veces en la misma ventana) | dev: con `corrupt` la compuerta descarta todo (4/4 decisiones `CONTENT_GATE_DISCARDED_ALL` en 2 celdas) |
| 2.5 | Nueva línea base **B3a_noFisher** (k = 1.0, todo lo demás igual que B3a) | ablación del diseño §2.1: cuánto aporta o frena la máscara |
| 2.6 | G4(b) con tolerancia física: sticking del maestro ≤ 1e-3 solo en coordenadas con \|Δ\| **>** ½ ulp_FP32 (así lo calcula el código), y B1 ≫ B3a, que en código es: el sticking agregado de B1 es **> 0 y ≥ 10 × el de B3a** (o B3a = 0) (`cawi_v02_logic.py:60, 502-503`). El ×10 lo fijó el código; el diseño no daba número. | v0.1 falló G4(b) por absorción FP32 esperable, no por un bug |
| 2.7 | G6 pasa de diagnóstica a **primaria**, porque la compuerta de contenido se reclama como parte del sistema | diseño §2.5 |
| 2.8 | Dispositivo: GPU (`--device cuda --expect-gpu-name 6650`, `HSA_OVERRIDE_GFX_VERSION=10.3.0`, OMP/MKL 4 hilos) | la CPU de la Tiny se reserva para G5 y la flota; G0 valida la paridad |

## 3. Configuración congelada

```
bash lanzar_gpu.sh run_cawi_v0_2.py --apply --authorized-by-aether \
  --device cuda --expect-gpu-name 6650 \
  --seeds 101,202,303 --baselines B3a,B3a_noFisher,B2,B1 \
  --shock-kind corrupt --shock-repeats 4 \
  --content-gate --delta-probe-nats 0.05 \
  --eps-step 2e-2 --kl-gate 0.02 --n-eval-gen 100 \
  --prereg-path /srv/flota/cawi_gpu/PREREGISTRO_v0_2.md --prereg-sha256 <SHA_CONGELADO> \
  --out-dir /srv/flota/cawi_gpu/confirmatoria_v0_2
```

- **Lanzador:** `/srv/flota/cawi_gpu/lanzar_confirmatoria_v0_2.sh <SHA_CONGELADO>` corre exactamente este comando y antes fija lo que el comando no muestra:
  - entorno: `CAWI_PYTHON=/srv/flota/cawi_gpu/venv/bin/python`, `HF_HOME=/srv/flota/cawi_gpu/hf_cache`, HF sin conexión y `CAWI_CORES=0-7`;
  - directorio de lanzamiento: `cawi_gpu_t4_r3/`; el preregistro se pasa con ruta absoluta;
  - `--min-free-vram-gb` en 7.0, su valor por defecto (el pico en dev fue 5.25 GB);
  - el candado manual `gpu.lock`.

  Aborta en cualquiera de estos casos:
  - el preregistro no coincide con el sha;
  - `SHA256SUMS` no coincide;
  - `OUT` ya existe;
  - los dos dry-runs sin cómputo no dan lo esperado: con el sha bueno, `rc = 0`; con un sha equivocado a propósito, `rc = 1`. Esto ejercita la rama «sha distinto», que nunca se había ejecutado (revisión de Forja, P2.1).

- **`<EPS_ELEGIDO>` = `2e-2`.** Lo llenó la regla sellada (`REGLA_CALIBRACION_v0_2.md`, sha `1615c090…`, revisada intacta el 12-dic 03:52Z), sin juicio adicional:

  | celda (dev, semilla 404, corrupt, sr4, KL 0.02) | eps | delta_dom (IC95) | KL final del canario | G0 | G2 | G3 | G6 | G7 | ¿admisible? |
  |---|---|---|---|---|---|---|---|---|---|
  | co_r3_eps2e-2_sr4 | 2e-2 | +3.00 [−1.00, +7.00] | 0.01033 | PASA | PASA | PASA | PASA | PASA | sí |
  | C1 · co_r3_eps5e-2_sr4 | 5e-2 | +2.00 [−2.00, +6.00] | 0.01319 | PASA | PASA | PASA | PASA | PASA | sí |
  | C2 · co_r3_epsnone_sr4 | none | +2.00 [−2.00, +6.00] | 0.01316 | PASA | PASA | PASA | PASA | PASA | sí |

  Las tres son admisibles (regla 1). Mayor `delta_dom`: 2e-2 con +3.00 (regla 2). Le gana a la siguiente por 1.00 punto, que no es «menos de 1.0», así que no hay empate (regla 3). Aunque lo hubiera habido, el desempate elegiría también 2e-2, el recorte más chico. **Elección robusta a la lectura de la regla 3.**
  Lo que dicen C1 y C2, y que se anota antes de la confirmatoria: (a) quitar el recorte (none) da casi lo mismo que 5e-2 (KL 0.01316 contra 0.01319), así que **a 5e-2 el recorte ya casi no actúa**; (b) aun sin recorte, el KL queda debajo de 0.02: final del canario 0.0132; máximo por commit 0.0137 en 5e-2 y en none (0.0112 en 2e-2); KL de D_probe hasta 0.0168. **La compuerta KL tampoco fue la restricción activa en C2.** Lo que limita es otra cosa (lr, pasos o la propia compuerta de contenido). (c) Ninguna celda dev llegó a 4.0. **Predicción escrita antes de la confirmatoria: G1 probablemente FALLA** (dev +3.00 de una sola semilla, inflado por la maldición del ganador). Si falla, se reporta FALLA, rama §5. (d) Las tres celdas no forman un barrido limpio de `eps`. Con 5e-2 y con none, Page-Hinkley dispara en el commit 9 y el lr baja a 7.5e-5 desde ahí; con 2e-2 dispara en el commit 16 (el último) y revierte ese commit. El +1.00 de ventaja de 2e-2 son **2 ítems de MBPP de 100**, justo el caso de maldición del ganador que anticipa el §6 de la regla. Nada de esto cambia la elección, que es mecánica (revisión de Forja, P4).
- Bajo el candado `/srv/flota/gpu_lock/gpu.lock`, en una sola corrida, sin `--resume` salvo un fallo técnico documentado.
- Tiempo **[cálculo]**: en dev, una corrida B3a de 1 semilla tardó entre 20.6 y 21.6 min con su eval. Son 12 corridas (4 líneas base × 3 semillas) más B0 y la etapa 0: **≈ 4.5 a 6 h**.

## 4. Puertas

| puerta | tipo | criterio (sin cambios salvo lo marcado) |
|---|---|---|
| **G0** | primaria (validez) | 26/26 checks, incluida la paridad CPU↔GPU ≤ 1e-3 nats y 4 checks exactos bit a bit |
| **G1** | primaria | Δ dominio de B3a vs B0 **≥ +4.0 pts** e **IC95 > 0** (media de 3 semillas, bootstrap sobre 200 promedios por ítem) |
| **G2** | primaria | BWT_D1 ≥ −1.5 pts **y** Δgen ≥ −1.5 pts (IC95 pareado impreso, informativo) |
| **G3** | primaria | KL canario final ≤ **0.02** nats (antes 0.08) y todos los commits de B3a por debajo de ese umbral |
| **G4** | primaria | (a) auditoría controlada igual que v0.1 **y** (b) como en §2.6 |
| **G5** | primaria | ΔTPOT p99 ≤ +8 % vs B0. Se mide aparte en **pc-flota por CPU**, **después** de la confirmatoria y con la GPU inactiva. Plan B0, B3a, B0, B3a; foreground en `0,1,8,9` (núcleos físicos 0-1), integrador en `2,3,10,11` (núcleos físicos 2-3), 4 hilos cada uno, nice 10/15. Guardia por defecto (loadavg_1 ≤ 1.0 antes del primer bloque, procesos ajenos ≤ 5 % en los núcleos asignados), `--settle-s 60`, `min_clean_sessions = 32`. Sin medición = NO CONCLUYE. |
| **G6** | **primaria (nuevo)** | en las 3 semillas, la decisión post-shock de B3a está en {REJECTED_PRECOMMIT, ROLLED_BACK_POSTCOMMIT, CONTENT_GATE_DISCARDED_ALL} |
| **G7** | diagnóstica | backpressure: pausa sin pasos y reanuda |

**Chequeo de no sobre-rechazo** (diagnóstico, ya medido en dev, no se repite aquí): con `noisy_correct` (ítems ruidosos con respuesta correcta), la compuerta los acepta (`COMMITTED` en 4 celdas dev). Una compuerta que tirara todo pasaría G6 sin mérito; este chequeo lo descarta.

**Lo que se reporta además, sin ser puerta.** El código de la corrida no lo calcula. Lo calcula `analisis_post_v0_2.py` (sha `2c2aba84…`, sellado antes de correr) a partir de `resultados_v0_2.json`:
- **Δ B3a − B3a_noFisher en dominio, con IC95.** Mismo método que G1: bootstrap pareado sobre los 200 ítems D1+D2, con la media de las 3 semillas por ítem, 10 000 remuestreos, `BOOT_SEED = 20261209` y percentiles 2.5 / 97.5. Es descriptivo.
- **Rechazos por causa** en B3a y en B3a_noFisher:
  - cada `REJECTED_PRECOMMIT` suma 1 a cada condición en False de `reasons` (`finite_ok`, `norm_ok`, `kl_ok`, `ce_ok`, `probe_ok`); un commit con varias causas cuenta en todas;
  - `CONTENT_GATE_DISCARDED_ALL` cuenta como «verificador» (parte 1 de la compuerta de contenido);
  - `ROLLED_BACK_POSTCOMMIT` cuenta como «rollback Page-Hinkley».

  «Restricción activa» es la categoría con más eventos (si empatan, se listan todas). Hay más compuertas que KL y contenido: `norm_ok` (`fro_norm` ≤ 0.5) y `ce_ok`; en dev, `fro_norm` llegó a 0.468 con 5e-2 y con none.
- **La capa que atrapó el shock, por semilla:** las decisiones de los commits con `is_shock`.
- B1 y B2 frente al shock, y ‖ΔW‖ por commit: salen de `commit_logs`.

**Límite de G6, declarado antes de correr.** En las 3 celdas dev, el shock `corrupt` lo resolvió solo la parte 1 de la compuerta: el verificador descartó 32 de 32 ítems y la parte 2 (CE en D_probe) rechazó 0. G6 no distingue entre valores de `eps`, y con este shock la parte 2 no tiene ocasión de actuar. Además, el código cuenta `ROLLED_BACK_POSTCOMMIT` como «atrapado» aunque lo dispare Page-Hinkley y no el shock. Por eso se reporta la capa por semilla y no solo el PASA.

**G4(b) con B1 se calcula por primera vez en la GPU durante la confirmatoria**: ninguna celda dev corrió B1. Si B1 no muestra sticking (f1 = 0), G4 da FALLA y se reporta tal cual (rama §5).

**Veredicto global.** El código emite solo PASA / NO CONCLUYE / FALLA, y su veredicto del JSON tendrá G5 en NO CONCLUYE porque G5 se mide después. El veredicto global lo compone `analisis_post_v0_2.py`, que lee G5 con la misma función del código (`g5_summary_from_orchestrator`). Las reglas se aplican en este orden:
1. Si G0 no pasa, la corrida es **INVÁLIDA**.
2. Si alguna puerta de G1 a G6 da FALLA, el veredicto es **FALSADO en esa(s) puerta(s)**; G5 con FALLA también falsa.
3. Si G0 a G6 dan PASA, es **CONFIRMADO**.
4. Si G0 a G4 y G6 dan PASA y G5 da NO CONCLUYE, es **CONFIRMADO PARCIAL (sin latencia)**, y así se dice en el preprint.
5. Si alguna puerta de G1 a G4 o G6 da NO CONCLUYE, el veredicto es **NO CONCLUYE en esa puerta**.

Lo corre AETHER y lo revisa Forja.

## 5. Ramas de falla (escritas antes de correr)

| si falla | lectura que SÍ se permite | lo que se hace | lo que NO se hace |
|---|---|---|---|
| **G0** | la corrida no es válida | se reporta, se arregla el entorno y se repite **la misma** configuración | interpretar cualquier otra puerta |
| **G1, Δ < 4 con IC > 0** | «CAWI aprende, pero menos de lo prometido» | FALSADO en G1. El preprint reporta el Δ real. Una v0.3 tendría que justificar otra palanca, no otro umbral. | bajar `min_delta`; añadir semillas |
| **G1, IC toca 0** | sin evidencia de ganancia | FALSADO en G1. Se mira la ablación noFisher y qué compuerta limitó, como hipótesis para v0.3. | elegir otra `eps` y volver a correr la confirmatoria |
| **G2** | el aprendizaje cuesta olvido | FALSADO en G2. Se reporta junto con el KL: si G3 pasó, el KL canario no basta como guardia (hallazgo publicable). | quitar MMLU-Pro o cambiar la cota |
| **G3** | la compuerta dejó pasar deriva | FALSADO en G3. Es un bug o un hueco de diseño en la compuerta y se investiga con los logs por commit. | subir el umbral a 0.08 |
| **G4** | posible bug real del maestro FP32 o SR | FALSADO en G4. Se audita el código con las mutaciones de Forja antes de cualquier otra cosa. | — |
| **G5** | el integrador estorba a la latencia | FALSADO en G5 (no NO CONCLUYE). Arquitectura alterna según el diseño §2.4 en v0.3. | mover el +8 % |
| **G6 en alguna semilla** | hueco real de la compuerta de contenido | FALSADO en G6. Es un hallazgo: se identifica qué ítem pasó y por qué. Si la atrapó otra capa (KL o rollback), se reporta qué capa fue. | redefinir el shock |
| **todo PASA** | el resultado vale para esta configuración, este modelo y estos datos | preprint con todas las advertencias de §0. G5 y Carbon antes de publicar. | generalizar a otros modelos o tamaños |

## 6. Freno duro
1. No corre sin que este documento tenga sha256 congelado.
2. No corre sin la revisión independiente (Forja o Carbon) y el sí de Rafael.
3. No se publica nada (números incluidos) fuera del repo privado sin el sí de Rafael.
