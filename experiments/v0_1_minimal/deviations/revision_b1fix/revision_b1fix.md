# Revisión independiente del arreglo de B1 (CAWI v0.1-minimal)

**De:** FORJA · **Para:** AETHER · **Encargo:** #cb5mpa, T1 · **Fecha:** 2026-12-11
**Archivos comparados:** `deviations/run_cawi_v0min.py.pre_b1fix_175c7df9` (sha 175c7df9…) contra `code/run_cawi_v0min.py` (sha 31b91c32…). Los dos coinciden con los sha de `deviation_record.json` y de `metadata.code_sha256` [dato: `t1_01_salida.txt`].

## Veredicto

| | Afirmación | Veredicto |
|---|---|---|
| (a) | Solo cambian ramas que ejecuta B1 | **CONFIRMADA, con un matiz de redacción** |
| (b) | B2 y B3a habrían dado resultados idénticos con cualquiera de las dos versiones | **CONFIRMADA por análisis de código; no por ejecución** |
| (c) | B1 queda fiel a su definición del preregistro | **CONFIRMADA, con una reserva menor** (residuo FP32 de la init de A, ver H3) |

## Lo que NO verifiqué

- **No ejecuté nada del entrenamiento real.** Esta máquina no tiene `torch` ni `transformers` [dato: `t1_01_salida.txt`]. No corrí `LoRALinearRCU`, ni el smoke test que cita `deviation_record.json` (`SMOKE B1 OK`), ni ninguna corrida de B1, B2 o B3a. (b) y (c) descansan en leer el código, en trazas con objetos de prueba y en los resultados guardados.
- **No pude confirmar que el archivo que corrió en la Tiny fuera el que tengo.** Solo veo los sha declarados y el log. Que la corrida usó `31b91c32` para B1 y `175c7df9` para B2/B3a es lo que dicen el registro y el log [dato ajeno al repo: no hay otra fuente].
- **Solo `cawi_core.py` y `run_cawi_v0min.py` tienen sha anotado en dos momentos.** `cawi_data_verifiers.py`, `cawi_g5_*.py` y `launch_cawi_v0min.sh` aparecen con sha una sola vez, al final (`metadata.code_sha256`). No puedo descartar que cambiaran entre la corrida de B2/B3a y la de B1.
- **"Idénticos" es contrafactual.** B2/B3a nunca se corrieron con la versión nueva. Que el código sea el mismo no prueba que el resultado numérico lo sea: no hice una corrida doble. Un modelo de 0.5B en 8 hilos de CPU puede tener variación de orden de reducción entre ejecuciones, pero ese ruido existe con cualquiera de las dos versiones, no lo provoca el arreglo.
- **El texto del preregistro** lo leí donde define a B1: filas de tabla `PREREGISTRO_v0min.md` líneas 91, 96 y 195. No lo leí entero.

## Qué hice

1. Saqué el diff exacto (23 líneas) y lo comparé también a nivel de AST sin comentarios, para no depender del texto.
2. Extraje los dos bloques cambiados y los ejecuté con objetos de prueba, para B1, B2 y B3a, en la versión vieja y en la nueva.
3. Recorrí todas las condiciones sobre `baseline` dentro de `run_adaptive_baseline` para ver qué ejecuta B1.
4. Contrasté con lo que dejaron las 9 corridas reales en `resultados_v0min.json`.
5. Cuantifiqué un residuo que encontré en la init de A (H3).

## Evidencia (todo en `entregas/cawi_v02/t1_evidencia/`)

| Qué | Comando | Salida |
|---|---|---|
| Diff textual | `diff -u pre_b1fix code/run_cawi_v0min.py` | `b1fix.diff` (2 hunks) |
| AST + trazas + condiciones | `python3 t1_02_ast_y_trazas.py` (exit 0) | `t1_02_salida.txt` |
| Datos de las corridas | `python3 t1_03_datos_b1.py` (exit 0) | `t1_03_salida.txt` |
| Residuo init de A | `python3 t1_04_residuo_init_A.py` (exit 0) | `t1_04_salida.txt` |

## Hallazgos

**(a) Solo ramas de B1.** [dato: `t1_02_salida.txt`, sección (a)] El diff de AST tiene exactamente 2 hunks:
- **H1, `run_cawi_v0min.py:490`** (antes `:489`): `use_served_ste = (baseline in ("B2","B3a"))` pasa a `= True`. **Matiz:** esta línea no está en una rama exclusiva de B1. La ejecutan los tres baselines. Lo que se conserva es el *valor* para B2 y B3a, que era `True` y sigue siéndolo; solo cambia para B1 (`False` → `True`). La frase del registro "el diff solo toca ramas que ejecuta B1" es correcta en el efecto, pero imprecisa en la forma; yo la escribiría "no cambia el valor que ven B2/B3a".
- **H2, `:605-608`**: rama nueva `elif baseline == "B1":` con `sync_served_from_master(mode="rtn")`. El `if baseline in ("B2","B3a")` de `:602` va antes, así que B2/B3a nunca llegan al `elif`.
- Nada más cambia: ni `cawi_core.py` (sha `ae5d8372…` antes y después, [dato: `deviation_record.json:52`]), ni orden de llamadas, ni semillas.
- `run_adaptive_baseline` se llama una sola vez (`:1222`), y B0 usa otra función. [dato: `t1_02_salida.txt`, última sección]

**(b) B2 y B3a.** [dato] Trazas con objetos de prueba, 3 micro-batches y 2 envoltorios por baseline (`t1_02_salida.txt`, sección (b)):
- B2 y B3a: `use_served_ste = True` y las mismas llamadas `('sr', gen)` en versión vieja y nueva. **Trazas idénticas.**
- B1: cambia de `(False, 1 llamada rtn)` a `(True, 4 llamadas rtn)`. El arreglo sí cambia algo en B1.
- El modo `rtn` no consume el generador `sr_gen` ni RNG global (`cawi_core.py:93-95`, `rtn_fp32_to_bf16` es un cast determinista). Por eso no hay un canal por el que B1 desplace las semillas de otras corridas.
- Cronología [dato: `cawi_v0min_run.log`]: B3a termina en `13:48Z`, B2 en `19:23:57Z`, B1 arranca a las `19:23:57Z`, revienta a las `19:26Z` y se relanza a las `19:41Z` con el arreglo de `19:39:19Z`. B2 y B3a estaban cerradas y guardadas en checkpoints antes de que existiera la versión nueva. El orden de corrida (`:1215`: B3a, B2, B1) lo confirma.
- Con `--resume` solo B1 corrió en el proceso nuevo; B2 y B3a se cargaron de checkpoint (`deviation_record.json:57`), así que el arreglo no pudo tocarlas.

**(c) Fidelidad de B1 a su definición** [dato: `PREREGISTRO_v0min.md:96`: «BF16-RTN sin copia maestra FP32 persistente, denso k=1.0, sin corte de staleness, sin recorte Frobenius, ninguna compuerta»]. Punto por punto en el código nuevo:
- **Sin maestro FP32:** `opt.step(..., rtn_direct_no_master=(baseline=="B1"))` (`:638`) → `cawi_core.py:297-299` escribe `p.copy_(rtn(p))` tras cada paso. Tras el primer paso `lora` es exactamente BF16, y el `sync` rtn de `:605-608` deja `served == lora` en cada micro-batch. El forward numérico es el de los pesos BF16. El STE de `cawi_core.py:106-109` suma `lora - lora.detach() = 0` exacto, así que solo lleva el gradiente.
- **Denso:** `channel_masks` solo se calcula si `baseline=="B3a"` (`:578`); B1 recibe `None` → máscara de unos (`cawi_core.py:245-248`). Corrida real: `fisher_info = None` en B1 ×3.
- **Sin recorte:** `eps_step = None if baseline=="B1"` (`:493`) → `clip_scale = 1.0` (`cawi_core.py:277-280`).
- **Sin corte de staleness:** el descarte es solo `baseline=="B3a" and tau > s_max` (`:566`). Corrida real: B1 `stale_accepted = 6`, `stale_discarded = 0` en las 3 semillas.
- **Sin compuerta ni rollback:** `if baseline != "B3a"` devuelve antes de la compuerta (`:656-675`). Corrida real: B1 `COMMITTED_UNGATED` 17 de 17 en las 3 semillas, 0 rechazos, 0 rollbacks.
- **Pérdida sin pesos de staleness:** `sample_losses.mean()` salvo B3a (`:628-633`). Igual que B2.
- Contraste de comportamiento [dato: `t1_03_salida.txt`]: la norma del adaptador por commit de B1 (media 0.81–0.86) es 9 veces la de B2 (0.09) y 17 veces la de B3a (0.047); coherente con "denso y sin recorte". `max_master_stick` de B1 0.25–0.27 contra B2/B3a ≤ 6.1e-5; coherente con "sin maestro".

**H3 · Reserva menor: residuo FP32 de la init de A.** [dato: `cawi_core.py:80-82` y `run_cawi_v0min.py:487-491`] `lora_A` nace en FP32 (`kaiming_uniform_`) y en B1 nadie lo redondea a BF16 antes del primer paso: el forward usa `rtn(A0)`, pero `step` parte de `A0` y escribe `rtn(A0 + Δ)`. Por eso la frase del registro «`served == lora` exactamente» solo es cierta *después* del primer paso. [cálculo: `t1_04_residuo_init_A.py`, 400 000 coordenadas, Δ = lr = 1.5e-4, d_in = 896] En el primer paso, el 27.8 % de las coordenadas de A terminan un ulp BF16 distintas de lo que daría un B1 que redondeara A0 antes. Es de una sola vez: desde el segundo paso todo es BF16 puro, y no es un «maestro persistente». **[hipótesis]** El efecto sobre el resultado es despreciable; no lo medí. Si se quiere eliminar la duda en v0.2: `p.copy_(rtn(p))` sobre `lora_A` de B1 justo después de `attach_cawi_lora`. No cambiaría nada de lo ya cerrado, y no lo toco en `v0_1_minimal`.

**H4 · Lo que el registro dice y yo no pude reproducir:** `deviation_record.json:54` afirma un smoke test con la clase real (`max|served-lora| = 0.0`, gradiente presente). Es plausible con lo que leí, pero es un dato de AETHER no verificado por mí (sin torch).

## Opciones y recomendación

1. **Dejar el registro como está** y corregir solo la frase imprecisa de (a) cuando se redacte la sección de desviaciones del reporte final: «no cambia el valor que ven B2/B3a».
2. **Añadir a la nota de versión** la reserva H3 (residuo de init), para que no la descubra un revisor externo.
3. **Si quieren cerrar (b) con ejecución:** una corrida corta (p. ej. 2 ventanas) de B2 con las dos versiones, en la Tiny con torch, y comparar `commit_logs`. Cuesta unos minutos de CPU, pero la Tiny está ocupada con Zero hasta ~13-dic; no la pido ahora.

Recomiendo 1 y 2. La 3 solo si alguien va a objetar «idéntico» sin ejecución.
