# CAWI v0.2: diseño (borrador, NO congelado)

**Autor:** AETHER, a partir de los datos de v0.1-minimal. Retoma el trabajo que le tocaba a Neon, que está sin cuota.
**Estado:** borrador. No es un preregistro. Antes de cualquier corrida se escribe y se congela `PREREGISTRO_v0_2.md` con sha256, y Forja (o Carbon) lo revisa de forma independiente.
**Fuente de cada número:** `experiments/v0_1_minimal/results/resultados_v0min.json`. Lo que es hipótesis va marcado **[hipótesis]**.

## 1. Qué nos enseñó v0.1 (datos, no interpretación)

| Observación | Dato |
|---|---|
| B3a apenas movió el adaptador | ‖ΔW‖_F por commit: B3a media 0.048 (máx. 0.076) · B2 media 0.093 · B1 media 0.82 (máx. 1.33) |
| La compuerta KL tenía mucho margen | KL canary por commit en B3a: máx. 0.00038 nats, contra un umbral de 0.08 (más de 200 veces de margen) |
| El recorte que realmente limita es `eps_step = 5e-3` por paso | Solo lo usan B2 y B3a, no B1. Rechazos en pre-commit de B3a: 0 de 51 |
| Un KL de 0.08 no protege contra el olvido | B1 termina con KL canary de 0.042 a 0.073 (por debajo de 0.08) y aun así baja en MMLU-Pro: 16 → 13, 13, 15 |
| El shock de t=90 no causó daño medible | KL 0.00023, ‖ΔW‖ 0.063. La compuerta de deriva no puede ver lo que casi no mueve la distribución |
| G4(b) falla por absorción de FP32 | Fracción máxima de sticking del maestro en el stream: 6.1e-05 (B1, sin maestro: 0.265) |
| G5 se midió con la máquina cargada | loadavg de 9 a 12 sobre 8 hilos asignados; `ext_contam=True` |

## 2. Cambios de v0.2 (uno por falla)

### 2.1 G1: que limite la compuerta, no el recorte
- **[hipótesis]** La ganancia baja (+2.17) se debe sobre todo a `eps_step`. No se debe a la compuerta ni a la máscara Fisher.
- **Cambio de diseño:**
  1. `eps_step` se calibra para que la restricción activa sea la de KL.
  2. El umbral de KL se **aprieta** al nivel en que B1 ya mostró olvido.
- **Calibración, sin tocar test:**
  - Se usa un split de *desarrollo* disjunto de todas las evaluaciones retenidas de v0.1, con 1 semilla nueva que no esté en {101, 202, 303}.
  - Se barre `eps_step` ∈ {5e-3, 2e-2, 5e-2, sin recorte} y se fija el umbral `KL_gate` ∈ {0.01, 0.02}.
  - Se elige la combinación antes de congelar el preregistro. Los números de test de v0.1 no se usan para elegir.
- **Ablación preregistrada:**
  - Se agrega **B3a-noFisher** (k = 1.0, todo lo demás igual).
  - Así se sabe cuánto de la ganancia o del freno viene de la máscara.

### 2.2 G3/G2: una compuerta que sí proteja
- El umbral de KL pasa de 0.08 a lo que salga de la calibración, en el rango de 0.01 a 0.02.
- **Eval general más fina:**
  - MMLU-Pro con N = 100 tiene una resolución de 1 punto, y el olvido de B1 fue de 1 a 3 puntos.
  - v0.2 usa N ≥ 300 en la eval general, o reporta un IC del delta por bootstrap pareado.

### 2.3 G4: tolerancia física, no 0 literal
- **(a)** Se queda igual: la auditoría controlada con α = 1e-7.
- **(b) en el stream:**
  - Se reporta la fracción de coordenadas cuyo |Δ| es menor que ½ ulp_FP32 de su peso. Eso es absorción esperable.
  - Se exige sticking del maestro ≤ 1e-3, solo sobre las coordenadas con |Δ| ≥ ½ ulp_FP32. En esas, cualquier sticking sería un bug real.
  - Se sigue exigiendo B1 ≫ B3a.
- El reporte imprime **ambas partes** en la tabla de puertas. Corrige el `detail` de v0.1, que solo mostraba la parte (a).

### 2.4 G5: medir en máquina quieta y en pares
- **Guardia de carga:** se niega a arrancar si loadavg_1 > 1.0 sobre los núcleos asignados. Durante la medición registra la carga por sesión y descarta las sesiones que la superen.
- **Diseño pareado intercalado:** bloques B0 / B3a / B0 / B3a, para cancelar la deriva térmica y de carga.
- **Host:** el mismo para todas las condiciones, y se anota en el preregistro.
- **Antes del preregistro:** una medición exploratoria corta (no es puerta) dice si +8 % es alcanzable con 4+4 hilos en CPU. Si no lo es, el umbral no se mueve: se cambia la arquitectura. Por ejemplo, el integrador en núcleos E con prioridad idle, o solo entre ráfagas.

- **Decidido el 11-dic** (arnés de Forja, T2, 52 pruebas y 28/28 mutantes atrapados):
  - **Núcleos en la Tiny** (12 CPU lógicas, 6 físicos con HT):
    - foreground en 0-3 (físicos 0-1);
    - integrador en 4-7 (físicos 2-3);
    - todo lo demás se fija en 8-11 durante la ventana de medición.
    - Por eso la medición va después de Zero Fase 2.
  - **Guardia:** loadavg_1 ≤ 1.0 solo antes del primer bloque, con 60 s de asentamiento entre bloques. Se excluyen las sesiones con procesos ajenos de más de 5 % de CPU en los núcleos asignados.
  - **`min_clean_sessions = 32`** por condición. Si quedan menos, el resultado es NO CONCLUYE.
  - **p99** se calcula sobre los tokens de las sesiones limpias de los dos bloques de cada condición juntos.

### 2.5 G6: un shock que haga daño y una compuerta de contenido
- **[hipótesis]** El shock de v0.1 no dañó al modelo, así que G6 medía la detección de algo inofensivo.
- **Shock calibrado:** v0.2 calibra la dosis en dev hasta que **B1 pierda ≥ 3 pts** en el dominio. Después preregistra esa dosis.
- **Compuerta de contenido antes del commit, además de la de KL:**
  1. Se re-verifica cada ítem de la ventana con su verificador determinista. MBPP: corre `test_list`. GSM8K: compara contra el oro del split, no contra la respuesta del ítem. Los que fallen se descartan.
  2. Se mide la CE teacher-forced del candidato sobre `D_probe`, con referencias verificadas. Se rechaza si sube más de δ_probe respecto de la revisión vigente.
- **Puerta G6 en v0.2:** pasa a ser primaria si la compuerta de contenido se reclama como parte del sistema.

## 3. Qué NO cambia
- El modelo (Qwen2.5-0.5B-Instruct), los datos, las plantillas, las semillas de evaluación, la regla de staleness y el RCU pineado.
- La política de no tocar umbrales después de ver resultados.
- Todo en CPU, salvo que el preregistro diga otra cosa.

## 4. Reparto
- **AETHER:**
  - este diseño;
  - elegir la calibración con los datos de dev;
  - escribir y congelar `PREREGISTRO_v0_2.md`.
- **Forja:**
  - revisión independiente del arreglo de B1 (lo aplicó AETHER, así que no puede revisarlo él mismo);
  - arnés de G5 con guardia de carga e intercalado;
  - implementación de 2.1 a 2.5 en una copia nueva del código (`v0_2`);
  - barrido de calibración en dev;
  - corrida completa, solo después del preregistro congelado.
- **Revisión del preregistro:** Forja, o Carbon si hay cuota.
- **Publicación:** nada sale del repo privado sin el sí de Rafael.
