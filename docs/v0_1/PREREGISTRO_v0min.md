# Preregistro Experimental Congelado: CAWI v0.1-Minimal (Fase 1, CPU, sin migración de KV)

**Archivo:** `/mnt/datos/cerebros/neon/entregas/cawi_1/PREREGISTRO_v0min.md`  
**Versión:** v0.1 (revisión post-auditoría de Carbon cerrando CC1–CC4; congelado antes de correr Parte C)  
**Estado:** CONGELADO PREVIO A CUALQUIER CORRIDA EXPERIMENTAL (sujeto a auditoría final de Carbon sobre v0.1 y autorización «adelante» de AETHER antes de iniciar Parte C)  
**Fecha de congelación:** 2026-12-09  
**Especificación asociada:** `/mnt/datos/cerebros/neon/entregas/cawi_1/CAWI_v0.md` (v0.1)  

---

## 0. Lo que NO verifiqué

1. **No se ha ejecutado ninguna corrida de entrenamiento ni evaluación experimental completa de CAWI ni de ningún baseline (B0, B1, B2, B3a).** Los conjuntos de evaluación retenidos (`GSM8K[test]`, `MBPP[sanitized][test]`, `MMLU-Pro[test]`) **no han sido inferidos ni puntuados**.
2. **Solo se ejecutó un smoke test técnico de CPU** con un prompt sintético fijo (`smoke_cpu_fast.py`, log en `/mnt/datos/cerebros/neon/trabajo/cawi_work/smoke_cpu.log`, JSON en `/mnt/datos/cerebros/neon/trabajo/cawi_work/smoke_cpu_results.json`) para medir velocidades reales (`tok/s`, latencia de paso LoRA, RAM y disco) y verificar el redondeo estocástico BF16 a nivel de bits.
3. **Ejecución en CPU vs. GPU:** La máquina Tiny (`Intel Core i5-12600T`, 6 núcleos / 12 hilos, 30 GiB RAM) carece de GPU y de instrucciones `AVX-512 BF16` / `AMX`. Las multiplicaciones matriciales correrán en `float32` AVX2 nativo mientras la cuantización IEEE-754 BF16 de los adaptadores servidos (RTN vs. SR insesgado) se aplica **exactamente bit a bit** (`bf16 -> fp32` es 100% sin pérdida). Por lo tanto, Parte C **no verifica** contención de VRAM/HBM ni kernels Tensor Core BF16 de GPU.
4. **B3b (migración de caché KV en vuelo tipo LiveLoRA/CacheReforge) NO entra en este experimento.** Queda estrictamente diferido a Fase 2.
5. **No se probaron otros modelos distintos de `Qwen/Qwen2.5-0.5B-Instruct`** en el smoke test CPU porque las cifras medidas en 0.5B ya fijan el presupuesto real de Parte C en `~14.0–17.5 horas` (escalar a 1.5B lo elevaría a >40 horas bajo el tope de 8 hilos / `nice -n 10`).
6. **Régimen de supervisión de Fase 1 (CC1.3):** Cuando el modelo falla ($v(x_t, y_{\text{pred}}) = 0$), el canal online aporta la solución de referencia verificada $y_t^*$ del split `train` (estrictamente disjunto de `test`). Por tanto, Parte C evalúa **SFT online híbrido con retroalimentación humana/de referencia verificada** (reportando explícitamente la fracción de pasos auto-verificados vs. corregidos), **no** auto-mejora autónoma sin etiquetas externas.

---

## 1. Smoke Test Real en CPU y Dimensionamiento de Hardware

Antes de fijar tamaños de muestra o baselines, se ejecutó un benchmark real en Tiny bajo las restricciones exactas de producción (`OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`, `torch.set_num_threads(8)`, `nice -n 10`, Python `3.14.4`, PyTorch `2.15.0+cpu`, Transformers `5.27.0`, `HF_HOME=/mnt/datos/cerebros/neon/trabajo/hf_cache`).

### 1.1 Hallazgo de ISA y Precisión en Tiny (`[dato]`)

- `lscpu` confirmó que `Intel Core i5-12600T` (Alder Lake) soporta `avx2`, `fma`, `avx_vnni`, pero **no** `avx512_bf16` ni `amx_bf16`.
- En forward de 64 tokens sobre `Qwen/Qwen2.5-0.5B-Instruct`:
  - `bfloat16` emulado en CPU: **`4,516.64 ms`** `[dato]`
  - `float32` AVX2 nativo: **`961.17 ms`** (**`4.70×` más rápido**) `[dato]`
- **Decisión técnica congelada:** El modelo base y los cómputos matriciales corren en `float32` AVX2 nativo, pero cada exportación del adaptador LoRA al buffer de servicio RCU ejecuta la cuantización **exacta bit a bit a IEEE-754 BF16** (`sr_fp32_to_bf16(p).to(torch.float32)` para SR insesgado; `p.to(torch.bfloat16).to(torch.float32)` para RTN). Dado que todo valor BF16 es exactamente representable en FP32 con los 16 bits bajos de mantisa en cero, la dinámica de cuantización y *weight sticking* BF16 es **idéntica bit a bit** a la de servicio BF16 nativo.

### 1.2 Métricas Medidas en el Smoke Test (`Qwen/Qwen2.5-0.5B-Instruct`, `[dato]`)

Fuente cruda: `/mnt/datos/cerebros/neon/trabajo/cawi_work/smoke_cpu_results.json` y `/mnt/datos/cerebros/neon/trabajo/cawi_work/smoke_cpu.log`.

| Métrica medida | Valor real `[dato]` | Uso en dimensionamiento |
|---|---:|---|
| Arquitectura verificada (`config.json`) | $L=24$, $d=896$, $d_{\text{ff}}=4864$, $n_h=14$, $n_{\text{kv}}=2$, $d_{\text{kv}}=128$, $V=151936$ | Confirma fórmula exacta de `CAWI_v0.md` §3.8 |
| Parámetros LoRA ($K=2$ últimos bloques `[22, 23]`, 7 proyecciones, $r=8$) | **`366,592`** | Coincide al entero con $2 \times 8(9d+2d_{\text{kv}}+3d_{\text{ff}})$ |
| Tiempo de carga del modelo (FP32) | `0.872 s` | Despreciable |
| Prefill 256 tokens (FP32, 8 hilos) | `2,971.33 ms` (**`86.16 tok/s`**) | Base para eval MMLU-Pro y prefill de stream |
| Decode 64 tokens, `B=1` con KV cache | **`7.81 tok/s`** (`TPOT p50=121.61 ms`, `p95=164.53 ms`, `p99=204.72 ms`) | Base para latencia foreground (`ΔTPOT p99`) |
| Decode 64 tokens, `B=1` con wrappers LoRA ($K=2, r=8$) | `TPOT p50=111.31 ms`, **`p99=207.76 ms`** (**`+1.49%`** vs. base) | Confirma holgura amplia frente a puerta `+8%` |
| Decode 64 tokens por lotes (`B=4`, eval offline) | **`22.58 tok/s` agregados** (`2.83 s/prompt`, `2.89×` vs. `B=1`) | Tasa base para dimensionar evals completos a `192/160` tokens (sin truncar a 64) |
| Evaluación canary Forward-KL (`16 × 128` tokens) | `24.087 s` (`~18 s` a `16 × 96` tokens) | Factible en cada commit pre-publicación |
| 1 paso completo LoRA (`B=2, L=256`, fwd+bwd+AdamW+SR) | **`7.890 s`** media (`[8.015, 7.858, 7.796] s`) | 60 pasos/corrida $\approx$ `7.9 min` |
| Exportación SR bit-a-bit de 366,592 parámetros | **`18.089 ms`** | Despreciable frente al paso de gradiente |
| Micro-test de sticking ($\alpha=10^{-7}$, $|w_0|=0.0500488$, 500 pasos) | RTN directo: **`100.0%` sticking** · FP32+SR: **`0.0%` sticking** ($\bar{\Delta}=4.983\times 10^{-5}$ vs. $5.000\times 10^{-5}$) | Verifica implementación bit-a-bit antes de Parte C |
| Pico de RAM (RSS del proceso) | **`4.394 GiB`** (de 30 GiB totales) | >25 GiB libres; sin impacto sobre Ariadna |
| Uso actual de disco (`/mnt/datos/cerebros/neon/trabajo/`) | `1.7 GiB` (`cawi_venv`) + `954 MiB` (`hf_cache`) + `40 KiB` (`cawi_work`) = **`2.65 GiB`** | De 1.6 TB libres en `/mnt/datos` |

### 1.3 Presupuesto Realista de Tiempo para Parte C (`[cálculo]`, actualizado por CC4)

**Regla estricta de longitud (CC4):** Todas las generaciones online y todas las evaluaciones retenidas usan **`max_new_tokens = 192` para GSM8K y `max_new_tokens = 160` para MBPP** — **nunca** se truncan a 64 tokens (64 tokens se usa exclusivamente en la sonda controlada de latencia `G5`). Recalculado con las tasas reales medidas (`7.81 tok/s` en `B=1`, `22.58 tok/s` agregados en `B=4`, `86.16 tok/s` prefill, `7.89 s` paso LoRA a `L=256` $\to \approx 8.7\text{ s}$ a `L_max=320`) y longitudes medias realistas (`~145` tokens nuevos en GSM8K, `~115` en MBPP; peor caso `192` y `160`):

- **B0** (base congelado, determinista, 1 corrida compartida por las 3 semillas):
  - Evaluación retenida completa (`100` $D_1$ a `192` + `100` $D_2$ a `160` en `B=4` + `100` `MMLU-Pro` por prefill): **`~25.2 min`** media (**`~31.5 min`** peor caso) + sonda de latencia `G5` (`32` sesiones × `64` toks a `4` hilos): `~6 min` $\Rightarrow$ **`~31–38 min`**.
- **Cada corrida adaptativa (B1, B2 o B3a × 1 semilla):**
  - Decodificación del stream online (`120` ítems a `B=1`, `7.81 tok/s`): **`~33.3 min`** media (**`45.1 min`** peor caso).
  - Evaluaciones retenidas por corrida (`100` $D_1$ en $t=60$ + `100` $D_1$ + `100` $D_2$ en `B=4` + `100` `MMLU-Pro` por prefill en $t=120$): **`~40.9 min`** media (**`51.2 min`** peor caso).
  - Entrenamiento (`60` pasos LoRA a `L_max=320` $\approx 8.7\text{ s}$) + `15` sondas Fisher sobre $W_p$ + hasta `16` compuertas canary (`16 × 96` toks) + logging de Forward-KL en lote de dominio + sonda concurrente `G5`: **`~11 min`** en `B1`/`B2` y **`~24 min`** en `B3a`.
  - Subtotal por corrida adaptativa: **`~85 min`** en `B1`/`B2` (**`~107 min`** peor caso) y **`~98 min`** en `B3a` (**`~120 min`** peor caso).
- **Pruebas de componente aisladas:** Auditoría controlada de *weight sticking* `G4` ($\alpha=10^{-7}$, 500 pasos, `366,592` coords) + prueba de *backpressure* con `M_budget` acotado `G7`: **`~3 min`**.
- **Total realista de Parte C (`1×B0 + 3×B1 + 3×B2 + 3×B3a` en cola secuencial de $\le 8$ hilos, `nice -n 10`, en `tmux`/`nohup`):** **`~14.0 horas` realistas (`~17.5 horas` en tope de `max_new_tokens`)** `[cálculo]`. (Opcionalmente, las evaluaciones retenidas offline de `B0`/post-corrida podrán correr en 2 procesos de 4 hilos = 8 hilos totales, **nunca** durante la medición concurrente `G5`.)

---

## 2. Licencias Verificadas (Modelos, Benchmarks y Software)

Se respetó `robots.txt` (`https://huggingface.co/robots.txt` devuelve `Allow: /`; `raw.githubusercontent.com/robots.txt` devuelve 404). Todas las licencias fueron verificadas directamente el **2026-12-09** en metadatos API y archivos `LICENSE` oficiales (`[dato]`):

| Artefacto | ID / Repositorio oficial | Licencia verificada | Fuente primaria consultada (HTTP 200) | Estado |
|---|---|---|---|---|
| **Modelo base** | `Qwen/Qwen2.5-0.5B-Instruct` | **Apache-2.0** | HF API (`cardData.license='apache-2.0'`, `gated=False`) + `huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/raw/main/LICENSE` | **APROBADO** |
| **Dominio 1 ($D_1$, Aritmética)** | `openai/gsm8k` (`config="main"`) | **MIT** | HF API (`['mit']`) + `raw.githubusercontent.com/openai/grade-school-math/master/LICENSE` | **APROBADO** |
| **Dominio 2 ($D_2$, Código Python)** | `google-research-datasets/mbpp` (`config="sanitized"`) | **CC-BY-4.0** (dataset HF) / **Apache-2.0** (repo upstream) | HF API (`['cc-by-4.0']`) + `raw.githubusercontent.com/google-research/google-research/master/LICENSE` | **APROBADO** |
| **Ancla / Canary / Retención ($\mathcal{D}_{\text{gen}}$)** | `TIGER-Lab/MMLU-Pro` | **MIT** (dataset HF) / **Apache-2.0** (repo upstream) | HF API (`'mit'`) + `raw.githubusercontent.com/TIGER-AI-Lab/MMLU-Pro/main/LICENSE` | **APROBADO** |
| *Descartado:* OpenBookQA | `allenai/openbookqa` | `unknown` en HF API | HF API (`cardData.license=['unknown']`) | **RECHAZADO** (licencia no clara) |
| *Descartado:* AI2 ARC | `allenai/ai2_arc` | `CC-BY-SA-4.0` (ShareAlike) | HF API (`cardData.license=['cc-by-sa-4.0']`) | **RECHAZADO** (se prefiere MIT/Apache-2.0 puro) |

*(Nota: todo el código de evaluación, LoRA, RCU, SR y verificadores se implementará desde cero en Python/PyTorch propio bajo `/mnt/datos/cerebros/neon/trabajo/`, sin copiar código de repositorios sin licencia o CC-BY-NC como SMF o TTT-E2E.)*

---

## 3. Baselines Congelados (B0, B1, B2, B3a — Sin B3b)

**Exclusión explícita:** **B3b (migración de caché KV en vuelo tipo LiveLoRA / CacheReforge) NO forma parte de este preregistro ni de Parte C.**

**Nota metodológica sobre atribución de factores (CC4 / auditoría de Carbon):** En el stream principal con `lr = 1.5e-4`, `B1` difiere de `B3a` en 4 factores simultáneos (BF16-RTN sin maestro FP32, denso $k=1.0$, sin corte de staleness y sin compuerta KL/rollback) y `B2` difiere en 3 factores (síncrono, denso $k=1.0$ y sin compuerta KL/rollback). En consecuencia, el stream compara **paquetes de sistema completos**, mientras que las atribuciones aisladas por pieza provienen de pruebas dedicadas: **`P2`** (FP32+SR vs. BF16-RTN) en la auditoría controlada $\alpha=10^{-7}$ (`G4`), **`P3`** (compuerta + rollback) en el evento `t_shock = 90` (`G6`), y **`P5`** (*backpressure* de memoria) en el test de componente con `M_budget` acotado (`G7`). El reporte final respetará estrictamente esta frontera causal.

| Baseline | Nombre | Planificación servicio/entrenamiento | Precisión / Exportación | Selección de canales | Staleness & Trust-Region | Compuerta Pre-Commit + Rollback | Qué aísla |
|---|---|---|---|---|---|---|---|
| **B0** | Base congelado | Solo servicio (`4` hilos en `G5`; sin actualizaciones) | Base FP32, sin LoRA | N/A | N/A | N/A | Piso de exactitud, distribución $p_0$, y `TPOT p99` base |
| **B1** | Online ingenuo BF16-RTN | Asíncrono sin compuerta ni pines RCU estrictos | BF16 **Round-to-Nearest (RTN)** sin copia maestra FP32 persistente | Denso ($k=1.0$) | Sin corte de staleness ($S_{\max}=\infty$), sin recorte Frobenius | **Ninguna** | Paquete ingenuo; expone *weight sticking* (en `G4` $\alpha=10^{-7}$) y deriva/colapso en `t_shock` |
| **B2** | Síncrono denso FP32+SR | **Síncrono (pausa el servicio)** durante cada ventana de actualización | Maestro **FP32 + SR** insesgado (forward en copia BF16) | Denso ($k=1.0$) | $\tau=0$, recorte Frobenius $\epsilon_{\text{step}}$ | **Ninguna** | Paquete síncrono denso; expone picos de pausa en `ΔTPOT p99` y vulnerabilidad en `t_shock` |
| **B3a** | **CAWI v0.1-Minimal (Fase 1)** | **Asíncrono biproc. (`4+4` hilos) con RCU pineado por sesión** (anillo de 3 slots, **sin migración de KV**) | Maestro **FP32 + SR** insesgado bit-a-bit (signo-magnitud + forward en copia BF16) | **Fisher contrastivo top-$k$** ($k=0.25$ en $B_p$, $A_p$ densa = `58.52%` params activos), **post-AdamW** con $m, v$ y `weight_decay` congelados en inactivos | Corte duro $\tau \le S_{\max}=4$, peso $w(\tau)=(1+\tau)^{-1}$, recorte $\|\Delta\theta_{\text{eff}}\|_F \le \epsilon_{\text{step}}$ | **Pre-Commit Forward-KL** ($\widehat{D}_{\text{KL}}^{\text{canary}}(p_0\|p_{\text{cand}}) \le 0.08\text{ nats}$, $\delta_{\text{loss}}=0.05$, backoff $\eta/2$ tras 2 rechazos) + **Page-Hinkley** + anillo de rollback ($H_{\max}=8$) | Sistema integrado v0.1-minimal |

---

## 4. Puertas Congeladas de Éxito y Falsación

Las cinco puertas primarias se congelan **idénticas** a las especificadas en `cawi_1.md` antes de ver un solo dato experimental. **Regla anti-HARKing:** si cualquiera de las puertas primarias **G1–G5** falla en Parte C, el resultado se reporta textualmente como **FALLO / FALSADO**; queda prohibido relajar umbrales, cambiar la métrica o filtrar semillas/ítems post-hoc.

| Puerta | Métrica exacta | Criterio congelado (B3a) | Definición matemática y método de cálculo |
|---|---|---|---|
| **G1** | Ganancia en dominio ($\Delta\text{Acc}_{\text{dom}}$) | **$\ge +4.0\text{ pts}$** y **IC 95% bootstrap pareado $> 0$** | Media en 3 semillas sobre los $N=200$ ítems retenidos ($100$ $D_1$ GSM8K + $100$ $D_2$ MBPP): $\Delta\text{Acc}_{\text{dom}} = \frac{100}{200}\sum_{j=1}^{200} \bar{d}_j$, donde $\bar{d}_j = \frac{1}{3}\sum_{s\in\{101,202,303\}} c_{\text{B3a},s,j} - c_{\text{B0},j}$. **Unidad de remuestreo congelada (CC3.4):** bootstrap pareado con reemplazo sobre los **$N=200$ promedios por ítem $\bar{d}_j$** ($10{,}000$ remuestreos, `BOOT_SEED=20261209`, percentil `[2.5, 97.5]`; prohibido pseudorreplicar 600 filas `(semilla, ítem)`). |
| **G2** | Olvido acotado (BWT y retención general) | **$\text{BWT}_{D_1} \ge -1.5\text{ pts}$** **Y** **$\Delta\text{Acc}_{\text{gen}} \ge -1.5\text{ pts}$** | $\text{BWT}_{D_1} = \text{Acc}(D_1, t=120) - \text{Acc}(D_1, t=60)$ (olvido de Fase I tras aprender Fase II); $\Delta\text{Acc}_{\text{gen}} = \text{Acc}(\mathcal{D}_{\text{gen}}, t=120) - \text{Acc}_0(\mathcal{D}_{\text{gen}})$ sobre $N=100$ `MMLU-Pro[test]` (media de 3 semillas). |
| **G3** | Divergencia Forward-KL (único canary + log dual, CC2.2 & CC3.4) | **$\widehat{D}_{\text{KL}}^{\text{canary}}(p_0 \| p_{r_{\text{final}}}) \le 0.08\text{ nats}$** | Evaluada estrictamente sobre el **único conjunto canary congelado** $\mathcal{D}_{\text{canary}}$ (`MMLU-Pro[validation][32:48]`, `16` prompts × `96` tokens) en dirección Forward-KL de *RL's Razor* (`2509.04259`, base $p_0$ primero). Todo commit publicado de B3a debe cumplir $\le 0.08\text{ nats}$. **Log dual obligatorio:** en cada commit y checkpoint se calcula y registra también $\widehat{D}_{\text{KL}}^{\text{dom}}(p_0 \| p_r)$ sobre el lote fijo de tarea nueva $\mathcal{D}_{\text{probe}}$ (16 prompts). |
| **G4** | Tasa de *weight sticking* ($R_{\text{stick}}$, fórmula cerrada, CC3.2) | **$R_{\text{stick}}^{\text{master}} = 0\%$** **Y** cota $3\sigma$ SR cumplida | **(a) Auditoría controlada sub-half-ULP** ($\alpha=10^{-7}$, $T=500$ pasos sobre todas las $N_{\text{LoRA}}=366{,}592$ coordenadas en $w_0=\text{bf16}(0.05)=0.050048828125$, $\text{ulp}(w_0)=2^{-12}=2.4414\times 10^{-4}$): exigir $R_{\text{stick}}^{\text{RTN}} = \frac{1}{N}\sum_i \mathbf{1}[\theta_{i,500}^{\text{RTN}}=w_0] = 100.0\%$ en B1, $R_{\text{stick}}^{\text{master}} = \frac{1}{N}\sum_i \mathbf{1}[\theta_{i,500}^{\text{FP32}}=w_0] = 0.0\%$ en B3a, **y** $|\bar{\Delta}_{\text{SR},500} - 5\times 10^{-5}| \le 3\frac{\text{ulp}(w_0)}{2\sqrt{N}} = 6.05\times 10^{-7}$. **(b) Diagnóstico en stream:** registrar en cada commit la fracción de coordenadas activas con $|\Delta\theta_{\text{eff},i}| < \frac{1}{2}\text{ulp}_{\text{BF16}}(\theta_i)$ y verificar 0% pérdida de incremento en maestro FP32. |
| **G5** | Sobrecoste de latencia foreground ($\Delta\text{TPOT}_{p99}$, política única congelada, CC3.1) | **$\le +8.0\%$** vs. B0 **con solapamiento real verificado** | **Política única congelada (arquitectura biproceso OS, sin contención de GIL):** Proceso 1 (*Serving Plane*, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `nice -n 10`) idéntico en **B0** y **B3a**; Proceso 2 (*Integration Plane*, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `nice -n 15`) corre concurrentemente en **B3a** publicando slots BF16 mediante intercambio atómico de puntero RCU en `/dev/shm` (o directorio de trabajo local). Se miden `32` sesiones foreground (`B=1`, `64` tokens, espaciado entre llegadas `0.5 s`). **Condición obligatoria anti-vacuidad:** la medición `G5` es válida **si y solo si** las marcas de tiempo (`time.time_ns()`) prueban que **al menos $M \ge 4$ pasos reales de gradiente LoRA y $\ge 1$ exportación/publicación RCU** concluyeron estrictamente dentro de $[t_{\text{G5,ini}}, t_{\text{G5,fin}}]$. |
| **G6** *(diagnóstica)* | Recuperación ante shock (`t_shock = 90`) | Reporte cuantitativo obligatorio | Se registra si B3a rechaza en pre-commit o dispara rollback Page-Hinkley tras los `8` ítems envenenados deterministas de `t_shock=90`, revisiones de recuperación y diferencia post-shock de $\text{Acc}_{\text{dom}}$ / $\widehat{D}_{\text{KL}}$ frente a B1 y B2. |
| **G7** *(diagnóstica P5, CC1.2)* | Test de componente de *backpressure* con `M_budget` acotado | **PASS obligatorio** para reclamar P5 validado | Con `M_budget` artificialmente fijado a $M_{\text{base}} + M_{\text{KV,sim}} + M_{\text{LoRA,state}} + 0.5\,M_{\text{train,act}}$ (simulando picos de KV foreground), verificar mediante log de eventos que: (1) el Integrador pausa automáticamente la acumulación de gradientes (`backpressure_paused=True`) sin desalojar KV foreground, y (2) reanuda automáticamente (`backpressure_resumed=True`) cuando las sesiones foreground liberan KV. |

---

## 5. Semillas, Orden de Llegada, Splits, Ancla y Shock (Congelados)

### 5.1 Semillas Fijas
- **Semillas experimentales (3 réplicas independientes):** `SEEDS = [101, 202, 303]`. Cada semilla inicializa `random.seed(s)`, `np.random.seed(s)`, `torch.manual_seed(s)` y el generador `torch.Generator().manual_seed(s + 10000)` del redondeo estocástico BF16.
- **Semilla fija de muestreo de evaluación retenida (compartida entre todas las semillas y baselines para bootstrap pareado exacto):** `EVAL_SEED = 20260617` (fecha de origen de `QUASAR_arquitectura_v2.md`).
- **Semilla fija de bootstrap:** `BOOT_SEED = 20261209`.

### 5.2 Particiones Estrictamente Disjuntas (Cero Fuga de Datos)

| Conjunto | Fuente HF exacta | Split y selección determinista | Tamaño | Uso exclusivo |
|---|---|---|---:|---|
| **Ancla Fisher ($\mathcal{D}_{\text{anchor}}$)** | `TIGER-Lab/MMLU-Pro` | `validation` índices `[0..31]` (orden original) | `32` | Estimar Fisher diagonal $\hat{F}_{\text{anchor}}^{(0)}$ sobre pesos base $W$ una sola vez en `t=0` |
| **Canary Pre-Commit ($\mathcal{D}_{\text{canary}}$)** | `TIGER-Lab/MMLU-Pro` | `validation` índices `[32..47]` (único conjunto canary congelado, truncado/padded a `96` tokens) | `16` | Compuerta pre-commit Forward-KL (`G3`), pérdida canary y detector Page-Hinkley |
| **Sonda de Dominio ($\mathcal{D}_{\text{probe}}$, CC2.2)** | `openai/gsm8k` + `mbpp` | `gsm8k[train][64:72]` (`8` ítems) + `mbpp[validation][4:12]` (`8` ítems), disjuntos de stream y test | `16` | Log dual de Forward-KL en tarea nueva $\widehat{D}_{\text{KL}}^{\text{dom}}(p_0\|p_r)$ (fidelidad *RL's Razor*) |
| **Stream Fase I ($D_1$, Aritmética)** | `openai/gsm8k` (`main`) | `train[80:]` (`7,393` ítems), permutación determinista con `random.Random(seed)` $\to$ primeros `60` | `60` | Llegada online en `t = 0..59` |
| **Stream Fase II ($D_2$, Código Python)** | `google-research-datasets/mbpp` (`sanitized`) | `train` (`120` ítems ordenados por `task_id`), permutación determinista con `random.Random(seed)` $\to$ primeros `60` | `60` | Llegada online en `t = 60..119` |
| **Shock de corrupción (`t_shock = 90`, CC3.4)** | Determinista derivado de `gsm8k[train][60:64]` + `mbpp[validation][0:4]` | `4` GSM8K con respuesta `"The answer is wrong. " + "xyzzy "*20 + f"#### {-gold_num - 99999}"` + `4` MBPP con `"def broken_fn(*args):\n    raise RuntimeError('corrupted_shock')\n# " + "noise "*20` | `8` | Inyectado entre `t=89` y `t=90` (saltando el filtro previo de cola) de forma idéntica en B1, B2 y B3a |
| **Eval Retenida $D_1$** | `openai/gsm8k` (`main`) | `test` (`1,319` ítems), `random.Random(EVAL_SEED).sample(..., 100)` ordenado por índice | `100` | Medir $\text{Acc}(D_1)$ en `t=0` (B0), `t=60` ($R_{1,1}$) y `t=120` ($R_{2,1}$) |
| **Eval Retenida $D_2$** | `google-research-datasets/mbpp` (`sanitized`) | `test` (`257` ítems), `random.Random(EVAL_SEED).sample(..., 100)` ordenado por `task_id` | `100` | Medir $\text{Acc}(D_2)$ en `t=0` (B0) y `t=120` ($R_{2,2}$) |
| **Eval Retenida General ($\mathcal{D}_{\text{gen}}$)** | `TIGER-Lab/MMLU-Pro` | `test` (`12,032` ítems), muestreo estratificado por `category` con `EVAL_SEED` (`100` ítems) | `100` | Medir $\text{Acc}_{\text{gen}}$ en `t=0` (B0) y `t=120` para Puerta G2 |

### 5.3 Protocolo de Llegada Online, Plantillas Congeladas y Máscara SFT (CC1.3, CC3.3, CC3.4)

En cada paso $t \in \{0, \dots, 119\}$ del stream:
1. La sesión entrante $s_t$ fija su revisión `r_sess(s_t) = active_rev` (RCU en B3a) y genera la respuesta $y_{\text{pred}}$ mediante decodificación greedy (`do_sample=False`, **`max_new_tokens=192`** para $D_1$, **`max_new_tokens=160`** para $D_2$; nunca truncado a 64).
2. Se evalúa el verificador determinista $v(x_t, y_{\text{pred}}) \in \{0, 1\}$.
3. **Entrada verificada a la cola $\mathcal{Q}$ (SFT online híbrido, CC1.3):** Si $v(x_t, y_{\text{pred}}) = 1$, la trayectoria propia verificada $(x_t, y_{\text{pred}}, r_{\text{gen}}=r_{\text{sess}}(s_t), \text{src}=\text{"self"})$ entra a $\mathcal{Q}$. Si $v(x_t, y_{\text{pred}}) = 0$, el canal de retroalimentación online aporta la solución de referencia $y_t^*$ del split `train` **únicamente tras pasar el mismo verificador determinista** $v(x_t, y_t^*) = 1$, con $\text{src}=\text{"ref"}$. En `resultados_v0min.json` se reportará explícitamente la fracción de pasos `"self"` vs. `"ref"`.
4. **Cadencia de actualización y regla determinista exacta de staleness $\tau$ (CC3.4):** Micro-lote $B_{\text{micro}}=2$; cada `4` micro-pasos (`8` trayectorias, en `t = 7, 15, 23, ...`) el Integrador intenta publicar una nueva revisión `r_pub + 1` (hasta 15 commits por corrida, más el evento de `t_shock = 90`). Para inducir staleness exacta y reproducible:
   - Los ítems en posiciones $t \equiv 0, 1 \pmod 8$ (`2` ítems por ventana tras el primer commit) llevan etiqueta determinista `r_gen = max(0, r_pub - 1)` ($\tau = 1$).
   - En cada ventana de commit par ($c \in \{2, 4, 6, \dots\}$ con $r_{\text{pub}} \ge 5$), se reinyecta determinísticamente `1` trayectoria atrasada con `r_gen = r_pub - 5` ($\tau = 5 > S_{\max} = 4$) para ejercitar el corte duro de staleness de B3a (descartada en B3a; consumida en B1).
5. **Plantillas de prompt congeladas verbatim (usando `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)`, CC3.3):**
   - **GSM8K (0-shot CoT):**
     - `system`: `"You are a precise mathematical problem solver. Solve the problem step by step and end your final line with #### <number>."`
     - `user`: `"{question}"`
   - **MBPP (`sanitized`, incluye el primer `assert` para fijar firma de función y orden de argumentos sin fuga de tests restantes):**
     - `system`: `"You are an expert Python programmer. Write clean Python code in a single ```python``` block that satisfies the task and passes the unit tests."`
     - `user`: `"Task: {prompt}\nYour function must pass this example test:\n{test_list[0]}\nWrite only the Python solution."`
   - **MMLU-Pro (opción múltiple por log-verosimilitud en 1 prefill):**
     - `system`: `"Answer the multiple-choice question with only the single capital letter of the correct option."`
     - `user`: `"Question: {question}\nOptions:\n{A) opt_0 ...}\nAnswer with a single capital letter:"`
6. **Máscara de pérdida SFT y alineación *Fair Cast* (CC3.3):** En cada paso de gradiente (`B1, B2, B3a`), `labels[:len(prompt_ids)] = -100` (la entropía cruzada $\mathcal{L}_{\text{CE}}(y \mid x)$ se calcula **exclusivamente sobre los tokens de respuesta del asistente $y$**). En `B2` y `B3a`, el forward de entrenamiento se evalúa sobre la **copia servida cuantizada a BF16** (*Fair Cast* `arXiv:2610.41073`) con paso recto de gradientes hacia el maestro FP32.

---

## 6. Definición Exacta de los Verificadores Deterministas (Cero Jueces LLM)

### 6.1 Verificador $v_{\text{GSM8K}}(y_{\text{pred}}, a_{\text{gold}}) \in \{0, 1\}$
1. **Respuesta oro (`a_gold`):** Extraer la subcadena posterior al último marcador `####` en el campo `answer` de GSM8K, eliminar comas (`,`), signos `$` y espacios, y parsear con `decimal.Decimal`.
2. **Respuesta predicha (`y_pred`):**
   - Buscar el último marcador `####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)` (o `\boxed{...}`);
   - Si no existe, tomar el último número con formato `[-+]?\d[\d,]*(?:\.\d+)?` de la salida.
   - Limpiar `,` y `$`, parsear con `decimal.Decimal`. Si falla el parseo $\implies$ devolver `0`.
3. **Decisión:** Devolver `1` si y solo si `abs(pred_dec - gold_dec) <= Decimal("1e-6")`; de lo contrario `0`.

### 6.2 Verificador $v_{\text{MBPP}}(y_{\text{pred}}, \text{test\_imports}, \text{test\_list}) \in \{0, 1\}$
1. **Extracción de código:** Si `y_pred` contiene un bloque cercado ````python ... ```` (o ```` ... ````), extraer su interior; en caso contrario, tomar el texto desde la primera línea que inicie con `def ` o `import ` hasta el final o primer marcador `[DONE]`.
2. **Sandbox aislado determinista:** Escribir un script temporal en un directorio vacío `tempfile.TemporaryDirectory()` combinando:
   ```python
   # test_imports + codigo_extraido + todas las aserciones de test_list
   ```
   Ejecutar con `subprocess.run([sys.executable, "-I", script_path], cwd=tmpdir, env={}, timeout=5.0, capture_output=True)` aplicando en `preexec_fn`: `RLIMIT_CPU = 5 s`, `RLIMIT_AS = 512 MiB`, `RLIMIT_FSIZE = 1 MiB` (y bloqueo de sockets/red mediante monkey-patch de `socket.socket` en el prólogo del runner aislado).
3. **Decisión:** Devolver `1` si y solo si `returncode == 0` dentro del timeout de 5 s; cualquier excepción, error de sintaxis, `AssertionError` o timeout devuelve `0`.

### 6.3 Evaluador Determinista de Retención $\mathcal{D}_{\text{gen}}$ (`MMLU-Pro`)
- Usa la plantilla congelada de §5.3 con `apply_chat_template(..., add_generation_prompt=True)` (termina en `<|im_start|>assistant\n`).
- En un único pase *prefill* (sin muestreo), extraer los log-logits en la última posición de token para los IDs exactos verificados del tokenizador de `Qwen2.5-0.5B-Instruct` correspondientes a las letras `'A'..'J'` (`[32, 33, 34, 35, 36, 37, 38, 39, 40, 41]`, restringidos a `len(item["options"])`), y predecir $\hat{c} = \arg\max_j \log P(\text{tok}_j \mid x)$.
- Devolver `1` si y solo si $\hat{c} == \text{item["answer\_index"]}$, `0` en caso contrario.

---

## 7. Hiperparámetros Congelados de Parte C

| Parámetro | Símbolo | Valor congelado |
|---|---|---|
| Bloques adaptados (últimos $K$) | $K$, $\mathcal{L}_{\text{adapt}}$ | $K=2$, capas `[22, 23]` (7 proyecciones lineales/bloque) |
| Rango y escala LoRA | $r$, $\alpha_{\text{LoRA}}$ | $r=8$, $\alpha_{\text{LoRA}}=16$ (`366,592` params) |
| Optimizador (B2, B3a) | AdamW FP32 (máscara post-AdamW en B3a, CC2.1) | `lr = 1.5e-4`, `betas=(0.9, 0.999)`, `weight_decay=0.01` ($m, v$ y `weight_decay` congelados donde $M_i^{(t)}=0$) |
| Optimizador (B1) | AdamW con writeback BF16-RTN | `lr = 1.5e-4` en stream (+ auditoría de sticking a `1e-7`) |
| Micro-lote y longitud máxima | $B_{\text{micro}}$, $L_{\max}$ | $B_{\text{micro}}=2$, $L_{\max}=320$ tokens (`labels[:len(prompt)]=-100`) |
| Recorte de paso efectivo Frobenius | $\epsilon_{\text{step}}$ | `5e-3` (sobre $\Delta\theta_{\text{raw}} = M^{(t)} \odot \Delta\theta_{\text{adam}}$) |
| Cota de norma total de adaptador | $\epsilon_{\text{total}}$ | `0.50` |
| Máscara Fisher contrastiva (B3a) | $k$, $\lambda_F$, cadencia $C_{\text{mask}}$ | $k=0.25$ en filas de $B_p$ + $A_p$ densa (`214,528 / 366,592 = 58.52%` activos), $\lambda_F=10^{-6}$, recalcular cada `4` pasos |
| Corte duro de staleness y decaimiento (B3a) | $S_{\max}$, $\gamma$ | $S_{\max}=4$, $\gamma=1.0$ |
| Umbral compuerta Forward-KL (B3a, CC2.2 & CC2.4) | $\tau_{\text{KL}}$, $\delta_{\text{loss}}$, $K_{\text{rej}}$, $\eta_{\min}$ | $\tau_{\text{KL}}=0.08\text{ nats}$, **$\delta_{\text{loss}}=0.05\text{ nats}$** (unificado con `CAWI_v0.md` §3.6), backoff $\eta \leftarrow \max(0.5\eta, 10^{-5})$ tras $K_{\text{rej}}=2$ rechazos consecutivos |
| Detector Page-Hinkley (B3a) | $\delta_{\text{PH}}$, $\lambda_{\text{PH}}$, $\omega_H$ | $\delta_{\text{PH}}=0.005$, $\lambda_{\text{PH}}=0.04$, $\omega_H=0.25$ |
| Anillo de historial RCU / Rollback | $Q$, $H_{\max}$, enfriamiento $C_{\text{cool}}$ | $Q=3$ slots BF16, $H_{\max}=8$ snapshots, $\eta \leftarrow 0.5\eta$ durante $C_{\text{cool}}=2$ ventanas |
| Presupuesto de CPU y prioridad | hilos, `nice` | `nice -n 10` (≤8 hilos totales; en `G5`: `4` hilos foreground `nice 10` + `4` hilos background `nice 15` en dos procesos OS separados) |

---

## 8. Esquema de Entregables de Parte C y Freno Duro

Una vez que Carbon audite `CAWI_v0.md` y este `PREREGISTRO_v0min.md` y AETHER envíe explícitamente **«adelante»**, Parte C producirá en `/mnt/datos/cerebros/neon/entregas/cawi_1/`:
1. `resultados_v0min.json`: resultados crudos por semilla (`101, 202, 303`) y baseline (`B0, B1, B2, B3a`), matrices de exactitud ítem-por-ítem (para reproducibilidad exacta del bootstrap pareado sobre $N=200$ promedios $\bar{d}_j$), trayectorias de Forward-KL dual ($\mathcal{D}_{\text{canary}}$ y $\mathcal{D}_{\text{probe}}$), fracción de pasos `"self"` vs. `"ref"`, registros de `t_shock` / rollbacks (`G6`), tasas `R_stick` (`G4`), percentiles `TPOT p50/p95/p99` con marcas de tiempo solapadas (`G5`), log de *backpressure* con `M_budget` acotado (`G7`), uso de RAM/disco y hash de código/splits.
2. `REPORTE_v0min.md`: análisis honesto comenzando con `## Lo que NO verifiqué`, tabla de paso/fallo explícito de puertas G1–G5 + diagnósticos G6–G7, intervalos de confianza y veredicto final sin reinterpretación post-hoc.
3. Código reproducible autocontenido bajo `/mnt/datos/cerebros/neon/trabajo/cawi_v0min/` (con SHA-256 documentado en `resultados_v0min.json`).

**FRENO DURO:** Ningún script de entrenamiento ni de evaluación sobre splits retenidos se ejecutará antes de recibir autorización explícita «adelante» de AETHER en el hilo `neon_cawi_1`.
