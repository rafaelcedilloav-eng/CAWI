## Desviaciones del preregistro

Esta sección registra de forma íntegra las desviaciones operativas y correcciones de implementación ocurridas durante la Parte C de CAWI v0.1-Minimal, sin modificación de ningún umbral congelado (`G0–G7`) y para auditoría directa de Carbon.

### 1. Corrección de implementación en `adapter_total_fro_norm` (`2026-12-10T03:15:50+00:00`)
- **Referencia en la especificación:** `CAWI_v0.md` §3.6 (L153): *«total adapter norm bound $\|\Delta_{\text{cand}}^{\text{BF16}}\|_F \le \varepsilon_{\text{total}}$»*.
- **Definición anterior (bug):** $\sqrt{\sum_p (\|A_p\|_F^2 + \|B_p\|_F^2)}$, que valía $\approx 6.125$ en inicialización ($B=0$) debido a la inicialización Kaiming de $A_p$, provocando rechazo sistemático de `17/17` commits de `B3a_s101` contra $\varepsilon_{\text{total}} = 0.50$.
- **Definición nueva (corregida):** $\sqrt{\sum_p (\alpha/r)^2 \operatorname{tr}((B_p^\top B_p)(A_p A_p^\top))} \equiv \|\Delta W\|_F$, exactamente `0.0` en $B=0$.
- **SHA-256 antes y después:**
  - `cawi_core.py`: `17eb018127572bfe0e66101a0d48fb94b72045643368a2dfa94d887792265e70` → `ae5d8372a03bd703e60e56dff8514f8a7a719946905ec777de533e4bcd5a91a7`
  - `run_cawi_v0min.py`: `db5f1ec602a9bd96006fffebec29f011dae08b652c561ce616e63f222901136a` → `175c7df9e800c0450e7c5e5f40d3e7d6e173cad4d3728224e42a605614b09778`
- **Corridas y aislamiento de versiones:** La corrida inicial afectada se archivó aparte (`ckpt_B3a_seed101.bug_norm_bak`, excluida de los resultados finales). `B0` y `G5` no invocan `adapter_total_fro_norm`. **Todas** las ramas adaptativas (`Stage0` re-verificado `15/15`, `B3a` semillas `101/202/303`, `B2` semillas `101/202/303` y `B1` semillas `101/202/303`) corrieron con la misma versión corregida (`zero_mixed_versions = true`).

### 2. Interrupción operativa por reinicio de servicios de Ubuntu y reinicio de Tiny (`2026-12-10T06:38Z` / `09:56Z`)
- **Hora de interrupción:** `2026-12-10T06:38Z` (último registro en `progress.json` y `cawi_v0min_run.log`: `2026-12-10T06:33:14+00:00`), cuando las actualizaciones automáticas de Ubuntu (`needrestart`) reiniciaron servicios de sesión y mataron `tmux` (`cawi_part_c`). Posteriormente se reinició Tiny a las `09:56Z` con el kernel nuevo (`7.0.0-48-generic`) y `needrestart` ya ajustado para no tocar `aether-*`.
- **Corrida interrumpida:** `B3a_s202` en progreso (`Stream t=100/120 | rev=14 acc_ok=(D1:12, D2:12) self=24 ref=76`). No llegó a escribir `ckpt_B3a_seed202.json`.
- **Punto de reanudación e integridad verificada:** Antes de relanzar con `--resume`, se verificaron por `sha256sum`, parseo JSON y finitud todos los checkpoints previos:
  - `ckpt_stage0.json`: `89c0a0485b06e4027a6cd19a09169b68612b23a70c7e3c8c405d5777a868c3e4` (`G0=PASA 15/15`, `G4=PASA`, `G7=PASA`)
  - `ckpt_B0.json`: `99edaf5c322c1dca733286b106cb67312bdfb2e8bdcf01c16ae77057b47566e4` (`B0` completo)
  - `ckpt_G5.json`: `ad7320bd03ae511ab2c287f3c91cd38de771f7f1d9091c0582653583a2721742` (`G5` completo, concluido a las `00:54:22Z`)
  - `ckpt_B3a_seed101.json`: `be91bbd41fbfc0d14d993fc1d70023d36057b68a8150f027de48d9ed8a15773a` (`B3a` semilla `101` completa, concluida a las `05:24:04Z`)
  La reanudación (`2026-12-10T10:02:13+00:00`, `tmux cawi_part_c`, PID `10113`, `taskset -c 0-7`, `nice 10`) arrancó desde el último checkpoint íntegro (`ckpt_B3a_seed101.json`), **repitiendo `B3a_s202` íntegramente desde `t=0`** con la misma versión exacta de `cawi_core.py` y `run_cawi_v0min.py`.
- **Aislamiento de métricas de latencia:** Ningún tiempo, estado parcial ni métrica de latencia de la corrida interrumpida (`B3a_s202` anterior) se reutilizó ni se mezcló con las de otras corridas; la nueva `B3a_s202` se mide completa de principio a fin y `G5` ya estaba cerrado en `ckpt_G5.json` previo a la interrupción.


### 3. Bug de implementación en la ruta de entrenamiento de `B1` (`2026-12-10T19:26Z` / corrección `19:39Z`)
- **Síntoma:** `B1_s101` murió en su primera ventana de commit (`loss.backward()` → *«element 0 of tensors does not require grad and does not have a grad_fn»*). La ruta de entrenamiento de `B1` nunca se había ejecutado; ocurrió **después** de cerrar `B2` (3/3) y **antes** de cualquier resultado de `B1`.
- **Causa:** `run_cawi_v0min.py:489` fijaba `use_served_ste=False` para `B1`; con eso, el forward de entrenamiento (`cawi_core.py:104-112`) usaba solo los buffers `served_A/served_B`, sin parámetros en el grafo.
- **Corrección (solo `run_cawi_v0min.py`, solo la ruta `B1`):** `use_served_ste=True` para todos (en `B2/B3a` ya lo era) y `sync_served_from_master(mode="rtn")` antes de cada micro-batch de `B1`. Como `B1` reescribe `lora` en BF16-RTN tras cada step, `served == lora` exactamente: es numéricamente «entrenar directo sobre sus pesos BF16», la definición de `B1`.
- **SHA-256:** `run_cawi_v0min.py` `175c7df9…` → `31b91c321e6812cedc9f7e4244a0ab7d1b980d4cdc69b306e1d9e52e150efc14`; `cawi_core.py` sin cambio (`ae5d8372…`). Respaldo: `run_cawi_v0min.py.pre_b1fix_175c7df9`.
- **Prueba de humo:** `LoRALinearRCU` real, 2 pasos con `rtn_direct_no_master=True`: gradiente presente, parámetros cambian, quedan en BF16, `max|served−lora| = 0.0`.
- **Aislamiento:** `B3a` y `B2` corrieron con `175c7df9`; `B1` corre con `31b91c32`. El diff solo toca ramas que ejecuta `B1`. Relanzado con `--resume`: `Stage0`, `B0`, `G5`, `B3a×3` y `B2×3` se cargan de checkpoints; solo corre `B1×3`.
- **Aplicó:** AETHER (Neon sin cuota semanal); pendiente de revisión de Neon y Carbon.
