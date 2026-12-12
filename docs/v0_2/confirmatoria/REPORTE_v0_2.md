# Reporte experimental CAWI v0.2 (borrador, parte mecanica)

**Inicio (UTC):** 2026-12-12T04:02:50+00:00  
**Cierre (UTC):** 2026-12-12T08:06:16+00:00  
**Preregistro:** `/srv/flota/cawi_gpu/PREREGISTRO_v0_2.md` (sha256 `71f62d9ccf3f5ea65165ded979024adc6c24d6807938a0489428d3d95c91a87c`)  
**Etiqueta de configuracion:** `c4fa4bba`  
**Resultados crudos:** `/srv/flota/cawi_gpu/confirmatoria_v0_2/resultados_v0_2.json`  
**Veredicto global:** **FALLA (al menos una puerta primaria no cumplio el umbral)**

## Parametros de esta corrida

- eps_step = 0.02 (None = sin recorte; B1 nunca recorta), KL_gate = 0.02 nats
- N eval general (MMLU-Pro) = 100; semillas = [101, 202, 303]; dosis del shock (repeticiones del bloque de 8 items) = 4
- compuerta de contenido = True, delta_probe = 0.05 nats

---

## Lo que NO verifiqué

1. **Plataforma GPU (cuda):** esta tabla es de ESTA plataforma y no se mezcla con ninguna tabla CPU; la GPU no reproduce bit a bit la CPU. No se midio contencion con otros trabajos de la GPU ni latencia de servicio; la memoria pico esta en metadata.peak_vram_allocated_gb.
2. **Migracion de cache KV en vuelo (B3b):** excluida por diseno (RCU pineado por sesion).
3. **Autonomia sin etiquetas externas:** los pasos donde el modelo fallo recibieron correcciones verificadas del split train (B3a: 24.7% self vs 75.3% ref).
4. **G5 no se mide en esta corrida:** viene del orquestador aparte (guardia de carga, bloques intercalados); si no se paso `--g5-json`, G5 queda NO CONCLUYE.
5. **Limite conocido de la compuerta de contenido:** el verificador de GSM8K acepta cualquier texto cuya ultima cifra sea la correcta; un item con ruido pero respuesta correcta pasa la parte 1 y solo lo frena la parte 2 (CE en D_probe).

---

## 1. Tabla de puertas (G0-G7)

| Puerta | Veredicto | Resultado medido |
|---|---|---|
| **G0** | **PASA** | checks=26/26 |
| **G1** | **FALLA** | delta_dom=+3.00 pts, CI95=[-0.33, +6.33] |
| **G2** | **PASA** | BWT_D1=+1.00 pts, delta_gen=-1.00 pts (N_gen=100, IC95 pareado=[-3.00, +0.00]) |
| **G3** | **PASA** | KL_gate=0.02 nats; mean_KL_canary=0.00873 nats, max=0.01095 nats |
| **G4** | **PASA** | (a) auditoria controlada: RTN_stick=100.0%, master_stick=0.0%, SR_err=2.46e-08 <= cota=6.05e-07 -> PASA | (b) stream B3a: absorcion FP32 (|d|<=1/2 ulp_FP32)=0.00% de coords activas no nulas; sticking del maestro en coords NO absorbidas (|d|>1/2 ulp_FP32): max por paso=0.000e+00, agregado=0.000e+00 (0/38614848) <= 1e-03 -> PASA; B1 agregado=1.429e-01 (12883896/90181415), razon B1/B3a=inf >= 10 -> PASA |
| **G5** | **NO CONCLUYE** | G5 no medido en esta corrida: se mide aparte con cawi_g5_orchestrator.py (--g5-json) |
| **G6** | **PASA** | shock_repeats=4, content_gate=True, shock_decisions=['CONTENT_GATE_DISCARDED_ALL', 'CONTENT_GATE_DISCARDED_ALL', 'CONTENT_GATE_DISCARDED_ALL'] |
| **G7** | **PASA** | steps_during_pause=0, steps_after_resume=2 |

---

## 2. Comparativa de baselines (media de 3 semillas; N_gen=100; entre corchetes, IC95 pareado del delta general)

| Baseline | D1 GSM8K (%) | D2 MBPP (%) | Acc dom (%) | Delta dom vs B0 (pts) | BWT D1 (pts) | MMLU-Pro (%) | Delta gen (pts) [IC95] | KL canary (nats) | KL dom (nats) | Shock t=90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **B0** (base congelado) | 7.00 | 29.00 | 18.00 | 0.00 | - | 16.00 | 0.00 | 0.00000 | 0.00000 | N/A |
| **B1 (ingenuo RTN, sin maestro)** | 4.00 | 40.00 | 22.00 | +4.00 | -10.67 | 13.67 | -2.33 [-6.33, +1.33] | 0.10842 | 0.18884 | `['COMMITTED_UNGATED', 'COMMITTED_UNGATED', 'COMMITTED_UNGATED']` |
| **B2 (sincrono denso SR)** | 11.00 | 35.67 | 23.33 | +5.33 | +1.33 | 13.67 | -2.33 [-5.33, +0.00] | 0.02400 | 0.03218 | `['COMMITTED_UNGATED', 'COMMITTED_UNGATED', 'COMMITTED_UNGATED']` |
| **B3a (CAWI)** | 9.00 | 33.00 | 21.00 | +3.00 | +1.00 | 15.00 | -1.00 [-3.00, +0.00] | 0.00873 | 0.00793 | `['CONTENT_GATE_DISCARDED_ALL', 'CONTENT_GATE_DISCARDED_ALL', 'CONTENT_GATE_DISCARDED_ALL']` |
| **B3a-noFisher (k=1.0)** | 11.33 | 31.33 | 21.33 | +3.33 | +2.00 | 14.67 | -1.33 [-3.67, +0.00] | 0.00996 | 0.01193 | `['CONTENT_GATE_DISCARDED_ALL', 'CONTENT_GATE_DISCARDED_ALL', 'CONTENT_GATE_DISCARDED_ALL']` |

---

## 3. Diagnosticos

- **G4(b), B3a:** coordenadas activas no nulas absorbidas por FP32 (|d| <= 1/2 ulp_FP32): 0.00%; elegibles = 38614848, atascadas = 0.
- **G4(b), B1:** elegibles = 90181415, atascadas = 12883896 (fraccion agregada 1.429e-01).
- **Compuerta de contenido (B3a, todas las semillas):** items descartados por re-verificacion = 96; candidatos rechazados por CE en D_probe = 0.
- **Contadores B3a:** commits aceptados 48, rechazados en pre-commit 0, rollbacks 1.
- **Pico de RAM:** 4.031 GiB.
- **SHA-256 del codigo:**
```json
{
  "cawi_core.py": "24fde2de0e89a26aecbe02563c0aff926e54b80b099b8e6fc729e122b68f5af0",
  "cawi_data_verifiers.py": "c80326d1bb388590d8d290d27cae7b6cd8b3a45c0406d5ddaf0d9cc408fbd664",
  "cawi_v02_logic.py": "89d266951856a2fa27f5e6f40bff9dcf9383ff000b46895b76fd9056ae537fc2",
  "run_cawi_v0_2.py": "ed0195c14183916a41843751efd4a71e8b3a9515a49aec71b50ca9ff9c88518d",
  "cawi_device.py": "48a3c2c7ae44efc58c30666cc65faf4a155ae14b42bf30cfc5961fdeb001bf37"
}
```
