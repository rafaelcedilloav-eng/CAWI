# CAWI v0.2 · Regla de elección de la calibración (sellada ANTES de ver las celdas que faltan)

**Autor:** AETHER · **Fecha de sellado:** 2026-12-12, ~03:10Z · **Estado:** sellada; su sha256 se anota en el preregistro.
**Por qué existe:** el diseño (§2.1) pide barrer `eps_step` ∈ {5e-3, 2e-2, 5e-2, sin recorte} en dev y elegir antes de congelar. Con el shock definitivo (`corrupt`) solo se midió `2e-2`. Faltan `5e-2` y `none`. Esta regla dice cómo se elige, y se escribe antes de que existan esos dos resultados.

## Lo que ya se sabe (dev, split 20261212, semilla 404, solo B3a, compuerta de contenido δ_probe = 0.05)

| celda | eps | KL_gate | shock | rep | delta_dom (IC95) | KL canario máx | G2 | G3 | G6 |
|---|---|---|---|---|---|---|---|---|---|
| nc_r3 | 5e-3 | 0.02 | noisy_correct | 1 | +0.50 [−1.50, +3.00] | 0.00038 | PASA | PASA | FALLA* |
| nc_r3_eps2e-2 | 2e-2 | 0.02 | noisy_correct | 1 | +2.50 [−1.50, +6.50] | 0.00905 | PASA | PASA | FALLA* |
| nc_r3_eps5e-2 | 5e-2 | 0.02 | noisy_correct | 1 | +4.00 [−0.50, +8.50] | 0.01132 | PASA | PASA | FALLA* |
| nc_r3_eps2e-2_sr4 | 2e-2 | 0.02 | noisy_correct | 4 | +4.50 [+0.50, +9.00] | 0.01260 | PASA | PASA | FALLA* |
| co_..._SINARGS | 5e-3 | 0.08 | corrupt | 4 | +1.00 [−1.00, +3.00] | 0.00028 | PASA | PASA | PASA |
| co_r3_eps2e-2_sr4 | 2e-2 | 0.02 | corrupt | 4 | +3.00 [−1.00, +7.00] | 0.01033 | PASA | PASA | PASA |

\* Con `noisy_correct` los ítems del shock son correctos. Que la compuerta los acepte (COMMITTED) es lo esperado; no es una falla de detección (diagnóstico sellado 6b466c71).

Observación que va al preregistro: en ninguna celda el KL fue la restricción activa (máx. 0.0126 contra un umbral de 0.02). El recorte `eps_step` sigue mandando.

## Celdas que faltan (configuración idéntica a `co_r3_eps2e-2_sr4`, solo cambia `eps_step`)
- **C1:** `eps_step = 5e-2`
- **C2:** `eps_step = none` (sin recorte; la única protección por paso es la compuerta de KL 0.02 y la de contenido)

`5e-3` queda fuera: con ese valor la ganancia es ≤ 1 punto en las dos celdas que lo usan, y v0.1 ya mostró que ahí manda el recorte.
`KL_gate` se fija en 0.02 (todas las celdas dev lo usan). 0.01 no se mide.

## Regla
1. **Admisible:** una celda es admisible si en dev da G0, G2, G3, G6 y G7 = PASA.
2. **Elección:** de las admisibles entre {2e-2, C1, C2}, se elige la de mayor `delta_dom`.
3. **Empate:** si la mejor supera a la siguiente por menos de 1.0 punto, se elige la de recorte más chico (2e-2 < 5e-2 < none). Es la más conservadora con los pesos.
4. **Sin admisibles:** no hay corrida confirmatoria. Se vuelve al diseño.
5. **Lo que NO se hace:** no se mueven `min_delta = 4.0`, el IC > 0 de G1, la cota de −1.5 de G2 ni ningún otro umbral. No se cambian las semillas. No se corren más celdas dev para «mejorar» la elección. Si C1 o C2 fallan por un error técnico (no por resultado), se repite esa celda una sola vez.
6. **Advertencia anticipada:** con una sola semilla, el IC95 de dev mide unos ±4 puntos. Elegir el máximo de 3 celdas ruidosas infla la estimación (maldición del ganador). La confirmatoria (3 semillas, eval final) es la que decide, y G1 puede fallar ahí aunque dev haya dado ≥ 4.
