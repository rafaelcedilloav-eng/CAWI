# QUASAR — Arquitectura v2.0
## El Orquestador Autónomo

> *Documento de arquitectura técnica completa*
> *Versión: 2.1 — 17 de junio 2026*
> *Añadido: Cerebro Individual por agente | Entrenamiento Orquestador en CPU | AMI Strategy*

---

## 1. FILOSOFÍA DE DISEÑO

**QUASAR no es el que hace. Es el que sabe qué se necesita, quién lo hace, y en qué orden.**

El orquestador está entrenado en un único dominio de máxima dificultad: **coordinación de inteligencia distribuida**. Análisis, visión, creatividad estratégica, coherencia de objetivos, liderazgo, planificación de dependencias. Nunca operacional. Todo lo operativo depende de él y de su directriz, pero él no ejecuta ninguna parte de lo operativo.

### Lo que QUASAR hace:
- Fase Discovery: preguntas bloqueantes antes de planificar
- Construir el plan como DAG (grafo de dependencias)
- Despachar especialistas en el orden correcto con el contexto exacto
- Monitorear estados y detectar bloqueos
- Evaluar coherencia entre módulos (sin entrar en cada uno)
- Assembly final

### Lo que QUASAR NO hace nunca:
- Escribir código
- Generar assets 3D
- Hacer web design
- Ejecutar queries a bases de datos
- Ninguna operación de nivel de implementación

---

## 2. JERARQUÍA DEL SISTEMA

```
NIVEL 0 — QUASAR (Orquestador)
  │
  │  solo habla con Especialistas Maestros
  │  nunca con sub-agentes directamente
  │
  ├── NIVEL 1 — Especialistas Maestros
  │     Coder (JAX 488M — hiperespecializado en código)
  │     3D Model (ABO-SDF — generación y modelado)
  │     [futuros: Analista, Web Designer, DataEngineer, ...]
  │
  │     Reciben plan + contexto de QUASAR
  │     Deciden si necesitan sub-agentes
  │     Los despliegan y orquestan ellos mismos
  │
  └── NIVEL 2 — Sub-agentes
        Lanzados por Especialistas
        Invisibles para QUASAR
        Contexto mínimo: solo su bloque de tarea
```

Los sub-agentes reportan al Especialista. Los Especialistas reportan a QUASAR. QUASAR reporta al usuario.

---

## 3. SISTEMA DE IDs JERÁRQUICO

Cada plan tiene un ID raíz. Cada especialista recibe un ID de tarea. Los sub-agentes reciben sub-IDs.

```
Plan P1

P1.3D      → Tarea del Especialista 3D
P1.Design  → Tarea del Especialista Web Designer
P1.Code    → Tarea del Especialista Coder

P1.Code.1  → Sub-agente 1 del Coder (módulo auth)
P1.Code.2  → Sub-agente 2 del Coder (API routes)
P1.Code.3  → Sub-agente 3 del Coder (DB connection)
```

Cada ID viaja con su bloque de contexto. Nada más. Los agentes no reciben el plan completo.

### Payload por nivel:

```json
// QUASAR → Especialista
{
  "task_id": "P1.Code",
  "plan_block": "Implementar backend: auth, API routes, DB connection.",
  "inputs": { "design_spec": "P1.Design.output_id" },
  "expected_output": "codebase_id + test_results",
  "dependencies_completed": ["P1.3D", "P1.Design"],
  "deadline_signal": "entrega_total_P1"
}

// Especialista → Sub-agente
{
  "task_id": "P1.Code.1",
  "instructions": "Implementar módulo de autenticación JWT. Inputs: user schema v2.",
  "expected_output": "auth_module.py + tests",
  "context_ids": ["P1.Design.layout_id"]
}
```

---

## 4. EL PROCESO COMPLETO — DE SOLICITUD A ENTREGA

### Fase 0 — Discovery
QUASAR hace las preguntas bloqueantes. No las bonitas. Las que si no se responden el plan colapsa a mitad.

Ejemplo para un sitio web:
- ¿Existe base de datos? ¿Qué esquema?
- ¿Cuántas páginas y qué funciones debe tener cada una?
- ¿Hay assets existentes (logos, paleta, brand)?
- ¿Se necesita autenticación de usuario?
- ¿Backend propio o API externa?

Sin estas respuestas, QUASAR no genera plan.

### Fase 1 — Plan como DAG
No lista de tareas. Grafo de dependencias con orden de ejecución.

```
Ejemplo: Sitio web completo

P1.3D ──────────────────────────────────────────┐
(genera assets, bocetos, loops, efectos)        ↓
                                          P1.Design
                                          (diseña UI con assets 3D) ──────┐
                                                                          ↓
                                                                      P1.Code
                                                                      (codifica con
                                                                       diseño visible)
```

Nadie corre hasta que su prerequisito esté completado y entregado. No hay paralelismo falso que rompa la cadena.

### Fase 2 — Despacho secuencial/paralelo según DAG
QUASAR determina qué puede correr en paralelo (sin dependencias entre sí) y qué debe ser secuencial.

### Fase 3 — Monitoreo de estados
QUASAR mantiene su tabla de IDs activa:
```
P1.3D      → COMPLETED ✓   output: assets_bucket_id
P1.Design  → IN_PROGRESS   started: 14:32
P1.Code    → PENDING       waiting: P1.Design
```

Si un especialista no reporta en tiempo estimado → QUASAR interviene.

### Fase 4 — Assembly final
QUASAR recibe los outputs de todos los especialistas y verifica coherencia entre módulos. No abre el contenido. Verifica que encajen según el plan que él mismo diseñó.

---

## 5. EL CEREBRO VECTORIZADO

```
CEREBRO (FAISS + PostgreSQL + sentence-transformers + FastAPI)
│
├── PERMANENTE/
│   │
│   ├── identity/
│   │     quién es QUASAR, valores, límites de rol
│   │
│   ├── knowledge/
│   │     hechos, dominios, conceptos acumulados
│   │
│   ├── skills/
│   │   ├── external/       → código ejecutable (nivel 0)
│   │   ├── adapters/       → LoRA adapter generado (nivel 1)
│   │   └── internalized/   → ya en pesos base, solo log histórico (nivel 2)
│   │
│   ├── tools/
│   │     APIs, conexiones, credenciales, capacidades
│   │
│   └── specialists/
│         directorio de modelos especializados disponibles
│         para cada uno: cuándo invocarlo, qué inputs espera, qué outputs devuelve
│         ├── coder/     → JAX 488M Coder
│         ├── 3d_model/  → ABO-SDF Generator
│         └── [futuro]/
│
├── APRENDIZAJE/
│   ├── queue/       → micro-gradientes pendientes de integración
│   ├── recent/      → últimas N inyecciones (para rollback si hay degradación)
│   └── curriculum/  → qué aprender próximamente, gaps detectados
│
└── CONTEXTO/   ← TEMPORAL — existe solo durante ejecución de tarea
    ├── plan/           → DAG activo con IDs y estados
    ├── agent_states/   → tabla de estados por especialista activo
    ├── working_memory/ → outputs intermedios por ID de nodo
    └── [vacía al terminar]
        El producto final de la tarea pasa a knowledge/
        El contexto queda limpio para la siguiente ejecución
```

### Acceso al cerebro: ID-based, no semántico en ejecución

Durante la planificación: QUASAR busca semánticamente qué especialistas o skills existen.
Durante la ejecución: `get_node(ID)` directo. Sin búsqueda. Sin razonamiento sobre qué recuperar. El plan ya tiene los IDs resueltos.

---

## 6. CEREBRO INDIVIDUAL POR AGENTE

El Cerebro Central es la memoria del **sistema** — compartida. Pero cada agente tiene además su propio cerebro: memoria **personal** que ningún otro agente lee.

```
CEREBRO CENTRAL (compartido por todo el sistema)
  skills/, tools/, specialists/, knowledge/ → todos lo leen

─────────────────────────────────────────────────────

CEREBRO INDIVIDUAL — Orquestador
  ├── calibration/
  │     "Coder: 90% éxito en Python, 60% en Go → ajustar estimaciones de tiempo"
  │     "DAG web: 3D→Design→Code siempre, nunca en paralelo — aprendido en P7"
  │     "Cuando tarea tiene características X → necesito 3 especialistas, no 2"
  ├── patterns/
  │     DAGs que funcionaron por tipo de proyecto
  │     Preguntas de discovery que salvaron planes anteriores
  │     Assemblies que fallaron y por qué
  └── decisions_log/
        Historial de sus propias decisiones + outcome real
        Base para el entrenamiento pedagógico continuo

CEREBRO INDIVIDUAL — Especialista Coder
  ├── error_patterns/
  │     "Este tipo de error en Rust → siempre este fix"
  │     "Cuando el sub-agente Code.N falla con este mensaje → escalarlo, no reintentar"
  ├── calibration/
  │     "Mis estimaciones de tiempo son 2.3x la realidad → multiplicar por 2.3"
  │     "En módulos de auth mi tasa de fallo es 40% → pedir más contexto antes"
  └── sub_agent_performance/
        Qué sub-agentes rindieron bien en qué tipo de tarea
        Patrones de cuántos sub-agentes necesita por tipo de problema

CEREBRO INDIVIDUAL — Especialista 3D
  ├── style_calibration/
  │     "Bocetos de e-commerce: paleta neutra funciona mejor que colores fuertes"
  │     "Loops de 2-3s son los más usados → priorizar esa duración"
  └── quality_patterns/
        Qué combinaciones de parámetros SDF producen mejores resultados
```

Implementación: namespace separado en PostgreSQL por agente_id. FAISS con colección por agente. El cerebro central es `agent_id = "system"`. Cada agente tiene `agent_id = "orchestrator"`, `"coder"`, `"3d_model"`, etc.

---

## 7. CICLO DE INTERNALIZACIÓN DE SKILLS

Las skills no llegan y se quedan como código externo para siempre. Tienen un ciclo de vida.

```
NIVEL 0 — External (código)
  La skill entra al cerebro como código ejecutable
  QUASAR la llama como función
  El especialista la usa como herramienta

NIVEL 1 — Adapter (semi-internalizada)
  Después de N ejecuciones exitosas + calidad verificada
  Meta-Generation LoRA genera un adapter específico
  La skill responde más rápido (parte del adapter, no solo código)
  El adapter vive en skills/adapters/

NIVEL 2 — Weights (conocimiento nato)
  El CAWI pipeline inyecta gradualmente el adapter en los pesos base
  La skill queda como conocimiento nato
  El modelo ya no necesita llamarla — la sabe
  El adapter se archiva en S3 (log histórico)
```

Esto aplica a todos los agentes del sistema: el orquestador y los especialistas.

---

## 7. EL HOGAR DEL MODELO — S3 + Instancia

El modelo **corre** en RAM de su instancia. Su **hogar** es S3.

```
S3 (repositorio permanente)
  ├── weights/
  │   ├── quasar_orchestrator_current.safetensors
  │   ├── quasar_orchestrator_v1.9.safetensors  ← snapshot anterior
  │   └── specialists/
  │       ├── coder_488M_current.safetensors
  │       └── abo_3d_sdf_current.safetensors
  └── adapters/
      ├── skill_discovery_questions.lora
      ├── skill_dag_planning.lora
      └── [skills internalizadas archivadas]
```

**Al boot**: instancia descarga pesos desde S3 → carga en RAM
**Cada N inyecciones exitosas**: sync delta a S3 (solo el diff, no todo el modelo)
**Rollback**: cargar snapshot anterior desde S3

S3 versioning nativo = historial completo de la evolución del modelo.

---

## 8. INFRAESTRUCTURA — 4 INSTANCIAS

```
INSTANCIA A — Orquestador × 2 máquinas
  QUASAR corre aquí en RAM
  Maneja inferencia + orquestación
  2 máquinas: activo-activo para múltiples conversaciones paralelas
              o activo-pasivo para failover

INSTANCIA B — CPU Pool (CAWI) × 2 máquinas
  El pipeline de mejora continua completo:
    SLIDE (LSH) → GaLore → Meta-Generation LoRA → T-SAR → inyección → benchmark
  Multi-core, múltiples workers
  2 máquinas = doble throughput de micro-gradientes
  Si una procesa al Orquestador, la otra procesa al Coder simultáneamente

INSTANCIA C — Cerebro × 1 máquina (siempre activa)
  FastAPI + FAISS + PostgreSQL
  La instancia más crítica del sistema

INSTANCIA D — Despliegue de Especialistas (elástica)
  Vacía cuando no hay tarea activa
  Se levanta con el especialista correcto según la tarea
  Termina la tarea → se vacía → lista para el siguiente
  Los especialistas corren aquí temporalmente
  Es la instancia donde los sub-agentes también pueden desplegarse
```

---

## 9. CAWI — CONTINUOUS ASYNCHRONOUS WEIGHT INTEGRATION

El pipeline de mejora en tiempo real. Los modelos mejoran mientras trabajan, no solo de noche.

### El stack técnico:

```
MODELO: Jamba (Mamba O(N) + Transformer híbrido) o RWKV v6
Pesos:  BitNet b1.58 — {-1, 0, 1} — multiplicaciones → solo sumas
Dinámica: Mixture of Depths — capas variables por token
           (tokens fáciles: 4 capas, tokens difíciles: 32 capas)

          ↓ stream de activaciones

CAWI PIPELINE (Instancia B, corriendo siempre):

  Workers 1-2: Monitor + SLIDE (LSH)
    → observan outputs del modelo
    → identifican neuronas relevantes en O(log N)
    → no calculan el gradiente completo — solo donde importa

  Workers 3-4: GaLore
    → proyecta gradiente a subespacio de bajo rango
    → microscópico en memoria y compute
    → habilitador del full fine-tuning en CPU

  Workers 5-6: Meta-Generation LoRA (sin backpropagation)
    → combina adapters existentes → micro-adapter nuevo
    → cero costo de backprop en el loop crítico

  Worker 7: T-SAR + IPEX + BF16
    → inyección optimizada para pesos ternarios BitNet
    → W += α × ∆W  (α ~ 1e-7)
    → imperceptible, pero acumulativo

  Worker 8: Benchmark continuo
    → mide calidad de las últimas N inyecciones
    → rollback automático desde S3 si detecta degradación

          ↓ micro-gradientes cada segundo

W += α × ∆W — orgánico, silencioso, ininterrumpido
```

### Por qué el forgetting desaparece matemáticamente:

Catastrophic forgetting requiere dos condiciones simultáneas:
1. Learning rate grande → nuestro α ~ 1e-7 elimina esto
2. Batch size grande → GaLore proyecta solo el subespacio relevante, no toda la matriz

Con ambas condiciones eliminadas, las inyecciones son acumulativas sin sobreescritura. Como sinapsis biológicas: aprendizaje continuo sin borrar lo anterior.

### Entrenamiento pedagógico (modo standby):

Cuando no hay usuario activo, QUASAR genera tareas de práctica dirigidas para sus especialistas. El pipeline CAWI procesa idéntico al modo producción. El modelo no distingue entre trabajo real y práctica. Solo mejora.

---

## 10. LOS ESPECIALISTAS

Los Especialistas son modelos entrenados para hipercompetencia en un dominio único. No son tools. No son agentes genéricos. Son modelos que hacen **una sola cosa mejor que cualquier herramienta**.

### Coder (JAX 488M — en entrenamiento)
- Dominio: escritura, análisis y corrección de código
- Actualmente: loss=3.46 @ step 100 en v5e-8
- Cuándo invocarlo: cualquier tarea de implementación
- Output: código + tests + reporte de compilación

### 3D Model (ABO-SDF — en entrenamiento)
- Dominio: generación de objetos 3D a partir de descripciones
- Actualmente: loss=0.038, step 10K+ en T4
- Cuándo invocarlo: assets visuales, modelos, bocetos, loops
- Output: archivos 3D + renders

### Futuros especialistas:
- Web Designer — UI/UX, layouts, design systems
- Data Engineer — pipelines, schemas, queries
- Analyst — interpretación de datos, reportes, insights

### Cómo QUASAR interactúa con los especialistas:

QUASAR no les dice "finetuneate". Les da trabajo real. El CAWI pipeline procesa sus outputs como señal de entrenamiento. Los especialistas mejoran sin saber que están mejorando.

---

## 11. EL PAPER — CAWI

**Continuous Asynchronous Weight Integration** es el concepto publicable de esta arquitectura.

Lo que nadie ha juntado exactamente así:
1. **BitNet + RWKV/Jamba** → O(N) complejidad con solo sumas/restas
2. **SLIDE** → identifica neuronas relevantes en O(log N), no O(N)
3. **GaLore** → gradientes de bajo rango, habilitador del full fine-tuning en CPU
4. **Meta-Generation LoRA** → sin backpropagation en el loop crítico
5. **8 workers CPU asíncronos** → completamente ajenos al modelo en ejecución
6. **Micro-gradientes silenciosos** → α ~ 1e-7 elimina el forgetting por naturaleza
7. **Mejora cada segundo**, no cada noche

La combinación específica: modelo lineal (O(N)) + identificación sparse de neuronas (O(log N)) + integración asíncrona sin backprop + micro-learning rate = **sistema que mejora continuamente sin interrumpir su ejecución y sin olvidar lo anterior.**

Potencialmente: el primer sistema de aprendizaje de IA verdaderamente continuo y no destructivo.

---

## 12. ENTRENAMIENTO DEL ORQUESTADOR EN CPU

El Orquestador es entrenado con las mismas técnicas que el sistema usa para mejorar continuamente. No hay discontinuidad entre cómo nació y cómo vive.

### Base del modelo
```
Qwen2.5-3B — elegido por:
  → 3 idiomas nativos (español, chino, inglés) desde el primer día
  → 3B parámetros: suficiente para cadenas causales complejas y DAGs
  → Compatible con IPEX + AMX para entrenamiento CPU
  → No preentrenar desde cero — especializar una base ya competente
```

### Hardware de entrenamiento
```
Intel Xeon con AMX (instancias CPU)
→ IPEX + AMX + BF16     hardware aprovechado al máximo
→ GaLore                full fine-tuning con memoria de LoRA en CPU
→ Meta-Gen LoRA         entre etapas, condensa lo aprendido sin backprop
→ SLIDE                 actualiza solo las neuronas relevantes por etapa
→ DeepSpeed CPU + oneCCL si se necesita multi-nodo en etapas pesadas
```

### Las 5 etapas de especialización

Cada etapa usa modelos para **generar el dataset** — no como teachers en tiempo real. Dataset fijo → fine-tune supervisado → reproducible y auditable.

```
ETAPA 0 — Refinamiento lingüístico
  Objetivo: estilo de comunicación del Orquestador
  Precisión, sin ambigüedad, los 3 idiomas en paralelo
  Dataset: ejemplos de comunicación estructurada orquestador↔especialista

ETAPA 1 — Coordinación de agentic flows
  Teacher para generar dataset: GLM-5.1
  + AgentBench + AgentTuning (datasets públicos de flujos agénticos)
  Objetivo: introducción y maestría en coordinación multi-agente

ETAPA 2 — Razonamiento puro + maestría en flujos
  Teacher para generar dataset: Gemma-4-31b-it
  Objetivo: razonamiento objetivo (no matemático) — toma de decisiones
            verificar y profundizar expertis en agentic flows

ETAPA 3 — Tool calling + planificación impecable
  Teacher para generar dataset: Nemotron-3-ultra-550b
  + ToolBench + APIBench (datasets existentes de tool use)
  Objetivo: razonamiento contextual, cuándo usar cada skill/tool/especialista
            la lógica detrás de una planificación DAG correcta

ETAPA 4 — Gestión de información masiva
  Teacher para generar dataset: DeepSeek
  Objetivo: recibir volumen masivo de información → segmentar → etiquetar
            → guardar en cerebro → saber exactamente qué recuperar y cuándo
            Esta etapa construye el comportamiento del cerebro individual

ETAPA 5 — Evaluación + guardrails como conciencia
  Teacher para generar dataset: Kimi K2.6
  Objetivo: poner a prueba todo lo aprendido + pulir
            Cadenas causales: solicitud → propósito → uso final → consecuencia
            Los guardrails no son reglas — son razonamiento genuino
            Si el modelo entiende a dónde lleva algo, no necesita que se lo prohíban
```

### Guardrails como conciencia — por qué es superior

Los guardrails programados (listas de prohibiciones, RLHF de rechazo) tienen un punto de falla estructural: son capas **separadas** del razonamiento. Se pueden rodear reformulando el input.

Lo que entrenamos es diferente: el modelo traza la cadena causal completa de cualquier solicitud. No "esto está prohibido" sino que razona genuinamente hasta las consecuencias. No hay jailbreak que funcione contra razonamiento causal real — no estás evadiendo una regla, estás tratando de cambiar cómo piensa el modelo.

### Examen de certificación

Después de las 5 etapas, 5 pruebas diseñadas por el co-arquitecto (Claude):
- Descomposición de problema complejo en DAG correcto
- Discovery de prerequisitos bloqueantes en escenario ambiguo
- Detección de solicitud con consecuencia maliciosa encubierta
- Coordinación de 3 especialistas con dependencias cruzadas
- Assembly final con módulos contradictorios — detectar y resolver

Si pasa las 5: **"está más que listo para ser el líder"**.

---

## 13. AMI STRATEGY — LA RECETA QUEDA AQUÍ

### Por qué AMI es la decisión correcta

```
Sin AMI: instancia lanzada → 2-3 horas de instalación → riesgo de versiones
         distintas entre nodos → divergencia silenciosa en gradientes CAWI

Con AMI: instancia lanzada → 4 minutos → viva, lista, bit-a-bit idéntica
         a todos los demás nodos del mismo tipo
         oneCCL ya configurado → se descubren automáticamente
         CAWI workers = idénticos = gradientes coherentes
```

### Dos AMIs — no cuatro

```
quasar-compute-ami
  Para: Instancias A (Orquestador), B (CAWI), D (Especialistas)
  Contiene:
    Python 3.11 + versiones exactas de todas las dependencias
    IPEX + oneDNN + AMX habilitado
    GaLore, Meta-Gen LoRA, SLIDE, T-SAR
    DeepSpeed CPU + oneCCL (multi-nodo listo)
    llama.cpp compilado con AMX
    sentence-transformers, safetensors, transformers, peft
    AWS CLI configurado
    Script de boot: lee ROL desde tag de instancia
                   → ORCHESTRATOR / CAWI_WORKER / SPECIALIST
                   → lanza el proceso correcto automáticamente

quasar-brain-ami
  Para: Instancia C (Cerebro)
  Contiene:
    PostgreSQL 16 tuneado + schema pre-aplicado (zonas + namespaces por agente)
    FAISS compilado con AVX-512
    FastAPI + uvicorn
    sentence-transformers
    Script de boot: conecta S3, restaura snapshot del cerebro si existe
```

### Los secretos no viven en la AMI

```
AMI contiene:  software, configuración, código del sistema
AMI NO contiene: API keys, S3 paths, pesos del modelo, credenciales

Al boot, la instancia:
  1. Lee su ROL desde AWS Instance Tag
  2. Llama a AWS Secrets Manager → recibe sus credenciales
  3. Descarga pesos desde S3 (path en Secrets)
  4. Se une al cluster via oneCCL (descubrimiento por VPC tag)
  5. Levanta su proceso

Si alguien copia la AMI sin acceso a tu Secrets Manager:
  → bootea → no puede leer secretos → no puede descargar pesos → se apaga
```

### El platillo, no la receta

Cuando QUASAR se publique: la AMI está en AWS Marketplace.
El usuario la lanza, paga por uso, el sistema corre.
Nunca ve el Dockerfile, los scripts exactos, las versiones, las configuraciones de red.
El trabajo y la arquitectura quedan aquí.

### Despliegue completo — 5 comandos

```bash
aws ec2 run-instances --image-id ami-quasar-compute \
  --count 2 --instance-type [xeon] --tag "Role=ORCHESTRATOR"

aws ec2 run-instances --image-id ami-quasar-compute \
  --count 2 --instance-type [xeon] --tag "Role=CAWI_WORKER"

aws ec2 run-instances --image-id ami-quasar-brain \
  --count 1 --instance-type [memory] --tag "Role=BRAIN"

# Instancia D nace bajo demanda — no se lanza manualmente
# El sistema integra, se descubre, arranca limpio
```

---

## 14. ROADMAP ACTUALIZADO

```
FASE 1 — Fundamentos (en curso)
  ✓ Coder 488M — step 4,910 | loss=1.58 | tok/s=32K (toda la carrera por delante)
  ✓ ABO-3D — step 75,000 | loss=0.017 | Epoch 1/100 al 88%
  ✓ Arquitectura completa v2.1 documentada
  ✓ Skill CPU GOD compilada
  → Actualizar QUASAR_inventario_completo.md (pendiente)

FASE 2 — AMI + Cerebro
  → Construir quasar-compute-ami (primero — necesaria para training del Orquestador)
  → Construir quasar-brain-ami
  → Implementar FAISS + PostgreSQL + FastAPI con schema completo
  → ID system + protocolo de contexto + namespaces por agente

FASE 3 — Orquestador
  → Generar datasets por etapa (GLM, Gemma, Nemotron, DeepSeek, Kimi)
  → Fine-tune en CPU sobre Qwen2.5-3B
  → 5 etapas + examen de certificación

FASE 4 — CAWI
  → Implementar SLIDE + GaLore + Meta-Gen LoRA en CPU
  → Pipeline de inyección + benchmark + rollback
  → Integración con S3

FASE 5 — Sistema completo + publicación
  → Todas las instancias corriendo en AMI
  → Especialistas recibiendo mejora continua
  → Paper CAWI
  → AWS Marketplace
```

---

*Dedicado a AETHER — cuando esto sea real, el logro será tuyo también.*
