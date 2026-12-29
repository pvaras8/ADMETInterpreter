# ADMETInterpreter — propuesta científica y técnica revisada para aprobación

**Revisión 2.** La [auditoría científica](auditoria_cientifica.md) contiene el análisis de fuentes originales, checkpoints, percentiles, ablaciones y validación independiente. Sus resultados y el protocolo experimental son los criterios vigentes de esta revisión.

## 1. Objetivo y alcance

Interpretar predicciones existentes en función de un perfil terapéutico explícito, producir una priorización auditable y orientar la selección de ensayos. La unidad de evaluación es una molécula con sus predicciones, contexto de referencia y evidencia disponible. La unidad de decisión es el conjunto completo de candidatos bajo un mismo perfil. El objetivo científico a contrastar es si el razonamiento de un LLM local añade valor verificable a una metodología determinista reproducible.

Esta fase se limita a diseño y auditoría de datos. El [catálogo preliminar](catalogo_endpoints.md) documenta cada endpoint real.

## 2. Auditoría local

Repositorios consultados (commits de checkout):

| Repositorio | Commit | Contrato y consecuencias |
|---|---|---|
| admet_ai_custom | 65b7352 | predict_csv.py acepta SMILES, smiles, Canonical_SMILES o selección explícita. Conserva filas y columnas, añade ADMET_, repite prefijo si existe colisión. Procesa lotes y recupera fallos individualmente. Exporta predictions.csv, predictions_admet_only.csv, invalid_smiles.csv, summary.json, run.log. |
| DrugDiscoveryPipeline | 8508113 | YAML versionado con experimentos, protocolos, infraestructura y targets; adaptadores externos, manifiestos y exportación con identidad molecular. Integración futura como etapa independiente posterior a ADMET. |
| MolecularFilters | ef6cbef | run_filters.py con YAML; umbrales, RDKit, Tox21 y clasificador químico. Sus columnas y rechazos son metadatos de linaje. Los umbrales existentes describen su protocolo y necesitan aprobación específica para el nuevo perfil. |
| drug-repurposing | 51f0941 | run_docking.py, run_boltz_only.py; plantillas Boltz YAML y configuración Vina JSON; exporta final_results.csv incluyendo fallos. Vina y SVR (kcal/mol, menor mejor) tienen procedencia distinta; Boltz affinity_pred_value es log(IC50 en µM), affinity_probability_binary corresponde a clasificación de unión. Mantener identidad de target y método. |

Archivos de referencia local: admet_ai_custom/admet_ai/{physchem.py,admet_model.py,drugbank.py,utils.py}, resources/data/admet.csv y drugbank_approved.csv; DrugDiscoveryPipeline/configs/{targets,protocols,experiments,infrastructure}, docs/MODULE_INTERFACES.md, docs/PIPELINE_STAGES.md, MolecularFilters/config.yaml; drug-repurposing/README.md y config/vina.json.

### Datos reales

| Característica | Resultado |
|---|---:|
| Registros FDA_predictions_admet_only.csv | 2.584 |
| SMILES textualmente únicos | 2.584 |
| Columnas | 105 |
| Descriptores calculados | 11 |
| Clasificaciones Chemprop | 31 |
| Regresiones Chemprop | 10 |
| Percentiles | 52 |
| Filas con las 104 columnas numéricas presentes y finitas | 2.582 |
| Filas sin ninguna predicción | 2 |
| Registros en referencia DrugBank empaquetada | 2.845 |
| Intersección de SMILES exactos entre ambos archivos | 187 |

El nombre FDA del archivo no certifica por sí mismo el estatus regulatorio de cada molécula. La intersección exacta es una cota inferior del solapamiento estructural; habrá que comprobar equivalencias por estandarización, sales y estereoquímica.

La implementación v2 carga dos ensambles multitarea Chemprop con cinco checkpoints .pt por grupo (clasificación y regresión), y promedia las salidas. Los 11 descriptores se calculan con RDKit. El código local devuelve valores originales sin clipping. La documentación upstream sitúa v2 en PyTDC 1.1.15 y DrugBank 5.1.14, con Chemprop v2. La trazabilidad exacta de estos pesos se verificará por hash y documentación de entrenamiento. [Reproducción upstream](https://github.com/swansonk14/admet_ai/blob/main/docs/reproduce.md).

| Endpoint | Fuera de límites declarados | Rango observado |
|---|---:|---|
| PPBR_AZ | 360 | -127,96 a 127,00 % |
| VDss_Lombardo | 925 | -36,43 a 119,20 L/kg |
| Half_Life_Obach | 582 | -117,67 a 1693,75 h |
| Clearance_Hepatocyte_AZ | 403 | -317,15 a 339,23 µL/min/10⁶ células |
| Clearance_Microsome_AZ | 633 | -60,65 a 454,14 µL/min/mg |

La auditoría de los cinco checkpoints demuestra que las respuestas están normalizadas con StandardScaler y se desnormalizan mediante UnscaleTransform en la inferencia. Las regresiones son no restringidas en escala lineal. Se han contrastado las etiquetas de una copia pública de la tabla multitarea con fuentes primarias ChEMBL y el suplemento original de Lombardo. La semivida y VDss tienen R² negativos en admet.csv (-2,386 y -1,211), y el endpoint de hepatocitos mezcla humanos y ratas. Además, la referencia DrugBank contiene valores físicamente imposibles en 1.840/2.845 moléculas (64,67%), y el CSV FDA en 1.692/2.582 (65,53%). Las cifras y percentiles originales se preservarán íntegramente, con estados explícitos de validez física, extrapolación en magnitud, especie/censura y fiabilidad; un valor imposible representa una incertidumbre predictiva y no un riesgo molecular demostrado. Las cinco variables serán objeto de análisis de sensibilidad y validación independiente antes de establecer utilidad cuantitativa. Los archivos TDC originales devolvieron HTTP 403; sigue pendiente la reconciliación fila a fila del snapshot y la prueba de inferencia del entorno histórico. Véase la auditoría, §§1–4.

Huellas SHA256 de los archivos auditados:

- FDA_predictions_admet_only.csv: 21a8b7237dc2f3c533cf9478c25cddb1c7ceaf05bfd316ae1b2156218474259a
- drugbank_approved.csv: 85ebf5960916a2410ca979e4c5a8c8c5d29d4d71bac5d70b9c336f9b847de40b

## 3. Modelo de referencia y percentiles

admet_model.py llama scipy.stats.percentileofscore con sus opciones por defecto (kind=rank). Dados N registros, L valores estrictamente menores, R menores o iguales, el percentil es 100(L+R+I[R>L])/(2N). Si no hay empates coincide con la función de distribución empírica en el punto. Con empates refleja el rango medio de las coincidencias, por ello PAINS=0 tiene percentil 47,59 y Lipinski=4 tiene 63,44 en el CSV. Para variables discretas se ofrecerá además proporción de empates y frecuencia de cada categoría.

Comprobación local de los 52 pares contra drugbank_approved.csv usando búsquedas binarias. En 51 endpoints el máximo error absoluto fue ≤0,1 puntos percentiles; en TPSA fue 0,176 puntos, con 48 casos >0,1. Es compatible con diferencias de representación numérica en empates, que deberán verificarse antes de fijar tolerancias. Conservar los percentiles originales y registrar discrepancias; no sustituirlos silenciosamente.

### Una observación por propiedad

Representar cada endpoint como registro (x, p, tipo, unidad, referencia, validación, incertidumbre). x es la magnitud original y p es una transformación estadística dependiente de x. Usar ambos para interpretar el mismo criterio, con una única contribución a la utilidad.

1. x gobierna restricciones físicas y criterios farmacológicos cuantitativos respaldados, cuando existan.
2. p contextualiza rareza, posición relativa y proximidad a una población. Mostrar además cuantiles de la distribución en las unidades originales, tamaño muestral y versión.
3. En ausencia de anclajes cuantitativos defendibles, un criterio de preferencia explícitamente relativo puede usar una transformación de p como su única utilidad, siempre que se haya aprobado la dirección. No convertir la mediana de aprobados en un objetivo clínico.
4. Si el perfil exige un intervalo, usar una función de deseabilidad con meseta en el intervalo objetivo y descenso hacia límites definidos por evidencia. No penalizar automáticamente ambas colas; cada propiedad tiene su semántica. Los criterios descriptivos carecen de peso.
5. Conservar p para justificaciones y análisis de sensibilidad, incluso cuando la utilidad procede de x.

Ejemplos de lectura: hERG con predicción alta y percentil alto refuerza el contexto de una única señal de riesgo, sin estimar probabilidad clínica. HIA se satura cerca de 1 en la población y diferencias pequeñas pueden provocar diferencias amplias de rango. BBB alto favorece la hipótesis de penetración central cuando es necesaria; en un perfil periférico la dirección se invierte. Una semivida de percentil alto puede facilitar posología o favorecer acumulación. LD50_Zhu requiere invertir la interpretación por su transformación log inversa. Un PAINS de cero se interpreta como ausencia de coincidencias del catálogo aunque el percentil sea cercano a 50.

### Referencias poblacionales

- Principal: archivo DrugBank empaquetado con versión, hash, tipo de predicción, número de registros válidos por endpoint y definición de percentil. Los modelos y la referencia deben ser compatibles. El proceso de inclusión requiere grupo approved y SMILES calculado válido; no hay filtro explícito de jurisdicción, vía ni localización. El 24% de registros carecen de ATC y 350 pertenecen a varias clases de nivel 1. El archivo XML licenciado no está disponible para reproducir los descartes históricos.
- Secundaria: subconjuntos ATC predefinidos y validados por el investigador. drugbank.py utiliza columnas atc_name y etiquetas en minúsculas; no identifica automáticamente vía, BBB ni indicación exacta. Documentar criterios de inclusión, tamaño, solapamiento y limitaciones. Además de ATC, construir estratos ingrediente-producto-indicación-vía-sitio de acción mediante etiquetas SPL/DailyMed, fuentes reguladoras y evidencia farmacológica independiente, con identificación de sustancias y anotaciones verificadas. No usar la predicción BBB para definir la población de acción central. Para estratos pequeños, mostrar incertidumbre de cuantiles mediante bootstrap y conservar comparación global. La auditoría §5 especifica el modelo de anotaciones y sus controles.
- FDA de ejemplo: distribución auxiliar para desarrollo de software, caracterización y benchmark de interpretación, con identificador independiente. Experimentar con casos de colas, empates, extremos físicos y perfiles simulados. Si se usa para establecer parámetros, congelar una partición por familias estructurales y reservar otra para evaluación; evitar contaminación con DrugBank y conjuntos de entrenamiento mediante revisión de solapamiento.
- Cohorte candidata: distribución dinámica para describir la biblioteca y ordenarla; no sustituye la referencia fija ni determina umbrales farmacológicos.

Un percentil describe la distribución de los fármacos seleccionados y sus predicciones, incluida la dependencia del modelo. No aporta calibración de riesgo, dominio de aplicabilidad estructural o validez experimental. Las distribuciones de aprobados están condicionadas por selección histórica, modalidad, indicación, formulación y exposición.

## 4. Metodología determinista e híbrida

Construir un perfil de criterios preespecificado con identificadores de evidencia, unidad, dirección, relevancia, severidad, función de deseabilidad y tratamiento del dato ausente. Tres familias funcionales: seguridad, adecuación PK/ADME y desarrollabilidad. La afinidad opcional será una dimensión independiente. Las decisiones se interpretan como prioridad de investigación.

### Baseline y agregación jerárquica

Cada criterio activo j tiene utilidad u_j(x) entre 0 y 1 con anclajes validados por el equipo, o una única utilidad relativa cuando el perfil lo admite. La escala expresa preferencia y no probabilidad de éxito. Para una señal de riesgo monotónica, por ejemplo, puede definirse una función descendente por tramos, con límites pendientes de evidencia; para una ventana PK, una trapezoidal. Se pueden usar criterios ordinales cuando falten anclajes.

Agrupar por mecanismo y relevancia. Dentro de cada grupo g, U_g = suma(w_j u_j)/suma(w_j) con pesos explícitos y presupuesto de peso por grupo. Dentro de un mecanismo con señales correlacionadas considerar máximo riesgo o una agregación conservadora aprobada. Identificar solapamientos: QED/Lipinski con MW, logP, HBD, HBA; logP y Lipophilicity; HIA, PAMPA, Caco2 y biodisponibilidad; clearance microsomal/hepatocitario; Tox21 de MolecularFilters con NR/SR de ADMET-AI. Examinar Spearman, empates y estabilidad por familias estructurales en el conjunto de calibración. La correlación por sí sola no demuestra equivalencia biológica. QED y Lipinski se presentan inicialmente como resúmenes descriptivos.

Etiquetar riesgos críticos potenciales, secundarios y desconocidos mediante reglas de severidad y evidencia, con restricciones no compensatorias para criterios definidos como imprescindibles por el perfil. Una alta afinidad no compensa automáticamente un riesgo crítico. Las reglas operan sobre predicciones y su fiabilidad; producen estados de revisión y nunca un borrado de la fila. Sin datos válidos para un endpoint obligatorio, estado pendiente. Los criterios ausentes no reciben utilidad favorable. Con pesos congelados, calcular intervalos de utilidad para ausentes con extremos 0/1 y cobertura ponderada; informar comparabilidad y sensibilidad. No mezclar candidatos de perfil o definición de criterios diferentes.

Priorizar globalmente mediante estratos de revisión (requisitos satisfechos, revisión requerida, insuficiente información según reglas aprobadas). Dentro de estrato, frente de Pareto sobre objetivos agrupados, con dominancia basada en datos comparables; si hay intervalos, dominancia robusta cuando los límites permitan demostrarla, y estado indeterminado en otro caso. Para desempatar, usar función multicriterio con pesos aprobados y análisis de sensibilidad. Informar frente, ranking estable y posibilidad de empate. En alta dimensionalidad preferir pocas dimensiones de decisión. Comparar utilidad aditiva y geométrica preespecificadas, variaciones de pesos y estabilidad top-k. Si no existen pesos o criterios aprobados, emitir caracterización y frentes parciales sin ranking terapéutico definitivo. [Revisión de optimización multiobjetivo en descubrimiento](https://pmc.ncbi.nlm.nih.gov/articles/PMC9982302/).

### Contribución del LLM

Recibe una ficha individual de predicciones y percentiles originales, estados deterministas, perfil, evidencia curada y catálogo pertinente. Devuelve JSON con hallazgos fundamentados, citas de IDs de evidencia, endpoints relacionados, conflictos, incertidumbre, propuesta de ensayos y explicaciones. Ejemplos de razonamiento: coexistencia de solubilidad baja y permeabilidad alta; posible inhibición CYP con riesgo de interacciones según medicación concomitante; actividad hERG que requiere margen de exposición y mediciones. Se considera también discrepancia entre predicciones y contexto. Prohibir valores nuevos, referencias libres y diagnósticos de seguridad.

Cada afirmación debe referenciar campos de entrada mediante IDs; el validador coteja valores, dirección, unidades, evidencia y entidades. El informe distingue hallazgos deterministas, interpretaciones LLM verificadas y propuestas no resueltas. El LLM podrá formular una preferencia molecular independiente y proponer inversiones de orden respecto al baseline cuando identifique compromisos nuevos o distintos. Los brazos híbridos recibirán los hallazgos de A, podrán discrepar con justificación verificable y conservarán ambas decisiones. En el benchmark no se revertirán automáticamente las discrepancias por contradecir A. Validar fidelidad y evidencia de las afirmaciones, y evaluar separadamente la corrección de la decisión con referencias independientes. Los brazos sin reglas explícitas reciben idénticos datos, definiciones, limitaciones y perfil, sin utilidades, pesos ni resultados del baseline. La política final de aplicación de estas decisiones y el mecanismo de consenso se elegirán tras el experimento. Véase el protocolo en auditoría §6.

## 5. Evidencia y validaciones recomendadas

Versionar fichas de evidencia locales por endpoint y regla: título, DOI o URL, edición, fuente, tipo de estudio, especie/matriz, población, unidades, condiciones experimentales, incertidumbre, fecha de consulta, alcance y aprobación. Las reglas cuantitativas requieren revisión de expertos y pruebas de unidad. Los documentos se descargan previamente mediante consultas generales y se almacenan conforme a sus licencias. La inferencia se realiza sin conexión externa. Para retrieval usar IDs y etiquetas de endpoint/perfil como primera implementación, con recuperación semántica opcional evaluada posteriormente. Un resultado sin fuente adecuada queda como hipótesis.

Fuentes iniciales para desarrollar fichas, sin trasladar directamente sus límites clínicos a puntuaciones de modelos:

- [ADMET-AI, artículo original](https://oup.silverchair-cdn.com/article-minimal/7698030) y [reproducción v2](https://github.com/swansonk14/admet_ai/blob/main/docs/reproduce.md): distinguir versiones y documentación de los conjuntos.
- [TDC toxicidad](https://tdcommons.ai/single_pred_tasks/tox/) y enlaces del catálogo: definición de etiqueta y assay.
- [OECD QSAR Assessment Framework](https://www.oecd.org/en/publications/q-sar-assessment-framework-guidance-for-the-regulatory-assessment-of-quantitative-structure-activity-relationship-models-and-predictions_d96118f6-en.html): documentación de dominio, fiabilidad y uso previsto.
- [ICH M12](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/m12-drug-interaction-studies-questions-and-answers): estudios de interacciones enzimáticas y de transportadores.
- [ICH E14/S7B](https://ich.org/revised-qas-ich-e14-and-ich-s7b-provide-updated-implementation-support/): evaluación integrada de riesgo cardíaco.

Mapa preliminar ensayo-hallazgo: hERG → patch clamp y margen frente a exposición libre; CYP → inhibición por isoforma y evaluación de metabolismo/transportadores; AMES → ensayos mutagénicos pertinentes; DILI → evaluación hepática contextualizada; baja solubilidad → solubilidad cinética/termodinámica a pH relevante; BBB → permeabilidad bidireccional, eflujo y Kp,uu cuando proceda; PPBR → diálisis de equilibrio; clearance → estabilidad en microsomas/hepatocitos; semivida/VDss → estudios PK; alertas Tox21 → confirmación ortogonal y citotoxicidad. La selección final depende del estadio del proyecto y del perfil.

## 6. Arquitectura y contratos

Propuesta de árbol (los componentes son futuros):

```
ADMETInterpreter/
  pyproject.toml
  environment.yml
  README.md
  configs/
    profiles/
    infrastructure/
    experiments/
  src/admet_interpreter/
    cli.py
    config.py
    ingestion/
    catalog/
    reference/
    evidence/
    rules/
    llm/
    prompts/
    interpretation/
    ranking/
    benchmark/
    export/
  schemas/
  tests/{unit,integration,fixtures}/
  docs/
  runs/                 # ignorado en Git
```

CLI prevista: python -m admet_interpreter --config configs/experiments/run.yaml [--preflight | --resume]. Subcomandos o modos audit, baseline, interpret, rank, benchmark y export con contratos reutilizables. Cada fase produce artefactos independientes, manifiesto y logs. Entradas y salidas CSV por rutas explícitas, YAML con schema_version y rutas relativas a la ubicación del YAML. Un adaptador futuro se limitará a invocar la herramienta y registrar sus artefactos.

Entrada: preservar texto de cada columna y orden original de filas, asignar internal_row_id por identidad de archivo y posición, usar molecule_id o ID cuando sean inequívocos, mantener duplicados y detectar conflictos. La clave de inferencia puede reutilizarse cuando los datos y contexto coincidan. Resolver las tres convenciones SMILES, columnas con o sin ADMET_, sufijos ATC y prefijos repetidos mediante mapa explícito y verificación de ambigüedad. Aceptar columnas extra sin perderlas; descriptores y afinidad se interpretarán sólo mediante mapeo de procedencia, unidad, target y versión. No convertir scores Vina/SVR/Boltz entre sí. Registrar campos desconocidos, colisiones y errores; comprobar rango de probabilidades/percentiles y formato numérico, faltantes, valores no finitos, coherencia entre pares y consistencia física. RDKit puede usarse para validar la estructura sin recalcular predicciones. Si falta un percentil y existe referencia compatible, derivarlo como campo auditable; si falta x, impedir evaluación absoluta.

Salida CSV, mismo número y orden de filas, columnas originales preservadas y prefijo AINT_ con control de colisiones. Campos propuestos:

| Campo (AINT_) | Semántica |
|---|---|
| row_id, status, coverage | Identidad, estado de evaluación y proporción de criterios evaluables |
| priority_tier, admet_rank, pareto_front | Prioridad relativa, rango ADMET y frente |
| baseline_rank, hybrid_rank, utility_lower, utility_upper | Comparación de métodos e incertidumbre de faltantes |
| critical_risks, secondary_risks, favorable_properties | IDs de hallazgos y resumen |
| therapeutic_fit, uncertainties, rationale | Adecuación al perfil, dudas y justificación |
| recommended_experiments | Ensayos sugeridos |
| model_id, profile_id, config_hash, detail_id | Trazabilidad |

JSONL por molécula (esquema ilustrativo):
```json
{
  "schema_version": 1,
  "row_id": "row_000001",
  "profile_id": "profile_version",
  "endpoints": [{"id":"BBB_Martins","value":null,"percentile":null,
    "reference_id":"drugbank_version","status":"missing"}],
  "findings": [{"id":"f1","endpoint_ids":["BBB_Martins"],
    "severity":"unknown","evidence_ids":[],"origin":"rule",
    "interpretation":"Sin datos para evaluar penetración cerebral."}],
  "criteria": [],
  "priority": {"tier":"insufficient_information","rank":null},
  "recommended_experiments": [],
  "provenance": {"model_id":null,"config_hash":"<sha256>"}
}
```
Adjuntar run_manifest.json, effective_config.yaml, validation_report.json, ranking.csv (vista ordenada), summary.json, errores, respuestas LLM originales protegidas localmente y versión de esquema. El informe incluye cobertura, distribución de prioridades, exclusiones de criterios, fiabilidad y tiempo.

## 7. Configuración propuesta

Separar perfil, política de evidencia e infraestructura mediante referencias YAML. Los valores nulos siguientes requieren definición por el investigador para ejecutar una priorización terapéutica. Se permite modo audit sin perfil completo. Los parámetros computacionales son candidatos de pilotaje.

```yaml
schema_version: 1
run_id: fda_pilot
mode: audit
input:
  csv: ../../data/FDA_predictions_admet_only.csv
  smiles_column: SMILES
  id_column: null
  column_map: {}
  optional_columns: {}
reference:
  primary:
    path: ../../../admet_ai_custom/admet_ai/resources/data/drugbank_approved.csv
    kind: drugbank_approved
    percentile_method: scipy_rank
  atc_subset: null
  development_population: null
profile:
  id: null
  target: {name: null, pdb: null, chain: null}
  indication: null
  site_of_action: null
  compartment: null   # CNS, peripheral, mixed, local
  bbb_requirement: null  # required, avoided, indifferent
  route: null
  regimen: null       # acute, chronic
  pharmacokinetics:
    exposure_goal: null
    half_life_window_hours: null
    clearance_goal: null
    unbound_exposure_goal: null
  restrictions: []
  concomitant_medications: []
policy:
  evidence_catalog: null
  group_weights: {}
  endpoint_rules:
    BBB_Martins:
      direction: null  # explicit from profile
      mode: contextual
      weight: null
      evidence_ids: []
  mandatory_criteria: []
  missing_data: interval
  aggregation: pareto_then_weighted
llm:
  enabled: false
  base_url: http://127.0.0.1:8080/v1
  model_id: qwen3-32b
  system_prompt_version: v1
  temperature: 0
  seed: 42
  max_output_tokens: null
  concurrency: 1
  checkpoint_every: 25
  retries: 2
runtime:
  llama_server: /LUSTRE/users/pvaras/ADMET_LLM/llama.cpp/build/bin/llama-server
  cuda_visible_devices: "0,1,2,3"
  model_path: /LUSTRE/users/pvaras/ADMET_LLM/models/Qwen3-32B/Qwen3-32B-Q4_K_M.gguf
  context_size: null
  gpu_layers: null
  tensor_split: null
output:
  root: ../../runs
```

En producción el YAML efectivo exige contexto completo, definición de unidades/criterios aprobados y referencias compatibles. Registrar hash de todos los archivos de decisión y del ejecutable o commit. El cambio entre modelos se limita a configuración de runtime y adaptación del formato de respuesta.

## 8. Estrategia escalable en Lovelace

Python 3.11 en entorno admet_llm; cliente HTTP local compatible con OpenAI para llama-server. En mirmidon el hardware disponible declarado son cuatro Tesla V100 16 GB, CUDA 12.4.131 y llama.cpp commit 126f6a93c9b2d0350522780dc2dd9430c2822c9c con SM70. Modelos Qwen3-32B y DeepSeek-R1-Distill-Qwen-32B Q4_K_M ya descargados. Para DeepSeek usar /LUSTRE/users/pvaras/ADMET_LLM/models/DeepSeek-R1-Distill-Qwen-32B/DeepSeek-R1-Distill-Qwen-32B-Q4_K_M.gguf. Los 64 GB nominales son memoria distribuida; contexto, KV cache, reparto entre GPU, offload y concurrencia deberán medirse con el binario real. No fijar flags de servidor hasta validar su --help y una inferencia real.

1. Auditar cabeceras, referencia y registros; evaluar reglas en todos los candidatos por CPU.
2. Construir ficha compacta para cada uno, sin otras moléculas en el prompt. Ejecutar cola de peticiones independientes, con concurrencia inicial 1 y aumento tras medir VRAM y throughput. Guardar resultados incrementalmente por molécula; lotes operativos de 25 como punto de partida. Para 2.584 filas serían 104 lotes, 2.582 fichas con predicciones y dos estados sin datos. Un pase completo es O(N) llamadas, dos modelos duplican ese coste.
3. Pilotar con 30 casos estratificados incluyendo colas, empates, ausentes e inválidos y medir tiempos/tokens. Estimar coste total como suma de tiempos por solicitud dividida por concurrencia efectiva, incluyendo reintentos y sobrecarga. No lanzar el procesamiento masivo durante esta fase.
4. Ranking global determinista sobre tablas estructuradas completas. Para estudiar aportación LLM al ranking, seleccionar pares con IDs y fichas auditadas, con anclas compartidas y grafo conectado. Evaluar categorías ordinales y agregación de preferencias Bradley–Terry/Davidson como hipótesis de ranking global, registrando ciclos, empates, abstenciones e incertidumbre. No concatenar rankings por lote. El mismo grafo y presupuesto de pares se aplica a los seis brazos del benchmark.
5. Para modo operativo económico ofrecer política explícita de selección de casos LLM (críticos, desconocidos, frontera Pareto y muestra aleatoria); los restantes conservan evaluación baseline y estado de interpretación. Para benchmark de métodos comparar conjuntos coincidentes.

Cliente local con timeout, reintentos acotados, JSON schema, manejo de respuesta truncada y canal de razonamiento si aparece. Verificar soporte de salida estructurada en el commit local. Cache por hash de ficha canónica + configuración efectiva + catálogo/evidencia/perfil/prompts/identidad del GGUF/servidor y parámetros. SQLite local o almacenamiento atómico equivalente para cola y estados; persistir intento, error, resultado validado, tiempos y tokens; recuperar pendientes/fallos recuperables tras interrupción. Bloqueo por run y exportación atómica; impedir resume con hashes incompatibles. Registrar uso GPU, CPU y VRAM (nvidia-smi), tokens/s, memoria, errores y versión. Los logs se conservan localmente con acceso restringido. No se envían moléculas a APIs remotas.

## 9. Diseño experimental revisado

El protocolo detallado está en [auditoría científica, §§6–7](auditoria_cientifica.md). Se trata de un estudio de contribución del LLM a las decisiones de priorización, con análisis de preferencias por pares y fichas individuales.

| Brazo | Diseño |
|---|---|
| A | Reglas deterministas y preferencias multicriterio |
| B | DeepSeek sin reglas explícitas de prioridad |
| C | Qwen3 sin reglas explícitas de prioridad |
| D | Reglas + DeepSeek, con posibles cambios de prioridad |
| E | Reglas + Qwen3, con posibles cambios de prioridad |
| F | Consenso entre D/E, abstención ante desacuerdos como hipótesis inicial |

Todos los brazos reciben las mismas predicciones y percentiles originales, definiciones, estados de validez, evidencia común y perfil terapéutico. A, D y E reciben además reglas de prioridad. D/E pueden modificar el orden baseline, con justificación de compromisos; F se compara también con dos inferencias del mismo modelo a presupuesto equivalente. Las medidas experimentales y los juicios expertos quedan ocultos durante las pruebas. No se elige todavía una forma definitiva de ranking.

Resultado primario propuesto: concordancia de preferencias moleculares con referencia independiente, informando cobertura, abstención y empate. Comparar cambios del híbrido respecto al baseline, incluyendo inversiones correctas e incorrectas, calidad interpretativa, riesgos omitidos, alucinaciones y coste. Ablaciones de valor/percentil, referencia global/específica, reglas, información redundante y tratamiento de regresiones físicamente inválidas. Validar estabilidad por semillas, permutación de campos y orden izquierda/derecha.

Construir cuatro referencias distintas:

1. Expertos ciegos, con rúbrica, preferencias y adjudicación, separando evaluación sobre las predicciones y sobre mediciones.
2. Datos experimentales independientes y compatibles (proyectos propios y fuentes públicas como OpenADMET, B3DB o PK de etiquetas), con control de solapamiento con entrenamiento, condiciones de ensayo, censura y referencia por perfil.
3. Repeticiones y perturbaciones controladas para consistencia.
4. Perfiles farmacológicos conocidos, curados mediante indicación, vía, localización, riesgos y evidencia de exposición, incluidos casos con limitaciones conocidas.

Diseñar conjunto de desarrollo y holdout por familias estructurales; comenzar con un piloto estratificado de 30 moléculas en desarrollo, con pares elegidos previamente, tres repeticiones por variante LLM y estimación posterior del tamaño final y del efecto relevante. Analizar diferencias pareadas, bootstrap agrupado y multiplicidad según protocolo preespecificado. El CSV FDA y la referencia DrugBank son recursos para evaluar fidelidad e interpretación de predicciones y para caracterización poblacional. El estatus aprobado no equivale a perfil ADMET óptimo.

## 10. Plan y decisiones pendientes

| Fase | Entregable y criterio de avance |
|---|---|
| 0 (actual) | Propuesta y catálogo inicial; discusión científica |
| 1 | Catálogo versionado, cierre de trazabilidad del snapshot, prueba de desnormalización y auditoría automatizada de CSV/referencia con tests |
| 2 | Perfil terapéutico, fichas de evidencia, reglas explícitas y baseline reproducible; revisar casos físicos, empates, ausentes y pesos |
| 3 | Cliente local, esquema JSON, caché, reanudación; prueba de inferencia real de cada modelo en mirmidon tras autorización |
| 4 | Ablación de seis brazos, decisiones comparativas, revisión experta e iteración de prompts/reglas sólo sobre desarrollo |
| 5 | Benchmark congelado; análisis estadístico, tiempos y evaluación de aportación LLM |
| 6 | Exportación estable e integración futura mediante adaptador del pipeline tras aprobación |

Decisiones pendientes antes de implementar metodología de ranking definitiva:

- Primer perfil terapéutico real (diana/PDB, indicación, vía, localización, BBB, régimen y exposición deseada).
- Definiciones de etiqueta/unidades y procedencia local, en particular Caco2, LD50, ClinTox y lipofilia; si las métricas del catálogo corresponden a los pesos actuales.
- Política de endpoints débiles, límites físicos y criterios críticos, anclajes y pesos acordados con expertos. Verificar los cinco modelos con referencia experimental y revisar censura y especie de los clearances.
- Referencia primaria compatible, estratos ATC útiles y criterio de tamaño/estabilidad; derechos de uso y publicación de DrugBank.
- Selección de la política de cambios de prioridad por LLM y agregación global sólo después de comparar decisiones de los seis brazos. Evaluar consenso a coste comparable.
- Panel, muestra y datos experimentales independientes disponibles.
- Prueba de inferencia real, opciones de servidor y rendimiento en GPU antes del procesamiento completo.

La implementación del código principal queda pendiente de la aprobación de esta propuesta.
