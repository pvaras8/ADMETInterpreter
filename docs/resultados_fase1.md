# Resultados de fase 1

## Entregables

- Paquete Python modular en src/admet_interpreter, pyproject.toml, CLI y configuración YAML con esquemas versionados.
- Catálogo JSON de 52 endpoints con metadatos de fuente, unidades, límites físicos, tipo, notas científicas, métricas declaradas y rangos auditados de las cinco regresiones.
- Ingesta CSV con preservación de registros y valores textuales, mapeo de columnas, validación de unidades declaradas y de valores, percentiles originales y alternativos, sin cálculos de deseabilidad.
- Perfil terapéutico estructurado; cliente HTTP local para llama-server, validación JSON, detección de respuestas truncadas/incorrectas, logging, caché y checkpoint individual en SQLite.
- Manifiesto de procedencia con hash del código, catálogo, configuración, CSV, referencias y poblaciones; plan de los seis brazos experimentales con contrato común y auditoría de identidad molecular.
- Protocolo y herramienta de diagnóstico dinámico CPU-only en [protocolo_auditoria_dinamica.md](protocolo_auditoria_dinamica.md), preparados sin ejecutar modelos ADMET.
- 24 tests locales aprobados (Python 3.11.7, PyYAML 6.0.1, jsonschema 4.19.2 y RDKit 2024.03.5; inferencia simulada DeepSeek y Qwen3). No se instalaron dependencias en Lovelace ni se utilizaron GPUs.

Pruebas incluyen catálogo, integridad de CSV, datos imposibles, tipos/unidades, cobertura fija, empates y percentiles alternativos, colisiones de encabezados, perfiles/configuración en preflight, validación JSON y restricción HTTP a loopback, caché entre runs, bypass explícito de caché para réplicas, reanudación tras error e interrupción, rechazo de resume con entradas modificadas, y planes experimentales/solapamiento.

## Ejecución real local de control de calidad

Run final: `runs/fda_phase1_final`. Se ejecutaron auditoría y reanudación del mismo run sin inferencia LLM, usando una referencia diagnóstica DrugBank condicional a valores físicamente válidos y validación SMILES con RDKit. Se comprobaron las 271.320 celdas originales (2.584×105) por igualdad textual y en el mismo orden. El CSV fuente conserva su SHA256 original 21a8b7237dc2f3c533cf9478c25cddb1c7ceaf05bfd316ae1b2156218474259a. El resultado contiene el CSV ampliado, detalles JSONL, resumen, manifiesto, configuración efectiva, logs y estado SQLite.

| Indicador | Resultado |
|---|---:|
| Registros de entrada y salida | 2.584 |
| Valores originales preservados | 271.320 |
| SMILES válidos en RDKit local | 2.582 |
| SMILES inválidos | 2 |
| Filas sin predicciones válidas | 2 |
| Filas con al menos una predicción físicamente imposible | 1.692 |
| Observaciones físicamente imposibles | 2.903 |
| Percentiles originales conservados en las 2.903 observaciones imposibles | 2.903 |
| Cobertura numérica válida media (52 endpoints esperados) | 97,762 % |
| Solicitudes LLM | 0 |

La cobertura media describe la disponibilidad numérica, sujeta al catálogo; los modelos débiles y las magnitudes estadísticamente extremas pueden seguir reportadas como físicamente posibles. No es una medida de precisión o calidad farmacológica.

| Endpoint | Físicamente imposibles | Válidos | Ausentes |
|---|---:|---:|---:|
| PPBR_AZ | 360 | 2.222 | 2 |
| VDss_Lombardo | 925 | 1.657 | 2 |
| Half_Life_Obach | 582 | 2.000 | 2 |
| Clearance_Hepatocyte_AZ | 403 | 2.179 | 2 |
| Clearance_Microsome_AZ | 633 | 1.949 | 2 |

Las 2.903 observaciones imposibles conservan su número y percentil original, y no reciben percentil alternativo individual. La fila completa y todas las propiedades adicionales se mantienen.

## Solapamiento poblacional

Identidades exactas y canonicalización RDKit isomérica (sin normalización de sales, tautómeros o estandarización parent):

| Poblaciones | SMILES textualmente coincidentes | SMILES canónicos coincidentes |
|---|---:|---:|
| FDA y DrugBank | 187 | 2.562 |
| FDA y espejo público TDC multitarea | 152 | 1.816 |
| DrugBank y espejo público TDC multitarea | 1.826 | 1.951 |

FDA tiene 2.582 SMILES canónicos únicos y 2 no resueltos; DrugBank 2.845, espejo TDC 52.511 únicos de 52.665 registros. El 99,23% de las identidades FDA válidas coincide con DrugBank; el 70,33% coincide con la copia pública TDC. Por ello estas poblaciones no son independientes por estructura. Los resultados se refieren a la copia pública TDC auditada, cuya equivalencia fila por fila con el snapshot histórico de entrenamiento aún no está certificada. La canonicalización tampoco cubre todas las posibles equivalencias de parent, tautómeros, isómeros o similitudes por scaffold; estos análisis se prepararon mediante los modos de identidad adicionales del lector.

El manifiesto contiene las comparaciones exactas, mientras que `population_overlap.canonical.json` contiene las comparaciones canónicas y hashes de claves compartidas. El espejo público de TDC usado en esta auditoría está descrito con su revisión y hash en [auditoria_cientifica.md](auditoria_cientifica.md); se consultó su copia temporal en /tmp/admet_audit_public/admet_mirror.csv. Para reproducir la comparación si la copia temporal desaparece, recuperar esa revisión y verificar su hash o iniciar un run nuevo con la ruta correspondiente. No se ha certificado independencia experimental ni seleccionado el holdout de la siguiente fase.

## Decisiones para fase 2

1. Cerrar mediante el piloto autorizado la comprobación dinámica de las cinco regresiones y verificar el entorno histórico. La prueba no se ha ejecutado.
2. Elegir perfil terapéutico real y fuentes de anotación para estratos terapéuticos. Las muestras incluidas en fase 1 no definen utilidad farmacológica.
3. Definir los criterios de comparación, evidencia, selección del conjunto experimental y rúbrica experta, manteniendo el denominador de cobertura común y la identificación molecular de los splits.
4. Resolver la identidad y solapamiento con los datos exactos de entrenamiento por endpoint, y reservar datos experimentales independientes antes de ajustar criterios o prompts.
5. Validar conectividad y capacidades reales de llama-server, formato de razonamiento y salida estructurada DeepSeek/Qwen3, revisión GGUF y presupuesto de inferencia. Las pruebas actuales emplean clientes simulados y no validan compatibilidad con el binario histórico.
6. Evaluar las seis variantes sobre casos compartidos en la fase de benchmark. Aún no se han definido utilidades, pesos, umbrales terapéuticos, agregación o ranking definitivo.
