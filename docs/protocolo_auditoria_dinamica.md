# Protocolo reproducible de auditoría dinámica

Estado de fase 1: herramienta preparada, pendiente de ejecutar con autorización. No forma parte de la ejecución normal de ADMETInterpreter. Su propósito es verificar la transformación inversa y el ensamble histórico de las cinco regresiones auditadas, no entrenar, recalibrar o corregir el CSV.

## Preparación

1. Identificar el entorno exacto que generó el archivo (incluido Python, Chemprop, PyTorch, RDKit, Lightning y versiones del repositorio); recuperar su summary.json, hashes de checkpoints y referencia DrugBank si existen. Guardar comandos, arquitectura, versiones y hashes. Si no puede demostrarse la identidad del entorno histórico, la prueba servirá como reproducción aproximada y no como certificación del CSV.
2. Trabajar con los checkpoints y CSV originales en lectura. Verificar SHA256 con el informe de auditoría y no utilizar archivos de un modelo alternativo. La prueba debe usar una copia local autorizada de admet_ai_custom, sin alterar sus scripts.
3. Elegir hasta diez registros con SMILES válidos y valores originales documentados, incluyendo negativos, PPBR>100, positivos extremos, positivos ordinarios y algún control próximo a los límites de ensayo. Seleccionar explícitamente los números de registro de datos (primera fila de datos = 1, sin contar cabecera), no los números físicos de líneas con saltos internos. Las dos filas sin predicciones se estudian como control de ingestión y no se recalculan aquí.
4. Acordar tolerancias numéricas de comparación (absoluta/relativa) basadas en precisión de CSV, float32 y diferencias CPU/GPU. No constituyen límites farmacológicos. Registrar el criterio previamente.

## Ejecución futura autorizada

La herramienta `tools/probe_regression.py` requiere `--execute` explícito, utiliza solamente CPU y selecciona de forma aislada el ensamble de regresión. Importa ADMET-AI desde el checkout indicado, desactiva percentiles y descriptores durante la prueba e instala hooks temporales en los cinco predictores. No modifica los checkpoints ni las predicciones.

Ejemplo de sintaxis (sustituir rutas, números de registros y tolerancias por los valores acordados antes de ejecutar):

```bash
PYTHONDONTWRITEBYTECODE=1 python tools/probe_regression.py \
  --repo /ruta/admet_ai_custom \
  --models /ruta/admet_ai_custom/admet_ai/resources/models \
  --csv /ruta/FDA_predictions_admet_only.csv \
  --rows 1 2 3 \
  --atol 1e-5 --rtol 1e-5 \
  --output /ruta/nueva/auditoria_cpu.json --execute
```

La ruta de salida debe ser nueva. Las tolerancias mostradas son ilustrativas de una comparación numérica, se fijarán según la versión y precisión efectivas. No ejecutar en Lovelace ni usar GPU sin autorización. Si fuera necesario reproducir la precisión de GPU histórica, preparar un protocolo autorizado independiente.

## Resultados y controles

- Para cada checkpoint, capturar el tensor de salida de la FFN antes de desnormalizar, la media y escala guardadas y la salida posterior a UnscaleTransform. Verificar restaurado = raw × scale + mean en todas las tareas y registrar los cinco objetivos auditados.
- Reconstruir la media de los cinco miembros y compararla con ADMETModel.predict. Verificar orden de tareas y filas. Conservar los valores de controles y los hashes del archivo, modelos y módulo de inferencia.
- Comparar las cinco predicciones con los valores históricos del CSV sin sobrescribirlos. Una diferencia exige explicar versiones, estructura de entrada, orden o precisión numérica antes de atribuirla a un fallo de desnormalización.
- Como prueba secundaria posterior, recalcular manualmente percentiles utilizando la referencia original congelada, con scipy.stats.percentileofscore(kind="rank"), y comparar sólo con la pareja de percentiles original. La prueba actual desactiva percentiles para aislar las transformaciones; la infraestructura de referencia permite comprobarlos de forma independiente.
- Si las transformaciones coinciden y las salidas negativas persisten, la limitación es compatible con los modelos de regresión no restringidos. No aplicar una exponencial ni clipping.
- Si se detecta un error de transformación, documentar exactamente el punto, versión y alcance. Cualquier arreglo de los predictores pertenece a una fase distinta con autorización.

La ejecución normal de control de calidad no depende de esta prueba. Se mantendrá el estado de procedencia pendiente hasta completar la comparación dinámica.

## Actualización previa a fase 2A

Se revisó el run local de fase 1: la auditoría de calidad reprodujo 2.903 predicciones físicamente imposibles, pero no existe un informe de ejecución de probe_regression.py. La comprobación estática de pesos y escalas permanece vigente; la comprobación dinámica sigue pendiente. Mantener el experimento ADMET separado del servidor LLM y no utilizar ningún modelo LLM durante esa auditoría.

### Comando concreto para mirmidon (CPU, ejecución manual autorizada)

Las rutas ilustran los checkouts previstos; verificar la ubicación y el entorno original. El entorno de predicción documentado en admet_ai_custom/query.txt es admet_ai_v2, y debe coincidir con el entorno histórico antes de certificar una reproducción. Si no coincide, informar versiones efectivas como reproducción aproximada.

```bash
cd /LUSTRE/users/pvaras/ADMETInterpreter
mamba activate admet_ai_v2
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1
git -C /LUSTRE/users/pvaras/admet_ai_custom rev-parse HEAD
sha256sum /LUSTRE/users/pvaras/admet_ai_custom/results/FDA_predictions_admet_only.csv
sha256sum /LUSTRE/users/pvaras/admet_ai_custom/admet_ai/resources/models/admet_regression/model_*.pt
python -c 'import torch, chemprop, rdkit, lightning; print(torch.__version__, chemprop.__version__, rdkit.__version__, lightning.__version__)'
mkdir -p runs/phase2a_regression
CUDA_VISIBLE_DEVICES="" python tools/probe_regression.py \
  --repo /LUSTRE/users/pvaras/admet_ai_custom \
  --models /LUSTRE/users/pvaras/admet_ai_custom/admet_ai/resources/models \
  --csv /LUSTRE/users/pvaras/admet_ai_custom/results/FDA_predictions_admet_only.csv \
  --rows 1809 2265 1404 205 1576 889 2151 1456 115 \
  --atol 1e-4 --rtol 1e-5 \
  --output runs/phase2a_regression/inverse_cpu.json --execute
```

Los nueve registros incluyen valores físicamente válidos ordinarios, PPBR negativo o superior a 100, semivida y VDss negativos, clearance negativo, un valor cercano a 3 en clearance microsomal (1456) y una semivida alta físicamente posible de 374,43 h (115). El registro 586 sin predicciones no se recalcula. Las tolerancias propuestas corresponden a comparación numérica de float32/CPU frente a datos históricos; un resultado fuera de tolerancia es un hallazgo, no motivo de modificar las predicciones. La herramienta limita la ejecución a diez controles y CPU.

Para verificar también los percentiles de los cinco endpoints originales, utilizando la referencia DrugBank empaquetada sin excluir valores inválidos (reproducción del método histórico, separada del análisis condicional):

```bash
mamba activate admet_llm
python -m tools.audit_probe_report \
  --report runs/phase2a_regression/inverse_cpu.json \
  --csv /LUSTRE/users/pvaras/admet_ai_custom/results/FDA_predictions_admet_only.csv \
  --reference /LUSTRE/users/pvaras/admet_ai_custom/admet_ai/resources/data/drugbank_approved.csv \
  --output runs/phase2a_regression/review.json
```

review.json registra el resultado algebraico de la transformación inversa, el ensamble reconstruido, las coincidencias con las predicciones históricas y las diferencias de percentiles por endpoint, conservando las cifras originales. Revisar los hashes de referencia y fuente frente a la auditoría científica. No sustituir percentiles originales con este cálculo. El informe de auditoría dinámica es independiente del piloto LLM y no se ha generado todavía mediante una ejecución real.
