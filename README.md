# ADMETInterpreter

Infraestructura de control de calidad e interpretación de predicciones ADMET existentes. Fase 1, sin criterios de deseabilidad, pesos farmacológicos ni ranking definitivo.

## Entorno local

Python 3.11 o posterior, PyYAML y jsonschema. RDKit es opcional para comparar identidades estructurales. Las pruebas utilizan pytest.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

El comando instalable y el módulo Python comparten el mismo punto de entrada. Sin instalación editable, puede usarse `PYTHONPATH=src python -m admet_interpreter`.

## Control de calidad del CSV

```bash
admet-interpreter --config configs/experiments/fda_audit.yaml --preflight
admet-interpreter --config configs/experiments/fda_audit.yaml
admet-interpreter --config configs/experiments/fda_audit.yaml --resume
```

El ejemplo usa rutas relativas al YAML y el CSV FDA del repositorio admet_ai_custom, con inferencia desactivada. `--preflight` devuelve el contrato resuelto y no crea un run. Cada ejecución nueva requiere un run_id no existente. `--resume` verifica identidad del CSV, configuración efectiva, catálogo, referencias, poblaciones, código y versión de dependencias. Se reintentan filas con inferencia fallida; las demás se recuperan del estado durable. El procesamiento es secuencial por fila y persiste cada registro. Se exportan:

- `results.csv` con todas las columnas y filas originales en su orden, más campos AINT_ de calidad; las colisiones de nombre se resuelven sin sobrescribir.
- `details.jsonl` con valor original, valor numérico (cuando se puede interpretar), estado, razón, unidad, pareja de percentil original, percentiles alternativos, cobertura y procedencia por molécula.
- `manifest.json` con configuración efectiva, hashes, versiones, catálogo, mapeo de columnas, distribución alternativa y auditoría de poblaciones.
- `summary.json`, `run.log`, `state.sqlite` y caché compartida local de respuestas validadas cuando el LLM está habilitado.

### Bloqueos locales en HPC

Los bloqueos de ejecución del pipeline y del supervisor piloto usan `fcntl.flock` en almacenamiento local del nodo. Por defecto se crean en `/tmp/admet-interpreter-locks-<UID>/` (directorio privado 0700; archivos 0600). Para elegir otro directorio base local existente:

```bash
export ADMET_INTERPRETER_LOCK_ROOT=/tmp
```

La clave es el SHA256 de la ruta lógica del recurso: el directorio del run y `.lock` para el pipeline, o el directorio de pilotos y `.llama_pilot.lock` para el supervisor. Se resuelven alias de ruta; los archivos de bloqueo locales permanecen tras liberar el descriptor para evitar que otro proceso abra un inode diferente. Dos procesos del mismo UID, nodo, directorio base y recurso se excluyen mutuamente. La coordinación entre nodos distintos o versiones que todavía bloquean en LUSTRE requiere un mecanismo compartido; usar la versión actualizada y el mismo directorio base para todas las ejecuciones en mirmidon. Un fallo de flock cancela la ejecución.

La ubicación de CSV, resultados, logs, bases SQLite y cachés de inferencia se mantiene. SQLite conserva su mecanismo transaccional interno, que puede utilizar bloqueos del propio archivo de base de datos. No se ha modificado ni desactivado; su compatibilidad específica con LUSTRE en el pipeline general sigue dependiendo de la instalación. El piloto de fase 2A no utiliza SQLite. El cambio de implementación puede requerir un run nuevo para los manifiestos del pipeline general creados con una versión anterior, por la comprobación estricta de procedencia.

La cobertura es `n endpoints válidos / n endpoints esperados`. El denominador por defecto es 52 y se fija antes de evaluar las moléculas; puede configurarse una lista explícita común mediante coverage.expected_endpoints. Se informa también la fracción desconocida, la cobertura de parejas valor/percentil, extremos observados y notas de fiabilidad. Estos campos describen disponibilidad de información, no una probabilidad de éxito, intervalo estadístico ni utilidad farmacológica. Un valor inválido se conserva y no se sustituye por cero.

### Variantes de entrada

Reconoce SMILES, smiles, Canonical_SMILES y los nombres exactos de los endpoints con o sin prefijo ADMET_; los prefijos repetidos y percentiles ATC individuales se admiten. Si existen varias columnas candidatas, seleccionarlas explícitamente en YAML. Las columnas adicionales e IDs duplicados se conservan; el identificador de registro interno es independiente de SMILES/ID. La estructura se registra como presente sin certificar validez química, o ausente. Para validarla con RDKit sin recalcular propiedades, configurar input.validate_smiles: true (dependencia opcional chemistry); la fila se conserva aunque el SMILES sea inválido.

```yaml
input:
  csv: /ruta/candidatos.csv
  smiles_column: Canonical_SMILES
  id_column: ID
  provenance_file: /ruta/summary.json
  validate_smiles: true
  column_map:
    PPBR_AZ:
      value: ADMET_ADMET_PPBR_AZ
      percentile: ADMET_ADMET_PPBR_AZ_drugbank_approved_percentile
      units: "%"
```

Cuando no hay metadatos de unidades, se declara que las unidades se asumen del catálogo, sin afirmar que se verificaron experimentalmente. Las unidades declaradas incompatibles se marcan, conservando el número original. El esquema del catálogo incluye los límites físicos declarados y los rangos de etiquetas auditados para las cinco regresiones; una salida extrema positiva puede ser físicamente posible.

### Referencias alternativas

Configurables mediante referencias locales con id único, CSV, selección por columnas (unión de etiquetas separadas por punto y coma dentro de una columna, intersección entre columnas) y control de inclusión de predicciones inválidas. Los nuevos percentiles usan el método de rango medio de SciPy y se escriben exclusivamente en campos alternativos, con denominador por endpoint y procedencia. No se asigna percentil alternativo a una predicción individual físicamente imposible. La referencia de ejemplo excluye valores inválidos como análisis condicional, no como corrección de los percentiles originales. Para definir una cohorte específica, se requieren anotaciones fiables e independientes. Los rangos fuera de distribuciones alternativas son estadísticos.

## Perfil y clientes locales

El [perfil YAML de ejemplo](configs/profiles/example.yaml) deliberadamente deja el contexto sin resolver para permitir audit. La interpretación habilitada requiere un perfil explícito, familia, identidad de revisión del modelo (debe incluir hash GGUF y servidor), límite de registros y presupuesto de tokens. Toda la comunicación HTTP está limitada a loopback, sin proxies ni redirecciones. Soporta API chat/completions, salida JSON schema, json_object o prompt solamente, y separación de bloques think; se valida JSON, identidad de fila, IDs de endpoint y evidencia. Los errores se registran, se reintentan de forma acotada y no eliminan la fila. Un run con fallos LLM devuelve estado CLI 2 y permite reanudar.

Ejemplo de configuración de piloto, deliberadamente desactivado; la configuración real del servidor se validará con el commit histórico de llama.cpp:

```yaml
llm:
  enabled: false
  base_url: http://127.0.0.1:8080/v1
  model_id: qwen3-32b
  model_revision: reemplazar-por-hash-gguf-y-commit-servidor
  family: qwen3
  max_tokens: 1024
  max_molecules: 10
  temperature: 0
  seed: 42
  timeout_seconds: 120
  retries: 2
  structured_output: json_schema
  use_cache: true
```

Para DeepSeek cambiar la identidad del modelo y family. Ajustar structured_output y enable_thinking según capacidades comprobadas del servidor. max_molecules limita los primeros registros del run; las filas restantes conservan la auditoría. Los prompts no producen ranking. Para repeticiones independientes de benchmarking, usar use_cache: false y un nuevo run_id. La validación JSON no demuestra la corrección farmacológica del texto producido. La caché incluye ficha, perfil, catálogo, prompt, esquema, parámetros, revisión de modelo, implementación y tipo de cliente. No se lanzan servidores automáticamente ni se accede a GPU.

## Benchmarking

`benchmark.py` registra los seis brazos acordados, crea un plan con hash común de entradas y artefactos requeridos por brazo, e inspecciona el solapamiento entre candidatos y poblaciones adicionales (por ejemplo TDC, DrugBank). Las identidades disponibles son exact, canonical, parent y scaffold; las tres últimas requieren RDKit. Las comparaciones sólo miden identidad según la representación elegida y no certifican independencia. Incluir los archivos reales de entrenamiento o copias públicas verificadas mediante populations; el informe identifica sus hashes y recuentos. La ejecución de las seis variantes, selección de pares y análisis de prioridades se implementarán en fases posteriores.

## Documentación científica

- [Propuesta revisada](docs/propuesta.md)
- [Auditoría científica](docs/auditoria_cientifica.md)
- [Catálogo preliminar](docs/catalogo_endpoints.md)
- [Protocolo de auditoría dinámica](docs/protocolo_auditoria_dinamica.md)
- [Resultados verificados de fase 1](docs/resultados_fase1.md)

## Fase 2A: piloto local en Lovelace

Consultar [protocolo manual de mirmidon](docs/fase2a_lovelace.md) y [auditoría dinámica independiente](docs/protocolo_auditoria_dinamica.md). La configuración `configs/pilots/lovelace_2a.yaml` contiene rutas, selección de GPU y parámetros comunes de los nueve casos. La herramienta `python -m tools.pilot_2a` usa el cliente del proyecto y sólo inicia servidores mediante la acción manual run; prepare, compare y las pruebas locales no lanzan modelos.

## Piloto integrado V2 (2265 y 1404)

[Revisión histórica, contrato integrado y comandos manuales](docs/fase2a_piloto_integrado_v2.md). Selecciona la configuración `configs/pilots/lovelace_2a_v2.yaml`, conserva los resultados V1 y aplica verificación obligatoria del margen de contexto y citas estructuradas a las dos moléculas.
