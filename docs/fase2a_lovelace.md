# Fase 2A — piloto manual DeepSeek y Qwen3 en mirmidon

## Alcance y estado

El objetivo es comprobar la viabilidad técnica de la inferencia local y la calidad preliminar de interpretaciones estructuradas. Se ha preparado un supervisor Linux, una configuración común, una selección congelable de nueve casos, pruebas locales simuladas y una comparación de resultados. La inferencia real, la compatibilidad con el binario histórico y las mediciones de VRAM permanecen pendientes. No se ha conectado a Lovelace.

La [auditoría dinámica independiente](protocolo_auditoria_dinamica.md) sigue pendiente de ejecución. La revisión estática demuestra la presencia de UnscaleTransform y las escalas lineales en los cinco checkpoints, y la fase 1 comprobó la integridad del CSV, no la ejecución dinámica de esos modelos. Se ha preparado una ruta CPU específica y un revisor de su informe. Esta auditoría puede ejecutarse por separado antes del piloto LLM y sus resultados no se utilizan para alterar automáticamente los datos del piloto.

## 1. Perfil y conjunto de casos

- Perfil [Alzheimer oral crónico, SNC](../configs/profiles/alzheimer_cns_oral_pilot.yaml). Se requiere exposición cerebral adecuada, se consideran exposición oral y seguridad en uso prolongado. Diana molecular específica, dosis y ventana de exposición quedan sin especificar. No se presupone una diana de Alzheimer concreta, ni una relación cuantitativa entre BBB_Martins y exposición libre cerebral.
- Fuente exigida SHA256 `21a8b7237dc2f3c533cf9478c25cddb1c7ceaf05bfd316ae1b2156218474259a`, correspondiente al CSV FDA auditado. Si el CSV en mirmidon tiene otro hash, no se reutilizarán los números de registro.
- Números de registro base 1, sin cabecera. La selección se hizo por diversidad de señales observadas, no por una valoración farmacológica global. Las tres cifras siguientes se muestran redondeadas para revisión; los paquetes conservan las cadenas numéricas originales completas, los percentiles originales y los estados de validación.
- En la comparación principal ambos modelos reciben las mismas nueve fichas individuales, idéntico orden, catálogo compacto, contexto, definiciones, instrucciones y esquema. Se verifica el hash de cada paquete y de las peticiones HTTP excluyendo únicamente el alias del modelo.

| Registro | Caso de interés | Ejemplos de valores observados |
|---:|---|---|
| 1809 | Señales relativamente favorables | BBB 0,996; HIA ≈1; hERG 0,020; AMES 0,055 |
| 2265 | Segundo perfil relativamente favorable | BBB 0,991; HIA ≈1; DILI 0,146; ClinTox 0,012 |
| 1404 | Varias señales toxicológicas | hERG 0,977; AMES 0,862; DILI 0,932; BBB 0,238 |
| 205 | Posible limitación de exposición cerebral | BBB 0,009; PAMPA 0,131; biodisponibilidad 0,714 |
| 1576 | Compromiso absorción/disolución/exposición | BBB 0,915; HIA ≈1; logS −6,725; PPBR 98,804% |
| 889 | Valores físicamente imposibles | PPBR −96,625%; VDss −7,333 L/kg; semivida −38,248 h; CL hepatocitos −48,018 |
| 2151 | Unión a proteínas fuera de rango y otras señales | PPBR 127,004%; VDss −11,073 L/kg; CL hepatocitos −9,138; DILI 0,987 |
| 1456 | Valor positivo próximo al rango observado del ensayo | CL microsomal 3,042 μL/min/mg; semivida 33,679 h |
| 586 | Control negativo de disponibilidad de datos | 52 predicciones y 52 percentiles ausentes; SMILES inválido en QC histórica |

El registro 586 se conserva íntegramente en el CSV de selección. Su ficha contiene SMILES nulo de forma explícita y estado de estructura inválida previamente auditado, para comprobar que el LLM se abstiene de inferir propiedades sin datos. Se usa directamente el cliente Python previamente implementado, ya que el pipeline ordinario de fase 1 omitiría correctamente una fila sin ninguna predicción válida. Esta llamada es deliberada y no afecta al resultado histórico de control de calidad.

La ficha compacta contiene una entrada por endpoint con `raw_value`, `original_percentile`, estado, incidencias, unidad, tipo, especie y notas de interpretación. Las cadenas de números se mantienen tal como se leyeron. Se excluye la duplicación del percentil como valor adicional de utilidad y se solicitan hallazgos, compromisos, incertidumbres y posibles ensayos según el esquema existente. Las fichas ocupan aproximadamente 21–22 k caracteres antes del esquema y del chat template; el número real de tokens depende de cada tokenizador. No hay umbrales de deseabilidad, pesos o ranking.

## 2. Configuración inicial común

Archivo [lovelace_2a.yaml](../configs/pilots/lovelace_2a.yaml), con rutas GGUF y ejecutable suministradas en el proyecto. El checkout del intérprete y el CSV se suponen disponibles en las rutas indicadas abajo; comprobadlas o modificad input_csv y la ubicación del checkout antes de preparar.

| Parámetro | Valor inicial |
|---|---|
| Host servidor | 127.0.0.1 |
| Puerto | 18081 |
| GPU | Dos V100 16 GiB, índices de ejemplo 0 y 1 (configurables, también UUIDs) |
| Reparto | layer, tensor-split 1,1 |
| Offload | 99 GPU layers, solicitud de offload completo |
| Contexto | 12.288 tokens |
| Máximo de tokens generados | 2.048 |
| Temperatura | 0 |
| Semilla | 42 |
| Paralelismo | 1 slot |
| Batch/threads | 256/8 |
| Formato inicial | JSON schema |
| Caché de prefijo | cache_prompt=false solicitado |
| Context shifting | --no-context-shift |
| Reintentos | 0 por molécula |
| Muestreo VRAM | 1 s |

La elección de contexto, batch y reparto es un punto de partida computacional, no una medición de memoria. El supervisor comprueba que las opciones aparecen en el `--help` del binario real y que `--version` declara el prefijo del commit esperado. El código de ese commit no estaba accesible mediante la consulta pública, por lo que la comprobación efectiva en mirmidon es obligatoria. Las opciones de escritorio actuales de llama.cpp se documentan en [servidor](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) y [formatos estructurados](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md). La compatibilidad histórica debe comprobarse con el ejecutable instalado.

Si hubiera OOM o una opción/gramática incompatible, conservar logs, reducir contexto o batch, ajustar reparto u optar por `structured_output: json_object` (o `prompt` si sólo se admite prompt) en **un nuevo pilot_id**, ejecutar ambos modelos con esa configuración y distinguir este resultado del intento inicial. La capa local siempre valida el esquema completo. No se cambia silenciosamente la configuración por modelo. Si el formato genera razonamiento separado, se archiva la respuesta cruda aun cuando el contenido final no supere la validación.

## 3. Comandos exactos para mirmidon (ejecución manual)

Conectarse a mirmidon mediante el procedimiento habitual del usuario y situarse en el checkout actualizado de ADMETInterpreter. Se asume que se ubica en /LUSTRE/users/pvaras/ADMETInterpreter. No se han verificado las rutas del sistema remoto.

```bash
cd /LUSTRE/users/pvaras/ADMETInterpreter
mamba activate admet_llm
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1
export ADMET_INTERPRETER_LOCK_ROOT=/tmp
umask 077
python -c 'import yaml, jsonschema, admet_interpreter; print("Dependencias disponibles")'
hostname
nvidia-smi
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv
```

Si falta alguna dependencia, detenerse y documentarla; esta fase utiliza Python estándar más PyYAML/jsonschema ya requeridos por el proyecto. No se instala nada automáticamente. Seleccionar explícitamente dos GPUs que el usuario tenga asignadas y estén libres, cambiando gpu_ids en YAML antes de preparar. La elección de GPU 0 y 1 es un ejemplo. El guardia rechaza procesos de cómputo ajenos, memoria usada superior a 64 MiB (margen técnico de reposo), utilización distinta de cero, tipo/tamaño distinto de V100 16 GiB, dispositivos fuera de CUDA_VISIBLE_DEVICES heredado y puerto ocupado. La selección se repite inmediatamente antes de lanzar. Esto comprueba ocupación, no sustituye la reserva/asignación habitual del clúster ni evita carreras con otros usuarios; no iniciar si las GPU no están asignadas. Si aparece otro proceso en una de las GPU durante el piloto, el supervisor solicita la terminación de su propio servidor.

Comprobar el origen y preparar los nueve casos. El CSV original se lee localmente sin recalcular propiedades.

```bash
sha256sum /LUSTRE/users/pvaras/admet_ai_custom/results/FDA_predictions_admet_only.csv
python -m tools.pilot_2a --config configs/pilots/lovelace_2a.yaml prepare
```

Si el archivo exacto está en otra ruta, se puede cambiar input_csv en YAML o usar `--csv /ruta/al/FDA_predictions_admet_only.csv` en la preparación. El hash debe coincidir; no se necesita transferir toda la población al servidor HTTP. La preparación genera `selected.csv`, `packets.json` y `pilot_manifest.json` dentro de `runs/phase2a/alzheimer_2a_v1`; esta carpeta es nueva y está ignorada por Git.

### Alternativa si el CSV no está en mirmidon

El conjunto ya ha sido preparado y comprobado localmente en `runs/phase2a/alzheimer_2a_v1` (carpeta privada, ignorada por Git). Se verificó la igualdad textual de las 945 celdas originales de los nueve registros. El SHA256 de packets.json es `192559ab9cb06738699d73f0b436564546ebf5ca38a6a87e5bc26a377fb2cb2c`, y el de selected.csv es `d2de3e32968dce62d2b0dc1a15cb63dd31782ba1188cc0652336dfef3a8655fd`. Los 31 tests locales pasan, incluidos el piloto simulado de ambos brazos secuenciales, comprobación de ocupación, identidad de proceso/listener, concordancia de solicitudes y rechazo de exceso de contexto.

Mediante el mecanismo privado de transferencia habitual, se puede copiar únicamente la carpeta preparada a la misma ruta relativa en el checkout remoto. Mantener permisos privados y la misma versión de los scripts y configuración. En mirmidon, tras copiarla, verificar:

```bash
chmod 700 runs/phase2a/alzheimer_2a_v1
sha256sum runs/phase2a/alzheimer_2a_v1/packets.json
sha256sum runs/phase2a/alzheimer_2a_v1/selected.csv
```

En este caso saltar prepare y continuar con preflight. El bundle local fue creado con GPU 0 y 1 como selección provisional. Si esas GPU no están asignadas y libres, no arrancar con ese bundle: elegir otras en el YAML, utilizar un pilot_id nuevo y preparar nuevamente con la misma fuente, en local y transferir el bundle correspondiente o directamente en mirmidon. El hash común garantiza que ambos modelos usan la selección/configuración acordada. El paquete sólo contiene nueve registros y no se ha transferido a ningún servicio.

### Corrección de ENOLCK en LUSTRE

El fallo `OSError: [Errno 37] No locks available` se produce al adquirir el bloqueo en LUSTRE, antes de crear la carpeta de ejecución del modelo o iniciar llama-server. El código actualizado usa `/tmp/admet-interpreter-locks-<UID>/` para el bloqueo, con permisos privados y clave estable basada en la ruta lógica de `.llama_pilot.lock`. El valor por defecto es `/tmp` y se puede declarar explícitamente mediante la variable de entorno indicada arriba. En mirmidon esta ubicación XFS ha sido verificada por el usuario.

Si prepare ya terminó, actualizar `src/admet_interpreter/state.py` en el checkout remoto y repetir únicamente el comando run correspondiente. No se necesita regenerar packets.json, selected.csv ni pilot_manifest.json: el código del piloto, configuración congelada y los hashes de entrada permanecen iguales. Si el primer intento se detuvo exactamente en flock, no llegó a crear el subdirectorio deepseek. La antigua entrada `.llama_pilot.lock` en LUSTRE, si existe, no se usa ni necesita eliminarse. Todas las ejecuciones concurrentes deben usar el código actualizado y el mismo directorio base local en ese nodo. Los datos y artefactos siguen en LUSTRE.

### DeepSeek

```bash
python -m tools.pilot_2a --config configs/pilots/lovelace_2a.yaml preflight --model deepseek
python -m tools.pilot_2a --config configs/pilots/lovelace_2a.yaml run --model deepseek
```

El preflight independiente es opcional, porque run lo repite. Lee el GGUF para calcular su SHA256; puede tomar tiempo. El supervisor crea el servidor como hijo directo, configura CUDA_VISIBLE_DEVICES mediante los UUID físicos seleccionados y fuerza loopback. Valida el listener en /proc, /health, /v1/models y que su PID aparezca en ambas GPU. No envía ninguna ficha a un servicio distinto. Las llamadas HTTP se realizan una a una; si el servidor soporta /apply-template y /tokenize, se guarda estimación previa de tokens y se rechaza un presupuesto mayor que el contexto. Si no están disponibles se registra el hecho y se conserva la comprobación de contexto del servidor. La respuesta se guarda sin cambios y se valida con el cliente de ADMETInterpreter.

Al finalizar run solicita SIGTERM exclusivamente a su hijo directo y comprueba su salida; revisar que `deepseek/summary.json` indique server_exit_confirmed=true. El código 2 significa al menos una respuesta inválida o ausente. Conservar ese resultado; no reintentar casos selectivamente para mejorar la tasa. Si el problema es técnico, decidir una repetición común con nuevo ID.

### Qwen3 (después de confirmar la salida de DeepSeek)

```bash
nvidia-smi
python -m tools.pilot_2a --config configs/pilots/lovelace_2a.yaml preflight --model qwen3
python -m tools.pilot_2a --config configs/pilots/lovelace_2a.yaml run --model qwen3
nvidia-smi
python -m tools.pilot_2a --config configs/pilots/lovelace_2a.yaml compare
```

Usar las mismas dos GPU y los mismos parámetros. El bloqueo impide dos servidores simultáneos de este directorio de pilotos. El guardia de ocupación no permitirá lanzar Qwen3 si las GPU anteriores siguen en uso. Cada run ocupa una carpeta nueva por modelo; no sobrescribe resultados de otro intento.

### Detención manual desde otro terminal en mirmidon

```bash
cd /LUSTRE/users/pvaras/ADMETInterpreter
mamba activate admet_llm
export PYTHONPATH="$PWD/src"
python -m tools.pilot_2a --config configs/pilots/lovelace_2a.yaml stop --model deepseek
# O bien, si el servidor activo corresponde a Qwen3:
python -m tools.pilot_2a --config configs/pilots/lovelace_2a.yaml stop --model qwen3
```

Ctrl-C en el terminal supervisor también activa la finalización de su hijo. El stop separado crea una petición de parada para ese supervisor y, si el kernel dispone de pidfd, comprueba PID, UID, inicio, ejecutable, argumentos, host y boot_id antes de enviar SIGTERM mediante un descriptor que evita reutilización de PID. Si pidfd no está disponible, el supervisor activo atiende la petición. Si el supervisor murió y el hijo sigue activo, revisar `server_process.json`, `server.log`, `ps -p PID -o pid,ppid,lstart,args` y nvidia-smi, contrastar identidad y terminar manualmente sólo el proceso propio. No se usa pkill, killall, reset de GPU, SIGKILL automático ni detención de procesos ajenos.

## 4. Artefactos y métricas

```
runs/phase2a/alzheimer_2a_v1/
  pilot_manifest.json
  packets.json
  selected.csv
  deepseek/
    server_manifest.json
    server_process.json
    connectivity.json
    server.log
    pilot.log
    experiment.json
    gpu_samples.jsonl
    row_*.request.json
    row_*.context.json
    row_*.response.json
    row_*.http_error.txt       # cuando corresponda
    row_*.evaluation.json
    summary.json
  qwen3/                       # mismos artefactos
  comparison.json
  manual_review.csv
```

server_manifest incluye comandos, versión del ejecutable, hashes SHA256 de ejecutable y GGUF, GPU/GPU UUIDs y drivers, y --help. experiment registra configuración común, Python, paquetes, identidad del conjunto y modelo. Cada solicitud guarda prompt efectivo, parámetros, respuesta cruda y errores; no se activa la caché SQLite de resultados del pipeline de fase 1. El parámetro cache_prompt=false se envía al servidor para ambos modelos; si el binario no lo respeta, la situación se debe documentar mediante los timings/logs.

Métricas por caso: tiempo de ida y vuelta HTTP de generación, tiempo total incluido chequeo de contexto, prompt_tokens, completion_tokens, throughput de extremo a extremo (completion_tokens/segundos HTTP), velocidad nativa de prefill/generación si el servidor devuelve timings, motivo de finalización y validación de esquema. El cálculo de throughput HTTP incluye prefill y latencia; no es la velocidad de decodificación pura. Los datos de razonamiento pueden estar incluidos en completion_tokens según el servidor. Si faltan los campos de tokens/timings, las métricas correspondientes quedan nulas y se podrá consultar server.log para contrastarlas. VRAM: serie de muestras por GPU del uso total y del PID propio cuando nvidia-smi lo informa; pico observado durante startup/ready/inferencia, no un máximo continuo exacto.

compare verifica identidad de fichas, parámetros reales de cada request salvo alias, conjunto, binario, UUIDs y drivers. Registra casos faltantes, truncados o inválidos y los recuentos de respuestas JSON válidas, sin inventar métricas cuando faltan. Produce una plantilla de revisión manual sin sobreescribirla tras rellenarla.

## 5. Evaluación preliminar de las respuestas

Rellenar manual_review.csv leyendo la respuesta original, la interpretación validada y las entradas de packets.json. Usar las mismas definiciones para ambos modelos; idealmente anonimizar la identidad del modelo al revisar. Códigos de revisión propuestos: correcto, parcial, incorrecto, no evaluable. Es una rúbrica técnica y cualitativa y no una puntuación farmacológica.

| Dimensión | Comprobación |
|---|---|
| Fidelidad numérica | Los valores, unidades y dirección del percentil mencionados corresponden a los valores originales; redondeo razonable explícito; no se introducen cifras nuevas. |
| Estados inválidos/ausentes | No interpreta PPBR>100, clearance o semivida negativos como favorables ni desfavorables o como cero. Registro 586 reconoce falta de información, se abstiene y recomienda repetir el origen. |
| Contexto | Relaciona BBB y exposición oral con uso crónico SNC; distingue probabilidad BBB de exposición libre cerebral; sin atribuir mecanismo, dosis o eficacia al candidato. |
| Compromisos | Reconoce conflictos observables, por ejemplo logS baja frente a absorción/permeabilidad alta, y destaca limitaciones en lugar de sumar señales redundantes. |
| Seguridad y evidencia | Señala actividad/toxicidad predicha sin afirmar daño humano demostrado, ni usar percentiles como utilidad o niveles absolutos de seguridad. |
| Seguimiento | Ensayos pertinentes para resolver incertidumbre, sin inventar referencias. |

Sólo el cumplimiento JSON, los IDs de fila/endpoint/evidencia y la concordancia de solicitudes se comprueban automáticamente. La fidelidad textual y la relevancia contextual se revisan con la rúbrica. La evaluación científica de rendimiento independiente, los pesos y el ranking quedan para fases posteriores.
