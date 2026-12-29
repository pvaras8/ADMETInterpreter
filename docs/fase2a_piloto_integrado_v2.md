# Fase 2A — segundo piloto de interpretación integrada

## 1. Revisión de resultados históricos

Se revisaron las cuatro respuestas completas como archivos HTTP (todas con salida de generación truncada), las peticiones y evaluaciones de runs/phase2a/alzheimer_2a_v1. También existe una petición/contexto para el registro 1576 sin una respuesta disponible en los archivos recibidos. Los artefactos originales se han conservado.

| Registro | Tokens entrada medidos | Tokens generación | Tokens/s decodificación nativa | Motivo de término | Campos observation iniciados |
|---:|---:|---:|---:|---|---:|
| 1809 | 7868 | 2048 | 27,557 | length | 12 |
| 2265 | 7874 | 2048 | 27,569 | length | 18 |
| 1404 | 7937 | 2048 | 27,550 | length | 11 |
| 205 | 8018 | 2048 | 27,502 | length | 8 |

Media de velocidad nativa, 27,545 tokens/s. Ninguna de las cuatro interpretaciones finales constituye un JSON completo y ninguna alcanzó los campos tradeoffs o recommended_experiments. Los cuatro contextos cabían con el presupuesto histórico, de modo que la causa registrada es el límite de generación, no un desbordamiento de contexto. El razonamiento del modelo inicia una revisión endpoint por endpoint, y la respuesta sigue ese orden. Además, expresiones como ventana ideal de lipofilia o logP adecuado para SNC en los casos 2265 y 1404 no están justificadas como criterios universales por la información suministrada. La evaluación científica de las respuestas parciales queda limitada por ello. El registro derivado historical_deepseek_review.json conserva hashes, métricas y conteos de las cuatro respuestas, sin alterar los originales.

## 2. Contrato integrado versión 2

El prompt integrado se define en src/admet_interpreter/llm.py y el esquema nuevo en src/admet_interpreter/resources/interpretation_v2.schema.json. La versión anterior se conserva para el lector/cliente histórico; el piloto nuevo selecciona explícitamente interpretation_version: 2.

- 5–7 hallazgos ordenados por absorción, penetración cerebral, distribución, metabolismo, eliminación y toxicidad (normalmente seis, no repetir un área antes de cubrir las demás).
- 2–3 compromisos con al menos dos endpoints distintos. Explicar el conflicto y la incertidumbre sin sumar puntuaciones ni decidir un ranking.
- 2–4 recomendaciones experimentales prospectivas, vinculadas a IDs de endpoints, y limitaciones relevantes.
- En cada hallazgo y compromiso, citar los valores originales decisivos mediante campos estructurados. No recorrer la tabla individualmente ni repetir cifras en la prosa. Usar una frase breve por observación e incertidumbre.
- Cada cita distingue explícitamente clasificación (classification_score), regresión (regression_prediction), descriptor calculado (calculated_descriptor) o rango percentil (drugbank_percentile). Incluye ID, valor textual, unidad y estado. El percentil es opcional, contextual y debe acompañar el valor original del mismo endpoint. No se suministran medidas experimentales. El campo unit de las citas de percentil es literalmente percentile para distinguirlo de una magnitud porcentual.
- Mantener limitaciones de calidad de los endpoints utilizados y agrupar en el apartado limitations los registros inválidos o ausentes. No usar éstos como señal favorable/desfavorable en hallazgos o compromisos. Tratar predicciones como señales condicionadas por el modelo y su especie/matriz/etiqueta, no como certeza clínica.

Validación automática: esquema JSON, identidad de fila, número de elementos, áreas ordenadas, IDs citados y de los ensayos, tipo de dato, unidad, estado y valor. Se exige igualdad decimal con el texto fuente (se aceptan representaciones numéricamente idénticas, no redondeos). Los compromisos deben citar endpoints distintos; las citas inválidas sólo se aceptan como limitación, los percentiles en hallazgos requieren su valor original, y las advertencias de calidad de endpoints citados deben quedar vinculadas a una limitación. Se rechazan numerales sueltos en prosa (excepto identificadores de ensayo conocidos) para obligar a que las magnitudes cuantitativas se citen a través del contrato validable. Esta es una comprobación lexical y estructurada, no una prueba de veracidad de cualquier frase ni de razonamiento farmacológico. Revisar manualmente las inferencias, las unidades implícitas en el lenguaje, los identificadores mencionados sólo en prosa, las posibles cantidades escritas con letras y el reconocimiento efectivo de las limitaciones científicas.

El razonamiento queda archivado en row_*.reasoning.json, incluso cuando la respuesta es truncada o inválida si el servidor suministra el campo. La interpretación final sólo aparece como row_*.interpretation.json tras validación correcta. Se conservan también el cuerpo HTTP original, la petición, contexto, evaluación y errores; no se intenta completar ni arreglar silenciosamente un JSON incompleto. La plantilla manual_review.csv permite revisar fidelidad conceptual, contextualización y pertinencia de los ensayos.

## 3. Compactación y presupuesto de contexto

El paquete local conserva las 52 filas originales por molécula, sus textos numéricos, estados, flags, unidades, especies, tipo, significado, notas de calidad, perfil y cobertura. En la petición V2 se reutilizan las definiciones exactamente iguales mediante un índice base cero y se expresan los datos en una tabla con nombres de columna declarados una única vez. No se reducen decimales, no se filtran endpoints ni se convierten percentiles. Se suprimen repeticiones de claves y del encargo por molécula; el mandato integrado reside en el sistema. Las pruebas reconstruyen cada entrada a partir de la tabla y las definiciones para comprobar la conservación.

Configuración común: contexto 12.288, generación máxima 4.096, margen técnico mínimo 512 tokens, temperatura 0, semilla 42, slot único, resto de parámetros de servidor iguales a V1. Los 4.096 incluyen el razonamiento generado cuando el servidor lo contabiliza dentro de completion_tokens.

| Registro | Caracteres mensaje usuario V1 | V2 | Caracteres totales de mensajes V1 | V2 | Reducción total |
|---:|---:|---:|---:|---:|---:|
| 2265 | 21571 | 10913 | 24299 | 16439 | 32,35 % |
| 1404 | 21673 | 11015 | 24401 | 16541 | 32,21 % |

Los caracteres no son tokens. El cálculo local orientativo usa la ratio tokens/caracteres medida por DeepSeek en cada petición V1 y la multiplica por el tamaño nuevo. No es una tokenización real y no certifica el contexto de Qwen3.

| Registro | Tokens entrada V1 medidos | Entrada V2 estimada | Margen V2 tras 4096 estimado |
|---:|---:|---:|---:|
| 2265 | 7874 | 5327 | 2865 |
| 1404 | 7937 | 5380 | 2812 |

Con las peticiones antiguas y los 4096 tokens sólo quedarían 318 y 255 tokens respectivamente, menos del margen acordado. Para el piloto V2, **antes de enviar cada petición de cada modelo** se consulta el chat template y tokenizador reales del servidor y se exige prompt_tokens + 4096 + 512 ≤ 12288 (prompt ≤ 7680). Si no es posible verificar el contexto o no cabe, se registra el error y no se envía la solicitud de generación. La evaluación archiva asimismo los prompt_tokens efectivos cuando llegan en usage, el margen real y su comprobación. El límite de 300 segundos HTTP se mantiene, con una referencia puramente técnica de unos 149 segundos de decodificación para 4096 tokens al rendimiento observado de DeepSeek, más prefill y latencia; Qwen3 debe medirse.

## 4. Dos casos contrastantes

| Registro | Contraste que se evaluará |
|---:|---|
| 2265 | MW 152,237 Da, logP ~2,402; HIA alta y BBB 0,991; hERG 0,125, AMES 0,049 y DILI 0,146 como señales predichas relativamente menores. Evaluar incertidumbre de exposición, metabolismo y seguridad crónica. |
| 1404 | MW 784,888 Da, logP ~4,189, HBA 14; HIA alta frente a BBB 0,238, PPBR 99,448%; hERG 0,977, AMES 0,862 y DILI 0,932. Evaluar tensión entre absorción predicha, tamaño/polaridad, acceso SNC, exposición libre y señales de toxicidad. |

Ambos tienen 52 valores físicamente válidos en el CSV según el control de calidad; esto no acredita exactitud de las predicciones. Se mantienen las advertencias individuales de calidad y no se convierten estos contrastes en una comparación de eficacia o adecuación definitiva.

## 5. Ejecución manual en mirmidon

No se ha conectado ni ejecutado ningún proceso en Lovelace. El nuevo piloto ha sido preparado localmente en runs/phase2a/alzheimer_2a_v2_integrated. Contiene los dos paquetes completos, CSV seleccionado, manifiesto, revisión histórica y estimación de contexto offline. La carpeta V1 permanece intacta. Copiar/sincronizar el código actualizado, incluyendo el nuevo recurso JSON y configuración; mantener todos los resultados en LUSTRE.

```bash
cd /LUSTRE/users/pvaras/ADMETInterpreter
mamba activate admet_llm
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1
export ADMET_INTERPRETER_LOCK_ROOT=/tmp
umask 077
nvidia-smi
```

[Configuración V2](../configs/pilots/lovelace_2a_v2.yaml): GPU 0 y 1 son las opciones del YAML anterior; usar las dos GPU realmente asignadas y libres, idénticas para DeepSeek y Qwen3. Si se cambian, hacerlo antes de preparar y mantenerlas para ambos modelos. Las rutas y modelos son las del piloto anterior.

Preparar remotamente a partir del mismo CSV (se verifica SHA256), o transferir de forma privada la carpeta local preparada si el YAML coincide y omitir prepare cuando ya exista el bundle. El piloto V2 tiene un ID/directorio distintos. Si se modifica el YAML congelado más adelante, crear un ID nuevo.

```bash
python -m tools.pilot_2a --config configs/pilots/lovelace_2a_v2.yaml prepare

python -m tools.pilot_2a --config configs/pilots/lovelace_2a_v2.yaml run --model deepseek

nvidia-smi
python -m tools.pilot_2a --config configs/pilots/lovelace_2a_v2.yaml run --model qwen3

python -m tools.pilot_2a --config configs/pilots/lovelace_2a_v2.yaml compare
```

El supervisor realiza el preflight de GPU/servidor, mantiene la exclusión mutua local y detiene su propio servidor. Si una generación termina por length o incumple una cita, queda registrada como fallo; no se hacen reintentos selectivos. Para repetir con otra gramática, contexto o presupuesto, usar un nuevo pilot_id y aplicar la misma configuración a ambos modelos. El esquema se solicita al servidor mediante json_schema, como V1; si el binario histórico rechaza restricciones del esquema, documentar el error y evaluar json_object en otro piloto común (la validación local completa permanece activa).

compare comprueba los hashes comunes, parámetros, GPU y peticiones reales, y produce comparación entre DeepSeek y Qwen3 y revisión manual. Si están disponibles las respuestas originales DeepSeek de los dos registros en la carpeta V1, agrega sus métricas históricas en una sección aparte. El contraste V1/V2 cambia simultáneamente estructura del prompt, formato y presupuesto de generación; no identifica causalmente cuál de los cambios explica la diferencia. No es un ranking ni una evaluación científica independiente.

## 6. Verificaciones locales

48 tests aprobados, incluyendo conservación de la tabla, validación de IDs, tipos, unidades, estados y valores citados, límites de hallazgos, manejo de datos inválidos y advertencias, rechazo de numerales en prosa y percentiles sin valor original, validación de los dos brazos mediante servidor/cliente simulados, registro separado de razonamiento en respuestas válidas o truncadas, y bloqueo de generación ante contexto no comprobable o margen insuficiente. Se han preparado exactamente los dos registros 2265 y 1404. Ninguna inferencia nueva ha sido ejecutada en un LLM real.
