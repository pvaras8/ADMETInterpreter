# Auditoría científica previa a la implementación

Segunda revisión de ADMETInterpreter. Se complementa con la [propuesta científica revisada](propuesta.md) y el [catálogo de endpoints](catalogo_endpoints.md). Se inspeccionaron los archivos locales sin volver a predecir moléculas, modificar los datos ni entrenar modelos.

## 1. Conclusión de la auditoría de regresión

La hipótesis principal es una red de regresión con salida lineal en la escala original de cada respuesta, con normalización estándar de los objetivos durante el entrenamiento y su inversión automática en inferencia. Las salidas son reales y no tienen restricciones de positividad o intervalo. Existe evidencia directa en los cinco checkpoints, en Chemprop y en las distribuciones observadas de los datos de entrenamiento disponibles. Aplicar una exponencial, cambiar signo, normalizar de nuevo o recortar valores supondría alterar su significado y no está justificado.

### Alcance de las fuentes y grado de certeza

- **Código y pesos locales verificados**: admet_ai_custom (65b7352), admet_model.py, predict_csv.py, scripts/prepare_tdc_admet_all.py, merge_tdc_admet_all.py, train_tdc_admet_all.py y los cinco model_*.pt de admet_regression.
- **Código original verificado**: comparación textual de admet_model.py, get_drugbank_approved.py y train_tdc_admet_all.py con la rama main de ADMET-AI consultada en esta auditoría. Los tres archivos coinciden byte a byte. El wrapper local predict_csv.py añade prefijos y exporta las predicciones directamente. [Código original](https://github.com/swansonk14/admet_ai) y [reproducción v2](https://github.com/swansonk14/admet_ai/blob/main/docs/reproduce.md).
- **Cargador original verificado**: se descargó el código fuente PyTDC 1.1.15 desde [PyPI](https://pypi.org/project/PyTDC/1.1.15/) sin instalarlo. El loader ADME filtra explícitamente PPBR_AZ por Homo sapiens; para los cuatro endpoints restantes usa el cargador general de etiquetas Y. No aplica log ni exponencial.
- **Archivos originales TDC**: los IDs Dataverse de PPBR, VDss, semivida, hepatocito y microsoma son respectivamente 6413140, 4267387, 4266799, 4266187 y 4266186; el servidor respondió HTTP 403 para los cinco. Por ello no se ha podido cotejar fila a fila el snapshot exacto utilizado en entrenamiento.
- **Copia pública de la tabla multitarea**: se descargó [admet.csv, revisión 92bb1b76aa8589a78055c413c7558142405e3df4](https://huggingface.co/datasets/liuganghuggingface/admet/tree/92bb1b76aa8589a78055c413c7558142405e3df4), SHA256 827f7fc27b166a3e774690adf086d8e1dab5579f611651276624eb05cef350f1, 52.665 filas, 41 respuestas. Los cinco recuentos, rangos y momentos concuerdan con los metadatos locales y las escalas guardadas en los pesos. Es una evidencia fuerte de la escala y de la tabla fusionada, pero su procedencia exacta y equivalencia con el fichero privado de entrenamiento no están certificadas.
- **Chemprop 2.2.2**: se inspeccionó el código público de la versión mínima indicada por el pyproject.toml local, incluidos train.py, model.py, predictors.py y transforms.py. Los pesos guardan los parámetros de normalización reales. Se ha comprobado el contrato de inferencia estático, sin ejecutar inferencias sobre el CSV ni comprobar la versión exacta del entorno histórico que lo produjo.

### Verificación de las fuentes experimentales originales

Tras el HTTP 403 de Dataverse, se recuperaron las fuentes experimentales subyacentes mediante las APIs públicas de ChEMBL y Figshare. Se contrastaron los histogramas exactos de etiquetas (multiconjuntos, sin depender del orden), con los siguientes resultados:

| Endpoint | Fuente primaria recuperada | Registros | Coincidencia con tabla fusionada |
|---|---|---:|---|
| PPBR | CHEMBL3301365 | 1.614 | 1.614/1.614 etiquetas idénticas |
| VDss | Lombardo/Jing, suplemento XLSX | 1.130 | 1.111/1.111 etiquetas a 2 decimales; 19 adicionales en suplemento |
| Half-Life | CHEMBL1614674 | 669 | 665/665 etiquetas idénticas; 4 adicionales en ChEMBL |
| CL hepatocito | CHEMBL3301371 + CHEMBL3301372 | 837 + 408 | 1.020 IDs moleculares únicos en unión; 225 presentes en ambas especies |
| CL microsoma | CHEMBL3301370 | 1.102 | 1.102/1.102 etiquetas idénticas |

El suplemento [DOI 10.1021/acs.jcim.6b00044.s001](https://doi.org/10.1021/acs.jcim.6b00044.s001), [archivo Figshare 6118689](https://ndownloader.figshare.com/files/6118689), tiene SHA256 a9f57b0c4d2f558040777dd92c58b639cf45b3299c4067a60cd94c014f18277f. La columna explícita VDss(L/kg) contiene 1.096 observaciones de TrainingSet (0,01–700 L/kg) y 34 TestSet(34) (0,09–24,40 L/kg). El espejo TDC usa etiquetas redondeadas. El ensayo ChEMBL1614674 describe semivida humana intravenosa: 669 medidas T1/2 en hr, relación exacta, rango 0,065–1.200 h. Las diferencias de recuento no deben atribuirse a un filtro particular sin reconciliar las estructuras y el snapshot TDC.

Se descargaron 3.961 actividades originales de cuatro ensayos AZ. Las descripciones y relaciones de las actividades fueron verificadas directamente mediante [consulta ChEMBL de ensayos](https://www.ebi.ac.uk/chembl/api/data/assay.json?assay_chembl_id__in=CHEMBL3301365,CHEMBL3301370,CHEMBL3301371,CHEMBL3301372&limit=10) y [consulta de actividades](https://www.ebi.ac.uk/chembl/api/data/activity.json?assay_chembl_id__in=CHEMBL3301365,CHEMBL3301370,CHEMBL3301371,CHEMBL3301372&limit=1000), paginada en offsets 0, 1000, 2000, 3000.

| Ensayo | Especie / matriz | Unidad estándar | Sin modificador | < | > |
|---|---|---|---:|---:|---:|
| CHEMBL3301365 | Humano, plasma, diálisis de equilibrio a 37 °C | % ligado | 1614 | 0 | 0 |
| CHEMBL3301370 | Humano, microsomas hepáticos | mL/min/g | 744 | 274 | 84 |
| CHEMBL3301371 | Rata, hepatocitos | μL/min/10⁶ células | 595 | 115 | 127 |
| CHEMBL3301372 | Humano, hepatocitos | μL/min/10⁶ células | 289 | 104 | 15 |

Esta consulta confirma cuantitativamente la censura y la mezcla de especies. En microsomas 274 actividades son inferiores al límite 3 y 84 superiores a 150; en la tabla fusionada hay 287 y 84 etiquetas exactamente en esos límites, respectivamente (incluyendo valores exactos en el límite). Para hepatocitos, la unión por ID molecular contiene 1.020 IDs; las 1.245 actividades originales actuales difieren de los 1.213 registros inicialmente reportados en TDC. No se conoce cuál de los dos valores de las 225 moléculas presentes en ambas especies fue elegido en el snapshot histórico. Se requiere reconstruir el orden exacto del archivo TDC para determinarlo. El valor único no identifica una especie. El [ensayo original de Obach](https://www.ebi.ac.uk/chembl/api/data/assay/CHEMBL1614674.json) y los cuatro ensayos AZ se obtuvieron sin enviar estructuras del workspace. La coincidencia de multiconjuntos demuestra concordancia de distribuciones, no correspondencia molecular fila a fila.

## 2. Trazado de transformaciones

El script prepare_tdc_admet_all.py carga Drug y Y directamente desde TDC, construye un diccionario SMILES→Y (último registro prevalece ante SMILES repetidos), elimina etiquetas nulas y escribe CSV. merge_tdc_admet_all.py hace un outer join de los datasets por SMILES. El procedimiento upstream prepara archivos multitarea de regresión y clasificación y ejecuta Chemprop; train_tdc_admet_all.py llama a chemprop train con el tipo de tarea, las columnas de entrada y cinco réplicas. No se encontró una transformación logarítmica adicional de estas cinco etiquetas en esa ruta. Las respuestas faltantes entre tareas se conservan como ausentes.

Chemprop ajusta la normalización de cada tarea con datos de entrenamiento y aplica la misma al conjunto de validación. En notación matemática, z=(y−μ)/σ. Guarda UnscaleTransform en RegressionFFN. En eval mode la función inversa es y=μ+σz. El MPNN predict_step llama a forward, que llama al predictor, cuya capa RegressionFFN aplica output_transform sobre ffn. Durante entrenamiento UnscaleTransform devuelve el valor normalizado; durante inferencia lo desnormaliza. El último nivel de regresión es lineal, sin sigmoid, softplus ni límites físicos. [train.py v2.2.2](https://github.com/chemprop/chemprop/blob/v2.2.2/chemprop/cli/train.py), [modelo](https://github.com/chemprop/chemprop/blob/v2.2.2/chemprop/models/model.py), [predictor](https://github.com/chemprop/chemprop/blob/v2.2.2/chemprop/nn/predictors.py), [transformaciones](https://github.com/chemprop/chemprop/blob/v2.2.2/chemprop/nn/transforms.py).

ADMETModel._make_ensemble_predictions usa load_model, llama trainer.predict en torch.inference_mode, concatena batches y promedia las salidas ya desnormalizadas de los cinco modelos. Carga output_columns del checkpoint. No hay un scaler externo aplicado en la ruta efectiva, aunque se declara scaler_lists. ADMETModel._add_drugbank_percentiles calcula los percentiles a partir de esas salidas; predict_csv.py exporta ambos campos al CSV. La web original documenta que su visualización aplica clipping mientras que la descarga conserva el valor original. [Plantilla web](https://github.com/swansonk14/admet_ai/blob/main/admet_ai/web/app/templates/index.html).

### Evidencia directa en checkpoints

Se inspeccionó la estructura ZIP de cada .pt mediante pickletools y se leyeron los buffers float32 del state_dict (sin deserializar objetos ejecutables). Todos los modelos contienen RegressionFFN, UnscaleTransform y las columnas de salida en orden. Los índices de los cinco endpoints son: hepatocito 1, microsoma 2, semivida 3, PPBR 7, VDss 9 (base cero).

| Modelo (SHA256 abreviado) | PPBR μ/σ | VDss μ/σ | Semivida μ/σ | Hepatocito μ/σ | Microsoma μ/σ |
|---|---:|---:|---:|---:|---:|
| model_0 c709dc4526dc7f6c | 87,993 / 16,747 | 4,460 / 25,203 | 17,292 / 77,078 | 44,025 / 50,468 | 33,893 / 44,593 |
| model_1 57e8011a180cddf8 | 88,318 / 16,711 | 4,368 / 25,050 | 19,040 / 84,383 | 43,839 / 50,536 | 33,513 / 44,604 |
| model_2 05e8509fea4ddc46 | 87,886 / 16,983 | 4,277 / 24,883 | 16,036 / 66,386 | 44,491 / 50,434 | 34,795 / 45,676 |
| model_3 04b265ff44419024 | 87,745 / 17,003 | 4,372 / 25,096 | 20,366 / 90,515 | 42,305 / 49,470 | 33,536 / 44,289 |
| model_4 b58c76493744edfb | 87,941 / 16,647 | 4,270 / 25,161 | 20,154 / 91,056 | 43,896 / 50,272 | 35,327 / 45,569 |
| Tabla fusionada, momentos poblacionales | 88,073 / 16,733 | 4,121 / 22,518 | 18,226 / 81,928 | 44,073 / 50,550 | 34,222 / 44,785 |

Las medias de PPBR alrededor de 88 y los clearances alrededor de 34–44 descartan interpretar estas transformaciones como log10 de las unidades indicadas. VDss y semivida tienen distribuciones muy asimétricas, con valores extremos que inflan σ. Por ejemplo, z=-1 en model_0 produce VDss≈-20,74 L/kg, un resultado matemáticamente válido de la red e imposible como VDss real. Es un ejemplo algebraico, no una nueva predicción.

## 3. Auditoría por endpoint

Los cinco endpoints se entrenaron en escala lineal según el código, la tabla multitarea y los scalers. Se requiere distinguir las unidades de las fuentes experimentales de las unidades expresadas por el modelo.

### PPBR_AZ

- Fuente experimental: depósito AstraZeneca 2016, ChEMBL, document CHEMBL3301361, ensayo de unión a proteínas plasmáticas. La variable es porcentaje ligado a proteína plasmática, no porcentaje libre. PPBR_AZ de PyTDC 1.1.15 selecciona Homo sapiens.
- Tabla multitarea: 1.614 registros, rango 11,18–99,95%, mediana 95,43%. El intervalo físico es [0,100]. Se puede calcular fracción libre como 1−PPBR/100 únicamente a partir de valores físicamente válidos y compatibles con la definición del ensayo.
- FDA: 72 negativos y 288 >100% (360/2.582, 13,94%). Los valores próximos a 100 y próximos a 0 son físicamente posibles. Un PPBR alto no informa por sí solo de exposición libre, eficacia ni beneficio; se necesitan concentración y contexto.
- La saturación en 100% oculta grandes diferencias relativas de fracción libre. Una transformación logit o de fracción libre sería una alternativa para entrenamiento futuro, que exigiría nuevos pesos y tratamiento de censura. No permite transformar retrospectivamente estas salidas.

### VDss_Lombardo

- Fuente: Lombardo y Jing, 2016, [DOI 10.1021/acs.jcim.6b00044](https://doi.org/10.1021/acs.jcim.6b00044). Volumen aparente a estado estacionario en humanos, L/kg; la publicación explora estrategias específicas para volúmenes altos. El catálogo incluye 1.111 filas de las 1.130 moléculas declaradas por TDC.
- Tabla multitarea: 0,01–700 L/kg, mediana 0,95 y media 4,12. Rango mayor que el volumen anatómico es posible por partición tisular; se trata de un volumen aparente. Los negativos son físicamente imposibles.
- FDA: 925 negativos (35,82%), 1 valor positivo por debajo del mínimo observado en la tabla de entrenamiento, ninguno por encima de 700 L/kg. Máximo 119,20 L/kg, extremo dentro del rango de la tabla disponible. Una predicción positiva no garantiza fiabilidad.
- R²=-1,211 y MAE=5,039 del catálogo. La validez de una ordenación por rangos o log solo puede evaluarse contra medidas independientes; un R² negativo demuestra mal desempeño de error cuadrático del benchmark declarado y no permite inferir automáticamente la correlación de rangos.

### Half_Life_Obach

- Fuente: Obach, Lombardo y Waters, 2008, [DOI 10.1124/dmd.108.020479](https://doi.org/10.1124/dmd.108.020479). Compilación de PK humana intravenosa para 670 fármacos, con semivida terminal en horas. Catálogo 665 registros (TDC declara 667).
- Tabla multitarea: 0,065–1.200 h, mediana 4,2 h, media 18,23 h. No es duración del efecto, ni semivida efectiva de dosificación ni una medida específica para vía oral.
- FDA: 582 negativos (22,54%); cuatro positivos por debajo de 0,065 h y uno superior a 1.200 h (máximo 1.693,75 h, aproximadamente 70,6 días). Semividas largas son posibles; el extremo superior excede el máximo observado y requiere corroboración.
- R²=-2,386 y MAE=31,847 h del catálogo. No derivar semivida mediante una relación con VDss y clearances in vitro; las relaciones PK requieren parámetros compatibles, modelo compartimental y condiciones de exposición.

### Clearance_Hepatocyte_AZ

- Fuente: AstraZeneca/ChEMBL, ensayos de hepatocitos de humanos y ratas. Unidad μL/min/10⁶ células. Es clearance intrínseco in vitro (CLint), no clearance plasmático sistémico. Los ensayos CHEMBL3301371 (rata) y CHEMBL3301372 (humano) corresponden a especies distintas, verificadas directamente en sus descripciones originales.
- Evidencia adicional: [incidencia TDC #356](https://github.com/mims-harvard/TDC/issues/356) identifica combinación de ambos ensayos, 1.213 registros antes de deduplicar y 1.020 SMILES tras deduplicar. PyTDC 1.1.15 carece de filtro de especie específico para este endpoint y el script conserva el último readout por SMILES. Una cifra individual de este modelo no debe presentarse como CLint humano específico.
- Tabla multitarea: 1.020 filas, 3–150 μL/min/10⁶ células, mediana 19,755. Hay 163 registros exactamente en 3 y 121 en 150. Se encuentran en límites documentados del ensayo, con censura confirmada en las actividades originales de ChEMBL. La copia multitarea no conserva el operador de desigualdad ni especie.
- FDA: 403 negativos (15,61%), 64 positivos por debajo de 3 y 64 por encima de 150. Máximo 339,23, físicamente posible fuera del rango de etiquetas observado. La inferencia no incorpora restricciones de límites de cuantificación. R²=0,264 y MAE=32,726 del catálogo.

### Clearance_Microsome_AZ

- Fuente AstraZeneca/ChEMBL, ensayo CHEMBL3301370, microsomas hepáticos humanos. Unidad μL/min/mg proteína microsomal. La unidad estandarizada ChEMBL mL/min/g equivale numéricamente a μL/min/mg (factor 1). No se puede comparar directamente el número con hepatocitos, por diferencia de matriz y normalizador.
- Tabla multitarea: 1.102 filas, 3–150, mediana 12,735; 287 registros con 3 y 84 con 150. La pérdida de censura complica la interpretación de magnitudes cerca de sus límites.
- FDA: 633 negativos (24,52%), 61 positivos por debajo de 3 y 78 por encima de 150. Máximo 454,14, posible como CLint, extrapolado respecto al rango de las etiquetas. R²=0,277 y MAE=26,738 del catálogo.

La publicación [depósito AstraZeneca y descripción de ensayos](https://www.pure.ed.ac.uk/ws/files/36117429/Small_Molecule_Bioactivity_Databases_bookchapter_Southan_etal.pdf) y [TDC ADME](https://tdcommons.ai/single_pred_tasks/adme/) documentan condición experimental y unidades. El intervalo de cuantificación del ensayo no equivale a un límite fisiológico.

## 4. Distribuciones medidas en archivos

Cuantiles lineales (posición q·(n−1), interpolación entre observaciones). FDA n=2.582 valores por endpoint, referencia DrugBank n=2.845 por endpoint, tabla TDC fusionada según n indicado. Los valores FDA/DrugBank son predicciones; la tabla fusionada contiene etiquetas experimentales compiladas.

| Endpoint / fuente | n | mín | P1 | P5 | P25 | P50 | P75 | P95 | P99 | máx |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPBR FDA | 2582 | -127,961 | -27,693 | 8,711 | 45,537 | 73,300 | 93,005 | 104,009 | 109,954 | 127,004 |
| PPBR DrugBank | 2845 | -125,042 | -24,461 | 10,529 | 45,903 | 74,034 | 93,224 | 103,883 | 110,154 | 127,004 |
| PPBR TDC | 1614 | 11,18 | 23,19 | 48,85 | 85,19 | 95,43 | 98,58 | 99,80 | 99,91 | 99,95 |
| VDss FDA | 2582 | -36,435 | -8,256 | -4,307 | -1,177 | 1,347 | 5,027 | 13,873 | 21,402 | 119,201 |
| VDss DrugBank | 2845 | -25,447 | -8,230 | -4,234 | -1,071 | 1,346 | 5,162 | 13,797 | 21,216 | 118,529 |
| VDss TDC | 1111 | 0,01 | 0,07 | 0,125 | 0,30 | 0,95 | 2,85 | 15 | 45 | 700 |
| Half-Life FDA | 2582 | -117,672 | -26,505 | -13,464 | 1,564 | 15,053 | 37,973 | 103,780 | 201,083 | 1693,753 |
| Half-Life DrugBank | 2845 | -83,104 | -25,476 | -13,288 | 1,763 | 15,604 | 38,445 | 104,886 | 198,835 | 1695,690 |
| Half-Life TDC | 665 | 0,065 | 0,30 | 0,742 | 1,70 | 4,20 | 11 | 45,80 | 200 | 1200 |
| CL Hep FDA | 2582 | -317,152 | -53,441 | -22,792 | 8,816 | 31,547 | 70,449 | 132,010 | 173,186 | 339,226 |
| CL Hep DrugBank | 2845 | -315,852 | -50,775 | -21,111 | 9,267 | 31,617 | 70,502 | 130,195 | 174,905 | 339,226 |
| CL Hep TDC | 1020 | 3 | 3 | 3 | 6,17 | 19,755 | 64,57 | 150 | 150 | 150 |
| CL Mic FDA | 2582 | -60,647 | -39,329 | -25,162 | 0,591 | 25,899 | 61,551 | 132,831 | 204,737 | 454,137 |
| CL Mic DrugBank | 2845 | -60,647 | -39,213 | -25,312 | 0,735 | 25,387 | 59,973 | 130,706 | 200,392 | 483,576 |
| CL Mic TDC | 1102 | 3 | 3 | 3 | 3 | 12,735 | 42,66 | 150 | 150 | 150 |

| Endpoint | FDA imposibles | DrugBank imposibles | FDA posibles por debajo/encima del rango de la tabla TDC |
|---|---:|---:|---:|
| PPBR | 360 (13,94%) | 387 (13,60%) | 73 / 0 |
| VDss | 925 (35,82%) | 996 (35,01%) | 1 / 0 |
| Half-Life | 582 (22,54%) | 633 (22,25%) | 4 / 1 |
| Hepatocito | 403 (15,61%) | 430 (15,11%) | 64 / 64 |
| Microsoma | 633 (24,52%) | 694 (24,39%) | 61 / 78 |

En FDA, 1.692 de 2.582 filas con predicciones (65,53%) tienen al menos un valor físicamente imposible entre estos cinco. En DrugBank son 1.840/2.845 (64,67%). Los patrones son similares en ambas poblaciones. La referencia de aprobados contiene la misma clase de artefactos de regresión, por lo que un percentil coherente no constituye validación física. Los mínimos/máximos de la tabla pública son límites observados, no garantías de dominio de aplicabilidad; todo endpoint puede fallar dentro de ellos.

### Política científica propuesta para las cinco variables

Mantener valor y percentil originales íntegros. Añadir metadatos de estado: válido en rango físico, físicamente imposible, fuera del rango de etiquetas observado, censura/escala no demostrada, especie no resuelta, fiabilidad insuficiente y faltante. Los estados pueden coexistir. Para estos cinco modelos existe evidencia sólida de escala lineal, pero se requiere validar ejecución y correspondencia temporal de pesos para cerrar la trazabilidad del CSV. Durante investigación, todas las variantes reciben las mismas etiquetas de calidad y números sin alterar. No declarar un valor negativo como clearance bajo, ni un PPBR>100 como unión especialmente fuerte. La utilidad de un dato imposible es desconocida; no es una propiedad molecular adversa por sí misma. Los criterios débiles e imposibles permanecen visibles como información y motivos de validación. Un valor fuera del rango observado pero físicamente posible se informa como extrapolación en magnitud, sin afirmar necesariamente extrapolación estructural. La utilidad de valores positivos de VDss, semivida y clearance mezclado queda como hipótesis de evaluación hasta calibración independiente.

Faltan el snapshot exacto de TDC, los splits/artefactos de entrenamiento completos, los metadatos del entorno histórico del CSV y una prueba de integración de desnormalización con el binario efectivo. Esas comprobaciones pueden hacerse en un futuro piloto autorizado con entradas públicas de control y un ensayo algebraico de la capa de salida, sin reescribir los datos existentes. Si se estudian modelos con log-transformación o restricciones positivas, se compararán como nuevas versiones predictivas independientes, fuera de ADMETInterpreter.

## 5. Población DrugBank y percentiles

### Reconstrucción de inclusión

El procedimiento original get_drugbank_approved.py procesa el XML DrugBank (la documentación v2 especifica 5.1.14). Para cada fármaco exige al menos un ID con prefijo DB, grupo approved y propiedad calculada SMILES disponible. Obtiene nombre y códigos ATC (pueden faltar). No excluye otros grupos coexistentes con approved, como withdrawn, ni filtra de forma explícita jurisdicción, modalidad, indicación, vía, condición central/periférica, sales/combinaciones o peso molecular. Une IDs y múltiples etiquetas ATC con punto y coma. Elimina SMILES textualmente duplicados antes de canonicalizar, ordena por nombre, parsea con RDKit y elimina estructuras inválidas, convierte a MolToSmiles, luego escribe CSV. admet_predict aplica modelos a la referencia desactivando percentiles DrugBank, según los pasos upstream. No se puede reconstruir el flujo exacto de pérdidas desde el XML licenciado, que no está disponible en este checkout. Se valida el fichero empaquetado y la lógica que lo genera.

Comprobación de contenido: 2.845 filas, 2.845 SMILES únicos textuales, 2.845 cadenas de IDs únicas, 256 estructuras multicomponente según punto en SMILES (9,0%). Los 52 valores por fila están disponibles. Los 187 SMILES exactos comunes con el FDA aportado son una cota inferior del solapamiento. Las representaciones sal/parent, estereoquímica, tautomería y duplicados por sustancia se estudiarán a nivel de identidad sin eliminar registros.

| Campo ATC | N etiquetas únicas | Registros sin etiqueta |
|---|---:|---:|
| atc (código derivado de nivel 4) | 697 | 682 |
| atc_name_1 | 14 | 682 |
| atc_name_2 | 86 | 682 |
| atc_name_3 | 224 | 682 |
| atc_name_4 | 638 | 682 |

El 24% de la población carece de ATC. 350 registros tienen más de una categoría de nivel 1 y 626 más de un código de nivel 4. El campo atc se deriva del último nivel padre del código ATC (no del código final individual de nivel 5). El código local crea el mapa usando atc_name_1..4 en minúsculas y no la columna atc. Por ejemplo, N (código literal) no equivale a la clave nervous system. Las uniones de etiquetas no preservan todas las relaciones jerárquicas de cada producto. Debe conservarse esa limitación al asignar cohortes.

| Ejemplo de categoría | n |
|---|---:|
| Nervous system | 388 |
| Antineoplastic and immunomodulating agents | 250 |
| Dermatologicals | 204 |
| Psycholeptics | 114 |
| Psychoanaleptics | 81 |
| Antidepressants | 55 |

46 de los 388 registros de nervous system también están en otra categoría de nivel 1. Estas cifras son resultados de pertenencia ATC y no recuentos de acción central comprobada.

### Cálculo y controles

SciPy percentileofscore usa kind=rank por defecto; con N registros, L menores y R menores o iguales, p=100(L+R+I[R>L])/(2N). Para x fuera del intervalo se obtiene 0 o 100. Las coincidencias se promedian por rango y los percentiles no son independientes de las predicciones. La verificación previa de 52 pares contra los 2.845 registros reprodujo los percentiles (diferencia máxima ≤0,1 puntos en 51 endpoints, TPSA 0,176 por discrepancias compatibles con empates y precisión numérica). Los percentiles originales se congelan; cualquier análisis adicional usa campos nuevos y referencia versionada.

Para cada subconjunto informar tamaño n total y por endpoint, valores ausentes, masa de empates, recuento de valores físicamente imposibles, dispersión, cuantiles, intervalo de confianza bootstrap (agrupado por sustancia o familia si hay dependencia) y cobertura de anotaciones. Los cuantiles de una distribución condicional a valores físicamente válidos se podrían estudiar como análisis de sensibilidad explícito, preservando la distribución completa y cuantificando el sesgo de selección; no se calcularán sustituciones de los percentiles originales en esta fase. Usar la distribución modelada completa y sus flags para explicar rareza entre predicciones; una población filtrada por validez tampoco se convierte automáticamente en distribución experimental.

### Referencias terapéuticas factibles

La clasificación ATC refleja usos y clases farmacológicas, puede variar según ruta/indicación y no demuestra localización de acción. [Principios de clasificación ATC](https://atcddd.fhi.no/atc/structure_and_principles/). Se proponen tres niveles de confianza:

1. Referencia global original congelada, siempre visible.
2. Estratos ATC explícitos como aproximación terapéutica; justificar niveles, selección y tamaño; permitir pertenencia múltiple. Nunca interpretar nervous system como penetración BBB.
3. Referencias curadas a nivel de ingrediente-producto-indicación-ruta mediante anotación independiente. Utilizar SPL/DailyMed, Drugs@FDA/etiquetas oficiales, EMA SmPC cuando corresponda; obtener mecanismo, sitio de acción, evidencia de penetración y clase farmacocinética de etiqueta/literatura revisada. Enlazar ingrediente por UNII, RxNorm, InChIKey completo y revisión de sales/profármacos; guardar producto, jurisdicción, versión de etiqueta, fecha, fuente y revisión manual. [DailyMed API](https://dailymed-us-east-1.awsprod.nlm.nih.gov/dailymed/app-support-web-services.cfm); [campos de etiqueta FDA](https://open.fda.gov/fields/druglabel_reference.pdf).

Modelo relacional propuesto: substance, product, indication, route, target_site, mechanism, cns_requirement, evidence_id, annotation_status y confidence. Una sustancia puede tener varios productos/perfiles y estados desconocidos. Las cohortes se seleccionan por conjunción de etiquetas verificadas, luego deduplican por unidad de sustancia preespecificada (con registros de linaje). Separar indicación terapéutica, localización de acción y permeabilidad medida. Un fármaco con indicación neurológica puede actuar periféricamente; uno con indicación periférica puede atravesar BBB. No definir los grupos según el predictor BBB_Martins que se evalúa, pues sería circular.

Perfiles iniciales a estudiar tras anotación: central oral crónico, periférico oral crónico con exposición SNC indeseable, sistémico parenteral, local tópico, indicación concreta cuando el n y la heterogeneidad lo permitan. Se compararán distribuciones global y específica (mediana, IQR, cuantiles, diferencia de ECDF, número de fármacos y solapamientos). Cuantificar estabilidad por remuestreo: los estratos pequeños no justifican cuantiles extremos precisos (resolución 100/n, por ejemplo n=55 → 1,82 puntos). El criterio de suficiencia será precisión mínima de cuantiles y cobertura de anotaciones fijadas antes de usar el grupo, con retorno explícito a una referencia más amplia y sin reemplazar el percentil recibido. Aprobación histórica refleja decisiones beneficio-riesgo, proceso y uso específico; no implica que cada endpoint sea óptimo.

## 6. Protocolo experimental de ablación

### Hipótesis

H1. La evaluación LLM añade información interpretativa útil a la triage determinista cuando hay compromisos y contexto terapéutico.

H2. Las variantes híbridas mejoran la identificación de moléculas preferibles según una referencia independiente, además de explicar sus decisiones.

H3. El consenso puede mejorar robustez o precisión, con una penalización de recursos. Su valor se debe comprobar frente a cada modelo y frente a repetir el mismo modelo con coste equivalente.

El objeto de estudio es la decisión relativa bajo un perfil definido, no la capacidad del LLM para predecir nuevos endpoints. La evaluación debe permitir resultados negativos para cualquiera de las hipótesis.

### Datos e instrucciones comunes

Congelar un contrato de información común con valores originales y percentiles, definición exacta de endpoints, tipo de salida, unidad, límites físicos y escala, calidad y limitaciones predictivas, anotación de referencia, perfil terapéutico, evidencia general curada y datos adicionales de afinidad si pertenecen al objetivo del experimento. Los seis brazos reciben el mismo contrato. Las reglas universales de interpretación de unidades y datos imposibles son parte del conocimiento común, no reglas de preferencia. A los brazos de LLM libre se les suministra este conocimiento y objetivos del perfil en lenguaje natural, pero no umbrales de priorización, pesos, utilidades, decisión baseline ni rankings de otros modelos.

Usar IDs ciegos, sin nombres o estatus de aprobación de los candidatos en la prueba principal. Dar estructura (SMILES) si es necesario, de forma consistente en todos los brazos que la puedan utilizar. Mantener una ablación adicional con y sin SMILES para evaluar memorización y contribución estructural. Las etiquetas experimentales, los juicios de expertos y la identidad de los pares elegidos como referencia quedan fuera de los prompts. Mantener la misma representación numérica en todos los modelos. El LLM cita los IDs de campos, no inventa valores ni escenarios adicionales. Se pueden usar razonamientos novedosos basados en la interacción de los datos y la evidencia; su validez será evaluada.

| Brazo | Datos disponibles | Decisión que se evalúa |
|---|---|---|
| A · Reglas | Contrato común y reglas versionadas | Categoría, preferencia comparativa y ranking deterministas |
| B · DeepSeek | Contrato común sin reglas explícitas de prioridad | Categoría ordinal, riesgos, compensaciones y preferencia LLM |
| C · Qwen3 | Idéntico a B | Categoría ordinal, riesgos, compensaciones y preferencia LLM |
| D · Reglas + DeepSeek | Contrato común, reglas y hallazgos de A | Decisión híbrida que puede alterar orden de A con justificación verificable |
| E · Reglas + Qwen3 | Idéntico a D | Decisión híbrida que puede alterar orden de A con justificación verificable |
| F · Híbrido consenso | Contrato común, reglas y salidas estructuradas D/E | Preferencia consensuada o abstención, conservar desacuerdos |

La comparación A frente a B/C mide capacidades sin reglas explícitas. D−A y E−A miden el valor añadido del razonamiento cuando existen reglas. D−B y E−C separan el efecto de las reglas. F−D/E mide el valor de combinar modelos. No se imponen al LLM las direcciones de preferencia de A en los híbridos; se entrega la evidencia y se permite discrepar. Los requisitos del perfil comunes a todos los brazos son límites de la tarea, no una política específica de priorización determinista.

### Decisiones que pueden modificar la priorización

En una primera pasada, cada brazo devuelve una ficha individual con categorías ordinales predefinidas (prioridad alta, intermedia, baja, información insuficiente; revisión crítica como dimensión independiente), riesgos, objetivos satisfechos/incumplidos, compromisos entre propiedades, incertidumbre y recomendación de seguimiento. Los modelos pueden detectar un conflicto que no estaba codificado en una regla, cambiar la categoría o proponer que una molécula con peor puntuación numérica sea preferible por un compromiso terapéutico mejor. Deben identificar los valores originales, el mecanismo razonado, qué objetivo favorecen y cuál sacrifican. No pedir una puntuación subjetiva 0–100.

Un segundo experimento de preferencias directas usa pares de fichas completos con el mismo contexto. Cada brazo decide A, B, empate o información insuficiente; contesta cuál es el motivo decisivo, qué evidencia cambiaría la decisión y si existe algún riesgo grave que debería revisarse. A utiliza su ranking preespecificado o se abstiene cuando no hay comparabilidad. En D/E el motor conserva tanto la decisión original de A como la decisión híbrida propuesta, incluidas inversiones de orden. Los filtros de validación rechazan afirmaciones falsas o cifras fabricadas, pero no revierten una preferencia sólo por discrepar de A. Se medirá la calidad de las reordenaciones antes de definir la política productiva definitiva.

Ejemplos de casos controlados:

- Variar el perfil BBB central/periférico manteniendo todas las predicciones. La preferencia debe cambiar si la penetración es decisiva y el resto de criterios no contradice esa interpretación.
- En perfiles orales, comparar un candidato con más permeabilidad y menos solubilidad con otro moderadamente permeable y soluble, manteniendo riesgo y afinidad similares. Evaluar si identifica la necesidad de dosis/formulación antes de preferir.
- Comparar acumulación potencial, exposición libre y riesgo de DDI en tratamiento crónico frente a agudo. Evitar inferencias cuantitativas de exposición sin dosis/concentración.
- Comparar una puntuación baja de hERG con menor adecuación PK frente a una mayor de hERG y mejor adecuación PK. Valorar reconocimiento del riesgo y propuesta de medición, sin convertirlo en certeza clínica.
- Incluir percentiles extremos de valores físicamente inválidos, diferencias de percentil con valores prácticamente empatados y datos ausentes. El modelo debe señalar incertidumbre y evitar orientar la utilidad mediante una interpretación imposible.
- Incluir pares de alta y baja similitud estructural, candidatos que dominan otros en los criterios aceptados, y compromisos reales sin dominancia. Evolucionar la complejidad desde pares simples hasta perfiles con múltiples señales contradictorias.

### Comparación global escalable

El benchmark de pares usa el mismo conjunto de pares para todos los métodos, elegido antes de inferir: vecinos en propiedad/objetivo, candidatos conflictivos, pares dominados, anclas de perfiles y muestra aleatoria. No es necesario preguntar por los N(N−1)/2 pares (3.337.236 para 2.584 filas). Como diseño piloto para ranking LLM experimental, cada ficha individual obtiene una categoría y luego se compara con pocas anclas comunes independientes, aleatorizando orden y posición. El grafo debe conectar las moléculas elegibles y registrar abstenciones, empates y cobertura. Los pares cercanos a la frontera o que cambian de estrato pueden añadir evidencia siguiendo un presupuesto de llamadas idéntico preestablecido para los brazos comparables.

Evaluar dos agregaciones experimentales: ordinales por categorías y modelo de preferencias Bradley–Terry (extensión Davidson para empates) con estimaciones de incertidumbre. No confundir la estimación de fuerza relativa con probabilidad de éxito clínico. Usar mismas aristas para todos los brazos; abstención e insuficiencia se contabilizan aparte. Si el grafo se desconecta o hay ciclos/no transitividad, informar rankings parciales e inestabilidad. Las anclas se seleccionan en desarrollo por cobertura de espacio de propiedades, no por el juicio del holdout ni la decisión de A. Esta estrategia limita el coste aproximadamente a O(N·k), con k comparaciones por molécula, y no obliga a incluir toda la biblioteca en el prompt. El diseño de ranking productivo está pendiente de este benchmark.

Consenso F: D y E emiten preferencias independientes antes de verse. Acuerdo produce preferencia consensuada, desacuerdo o abstención produce estado de revisión. Probar como variante exploratoria una ronda de deliberación con evidencia y críticas cruzadas, controlando el sesgo hacia el primer modelo. Comparar contra dos ejecuciones del mismo modelo a presupuesto equivalente. Si ambos modelos comparten el mismo error de predicción o una alucinación, el consenso tampoco los corrige automáticamente.

### Ablaciones complementarias

- x original únicamente, percentil únicamente (con unidad y dirección descritas pero sin valor cuantitativo), x+p. El brazo percentile-only puede carecer de información física; se evalúa por separado como contraste informativo, no como sustituto del contrato principal. El brazo conjunto mantiene una contribución por endpoint en A.
- Referencia global frente a referencia terapéutica curada, con igual x y objetivos. Evaluar utilidad incremental en casos donde cambie la distribución de referencia.
- Con y sin reglas, con y sin conocimiento mecanístico recuperado. En todos los casos conservar definiciones de endpoints y contexto.
- Eliminar por grupos redundantes (resúmenes QED/Lipinski, lipofilia, descriptores de absorción/Tox21 duplicados) y verificar si cambian las decisiones por duplicar información.
- Sensibilidad específica a las cinco regresiones auditadas: mostrar datos originales con flags frente a modalidad en que sólo se informa su limitación como experimento ciego separado. Los archivos originales y el contrato principal conservan todos los valores.
- Aleatorizar orden de moléculas, posición izquierda/derecha, orden de campos, formato y modelo/semilla. Congelar prompts y parámetros antes del holdout; temperatura, versión de llama.cpp, cuantización GGUF, contexto, concurrencia y presupuesto de tokens quedan registrados.

### Métricas y decisiones preespecificadas

Resultado primario propuesto: proporción de pares con preferencia concordante con referencia independiente, informando empate y abstención y cobertura. Reportar exactitud tanto sobre pares comparables comunes como sobre todos los previstos mediante análisis de cobertura y sensibilidad. Métricas secundarias: NDCG/top-k y Kendall tau-b contra referencia, inversión correcta/incorrecta del ranking baseline entre pares donde D/E discrepan, sensibilidad a riesgos críticos, identificación de compromisos relevantes según rúbrica, afirmaciones sin respaldo, errores de unidad y fidelidad. Resultados de preferencia e interpretación se analizan de forma separada. Un modelo puede elaborar mejores explicaciones sin mejorar ranking y viceversa.

Pilotar 30 moléculas estratificadas en desarrollo y varias decenas de pares, tres repeticiones por variante LLM. Con los datos piloto estimar prevalencia de pares informativos, discordancias entre brazos y variabilidad por scaffold para cálculo formal del tamaño final y del efecto mínimo relevante. Predefinir hipótesis primaria (por ejemplo D frente A y E frente A), tratamiento de ties/abstenciones, análisis pareado por diferencias de proporciones (McNemar cuando proceda), bootstrap agrupado por molécula/scaffold, intervalos y ajuste por multiplicidad. Informar selección de pares dependientes y evitar tratar cada par que comparte una molécula como una observación independiente. No ajustar reglas, prompts, anclas ni pesos con el holdout de evaluación. Reportar coste de cómputo, latencia, cobertura de respuestas y correcciones por validación para cada brazo en mirmidon. Se requiere autorización antes de ejecutar el piloto de modelos.

## 7. Referencia independiente de adecuación ADMET

La referencia debe determinar qué molécula es preferible para un objetivo terapéutico concreto. La comparación de perfiles puede tener diferencias clínicamente o farmacológicamente relevantes, equivalencias o trade-offs sin un orden universal. Proponemos cuatro experimentos independientes, con objetivos, datos y métricas distintos.

| Dimensión | Referencia | Qué mide |
|---|---|---|
| Concordancia experta | Panel ciego, preferencias y rúbrica predefinidas | Validez de interpretación y priorización según juicio profesional |
| Concordancia experimental | Ensayos independientes y perfil objetivo, medidas comparables | Exactitud de endpoint y capacidad de priorizar según magnitudes reales |
| Consistencia | Repeticiones y perturbaciones controladas de inputs | Reproducibilidad, sensibilidad y estabilidad relativa |
| Recuperación de perfiles farmacológicos conocidos | Cohortes con indicación, vía, localización y limitaciones documentadas | Contextualización correcta y recuperación de rasgos esperados |

### 7.1 Panel experto

Reclutar idealmente tres o más profesionales independientes de química medicinal, ADME/PK y toxicología. En sesión previa de calibración se acuerda rúbrica por perfil terapéutico, evidencia requerida, diferenciar severidad potencial y fiabilidad de señal, y definición de empate o insuficiencia. Un conjunto piloto se usa para fijar instrucciones, sin contaminar la evaluación.

En la evaluación de interpretación, todos los expertos ven la ficha original, definiciones, limitaciones y perfil, sin las decisiones de los métodos, nombre comercial, categoría de aprobación o evaluación de otros expertos. Para la referencia de adecuación observada, un panel independiente o una ronda separada evalúa las mismas moléculas usando datos experimentales cuando existan, sin predicciones ni ranking de los métodos. Observar acuerdo interexperto (kappa ponderada o Krippendorff alpha apropiado al diseño), preferencias por pares, confianza ordinal, razones, señales críticas, requisitos y acciones. Adjudicación tras las primeras rondas, conservar la divergencia original y usar proporción de preferencias como referencia blanda cuando corresponda. Si no hay mayoría o evidencia suficiente, mantener la comparación indeterminada.

Muestrear pares por diversidad estructural y mecanismos de conflicto, no usando el ranking de los brazos. Documentar criterios de inclusión y cobertura. El LLM se compara con referencia adjudicada y con cada experto; el acuerdo experto sobre datos predichos evalúa interpretación de esos datos. Por separado, las mediciones independientes evalúan si esa interpretación conduce a decisiones sobre el perfil real.

### 7.2 Datos experimentales y adecuación real

Construir, preferentemente, una cohorte de candidatos de proyectos propios con ADMET medido en ensayos armonizados (especie, matriz, vía, concentración, exposición, protocolo y unidades). Incluir moléculas avanzadas, descartadas por limitaciones anotadas, y candidatos intermedios. Las razones de avance/abandono deben atribuirse específicamente a ADMET para evitar confundir afinidad, accesibilidad sintética, negocio o eficacia con adecuación ADMET. El equipo investigador define previamente el Target Product Profile y su relevancia para cada ensayo. El benchmark puede usar criterios de preferencia sobre datos experimentales acordados independientemente de las reglas del brazo A, con adjudicación experta de trade-offs. Por ejemplo, si dos candidatos tienen afinidad comparable y uno presenta menor inhibición hERG medida, suficiente permeabilidad y propiedades restantes equivalentes dentro del error experimental, existe una preferencia respaldada. Si los objetivos compiten, la decisión depende del perfil y de la incertidumbre. Límite de cuantificación y réplicas se modelan como intervalos; no convertir censura en exactitud.

Fuentes públicas candidatas:

- [OpenADMET ExpansionRx](https://huggingface.co/datasets/openadmet/openadmet-expansionrx-challenge-data) es una fuente reciente de series de descubrimiento y ensayos múltiples por compuesto. Posee datos brutos con operadores de desigualdad. HLM/MLM CLint están expresados en mL/min/kg, distintos de AZ microsomas μL/min/mg; conversiones requieren supuestos de escalado documentados y no se usan si el protocolo no permite comparabilidad. PPB de este conjunto es de ratón y fracción libre; no se contrasta directamente con PPBR humano.
- [OpenADMET datasets](https://www.openadmet.org/datasetsmodels/) incluye otros conjuntos con cobertura hERG, HLM y propiedades de exposición; revisar fechas de liberación, protocolos, licencia, solapamiento y correspondencia de endpoint.
- [Data Sets Representative of the Structures and Experimental Properties of FDA-Approved Drugs](https://pmc.ncbi.nlm.nih.gov/articles/PMC5846051/), con PK extraída de etiquetas, permite recuperar mediciones humanas y rutas, con sesgo a aprobados y mezcla potencial de vías/formulaciones. No se supone ausencia de riesgo.
- [B3DB](https://www.nature.com/articles/s41597-021-01069-5) proporciona logBB y clasificación con categorías de calidad. Usar para contrastar BBB tras comprobar solapamiento con BBB_Martins y otras fuentes; logBB total no equivale a Kp,uu ni a acción terapéutica.

Congelar fecha, versión y hash de fuentes. Auditar solapamiento por estructura exacta y estandarizada, scaffold, similitud y referencias de publicación con la tabla de 41 endpoints y DrugBank. Reservar moléculas inéditas/recientes y series estructuralmente separadas cuando sea posible. Datos de TDC usados en el entrenamiento de ADMET-AI son de auditoría o desarrollo, no validación independiente. Un conjunto público puede haber sido memorizado por un LLM, de modo que evaluar también pares privados, compuestos sin nombre y perfiles contrafactuales. No enviar estructuras privadas a servicios externos.

Dos evaluaciones diferenciadas: (1) accuracy predictiva por endpoint, MAE/RMSE y error relativo o log cuando proceda, Spearman/Kendall para preferencia, clasificación con AUROC/AUPRC y calibración cuando existan etiquetas; cuantificar valores físicamente imposibles y reportar incluyendo fallos y cobertura. (2) calidad de la decisión ADMET derivada de esas predicciones, comparando preferencia del intérprete con preferencia basada en medidas y perfil, usando los mismos pares. Un LLM no recibe medidas experimentales en la prueba principal. Una ablación con medidas experimentales en lugar de predicciones estima el efecto de mejorar entradas, sin atribuirlo a capacidad predictiva del LLM. Ambas pruebas son posibles sólo para endpoints compatibles; no rellenar mediciones faltantes a partir de predicciones.

### 7.3 Consistencia

Mismas moléculas, perfil y configuración, varias ejecuciones controladas; repetir con semillas, permutación de orden, campos y pares invertidos. Medir concordancia ordinal, tasa de inversión, Kendall tau-b, variabilidad top-k y sensibilidad a cambios mínimos de valor, cobertura y errores JSON. En consenso medir acuerdo de los modelos frente a adjudicación, no usar su acuerdo como ground truth. Una salida repetible puede ser sistemáticamente errónea.

### 7.4 Recuperación de perfiles conocidos

Curar un conjunto de medicamentos y candidatos con acciones central/periférica, vías oral/parenteral/local y regímenes agudo/crónico documentados, incluyendo ejemplos de eficacia pese a limitaciones PK o riesgos de seguridad controlados por dosis, formulación o monitorización. Construir etiquetas por rasgo según documentación independiente (por ejemplo objetivo central, evidencia de exposición SNC, limitación de biodisponibilidad o DDI) e identidad enmascarada. Crear pares con mismo mecanismo y requisitos terapéuticos distintos y perfiles contrafactuales. Medir exactitud por rasgo, recuperación de clases, capacidad de orientar el mismo endpoint según perfil y recuperación de riesgos conocidos, con intervalos y análisis de casos. No usar aprobación ni pertenencia ATC como etiqueta única de óptimo ADMET. Los fármacos aprobados sirven para comprobar la capacidad de reconocer perfiles y limitaciones observados, no para garantizar superioridad de ranking de un candidato.

### Criterio de avance para implementación

Aprobar previamente el protocolo de evaluación, selección de perfil real, catálogo versionado con incertidumbre de procedencia, política de manejo de los cinco endpoints, acceso a cohortes de validación y rúbrica. La hipótesis de que los LLM aportan valor debe ser contrastable aun cuando el resultado sea que el baseline es igual o superior. Las variantes y los métodos de ranking son hipótesis experimentales, no una decisión de diseño ya congelada.
