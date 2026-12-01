Pre-entrega 9: Construcción de un Pipeline de Preprocesamiento Robusto

Resumen del Trabajo Práctico

El presente trabajo práctico documenta el desarrollo de un flujo automatizado y reproducible con scikit-learn orientado a predecir el abandono de clientes (abandono, donde 0 representa un cliente activo y 1 un cliente que abandonó) a partir del archivo dataset_ventas_clientes.csv (compuesto por 20 registros y 8 columnas). El proyecto aborda el diseño de un preprocesador por tipo de dato, su integración con un modelo de clasificación, la validación sin fuga de datos y la persistencia del objeto entrenado para su reutilización en inferencia.

Estructura de Archivos del Proyecto

pipeline_preprocesamiento.py: Script principal en Python que ejecuta la carga y exploración inicial, la separación entre entrenamiento y prueba, la construcción del ColumnTransformer y el Pipeline, el cálculo de métricas, la inferencia sobre registros nuevos y la exportación del pipeline entrenado.

dataset_ventas_clientes.csv: Conjunto de datos de entrada con información de clientes de comercio electrónico.

.gitignore: Archivo de configuración para excluir archivos temporales o artefactos locales no deseados del control de versiones.

README.md: Documentación técnica del trabajo práctico, criterios de validación y guía de ejecución.

Desarrollo según los Puntos de la Consigna

1. Carga y Exploración de Datos

En el script se realiza la lectura del archivo dataset_ventas_clientes.csv mediante pandas y se inspeccionan las dimensiones del conjunto de datos (df.shape) junto con el recuento de valores faltantes por columna (df.isnull().sum()). Durante la exploración se identifica que cliente_id actúa como identificador y abandono es la variable objetivo, por lo que ambas se excluyen de la matriz de características predictoras (X). Asimismo, las variables explicativas se agrupan explícitamente en dos conjuntos:

Variables numéricas (numeric_features): edad, antiguedad_meses y monto_promedio_compra, las cuales presentan valores nulos y valores atípicos/extremos.

Variables categóricas (categorical_features): ciudad, canal_preferido y segmento, las cuales también registran valores faltantes.

2. Definición de Transformadores (ColumnTransformer)

Para tratar cada tipo de variable de forma diferenciada y reproducible, se define un ColumnTransformer que aplica dos sub-pipelines en paralelo:

Rama numérica (numeric_transformer): Encadena SimpleImputer(strategy="median") para completar valores faltantes mediante la mediana (elección robusta frente a valores extremos) seguida de StandardScaler() para estandarizar las escalas de las variables numéricas.

Rama categórica (categorical_transformer): Encadena SimpleImputer(strategy="most_frequent") para imputar nulos con la moda de cada columna seguida de OneHotEncoder(handle_unknown="ignore"), garantizando que categorías desconocidas durante la prueba o inferencia no interrumpan la transformación.

3. Ensamblaje del Pipeline con Estimador

El objeto ColumnTransformer (preprocessor) se integra dentro de un Pipeline principal (full_pipeline) junto con un estimador de clasificación (LogisticRegression(random_state=42)). De este modo, el preprocesamiento y el modelo quedan encapsulados en una única unidad coherente tanto para entrenar como para predecir.

4. División Train / Test, Prevención de Data Leakage y Métricas

Con el fin de evitar fuga de datos (data leakage), la partición mediante train_test_split (test_size=0.25, random_state=42, stratify=y) se ejecuta antes de ajustar cualquier transformador o estimador. El ajuste (full_pipeline.fit(X_train, y_train)) se realiza exclusivamente sobre X_train e y_train, y posteriormente se evalúa sobre X_test calculando accuracy_score y un classification_report. Adicionalmente, se verifica el comportamiento de .predict() sobre un DataFrame de nuevos clientes que incluye valores nulos y una categoría no presente en el entrenamiento ("Bilbao").

5. Persistencia del Pipeline con joblib

Una vez entrenado full_pipeline, el código exporta el objeto completo mediante joblib.dump(full_pipeline, "pipeline_preprocesamiento.joblib"), dejando disponible el pipeline serializado para futuras tareas de inferencia sin repetir el entrenamiento.

Instrucciones de Ejecución

Ejecución en Google Colab

Abrir un notebook nuevo en Google Colab (.ipynb).

En el panel lateral Archivos, subir dataset_ventas_clientes.csv y pipeline_preprocesamiento.py desde la carpeta del trabajo práctico.

Ejecutar en una celda de código:

!pip install -q pandas numpy scikit-learn joblib
!python pipeline_preprocesamiento.py


(Como alternativa, es posible copiar el contenido de pipeline_preprocesamiento.py dentro de una celda de código y ejecutarlo directamente).

Ejecución en Terminal Local

Instalar las dependencias requeridas:

pip install pandas numpy scikit-learn joblib


Posicionarse dentro de la carpeta del proyecto (donde residen el script y el CSV) y correr:

python pipeline_preprocesamiento.py


Evidencia Verificable de Ejecución

Al ejecutar pipeline_preprocesamiento.py con dataset_ventas_clientes.csv en el mismo directorio, se obtiene la siguiente salida en consola y se genera el archivo pipeline_preprocesamiento.joblib:

Dimensiones del dataset: (20, 8)

Valores nulos por columna:
 cliente_id               0
edad                     2
antiguedad_meses         0
monto_promedio_compra    2
ciudad                   2
canal_preferido          1
segmento                 1
abandono                 0
dtype: int64

Accuracy en Test: 1.00

Reporte de clasificación:
              precision    recall  f1-score   support

           0       1.00      1.00      1.00         3
           1       1.00      1.00      1.00         2

    accuracy                           1.00         5
   macro avg       1.00      1.00      1.00         5
weighted avg       1.00      1.00      1.00         5

Predicciones sobre nuevos clientes: [1 0]

Pipeline exportado correctamente en 'pipeline_preprocesamiento.joblib'.


Observación técnica: Dado que el conjunto de datos cuenta con 20 registros en total (5 observaciones en el subconjunto de prueba), un accuracy de 1.00 en test debe interpretarse en el contexto del tamaño reducido de la muestra y no como una medida definitiva de generalización sobre datos reales de mayor escala.
