# Pre-entrega 9: Construcción de un Pipeline de Preprocesamiento Robusto

## 📌 Descripción del Dataset y Problema
Este proyecto implementa un pipeline automatizado y reproducible con `scikit-learn` para predecir el abandono de clientes 
(`abandono`: `0` = activo, `1` = abandono) a partir de un dataset propio de e-commerce (`dataset_ventas_clientes.csv`, 20 registros).
-----------------------------------------------------------------------------------------------------------------------------------------------
### Variables del Dataset
* **Identificador:** `cliente_id` (excluido del entrenamiento).
* **Numéricas:** `edad`, `antiguedad_meses`, `monto_promedio_compra` (presentan valores faltantes y valores extremos).
* **Categóricas:** `ciudad`, `canal_preferido`, `segmento` (presentan valores faltantes).
* **Variable objetivo (`target`):** `abandono` (`0` o `1`).
------------------------------------------------------------------------------------------------------------------------------------------------
## ⚙️ Arquitectura del Pipeline
1. **División Train / Test previa:** Se realiza `train_test_split` antes de ajustar cualquier transformador para evitar **data leakage** 
(fuga de datos) y asegurar que las reglas de limpieza y escalado se aprendan únicamente sobre el conjunto de entrenamiento.
2. **Rama Numérica (`numeric_transformer`):**
   * `SimpleImputer(strategy="median")`: imputación robusta frente a valores extremos.
   * `StandardScaler()`: escalado estándar de variables numéricas.
3. **Rama Categórica (`categorical_transformer`):**
   * `SimpleImputer(strategy="most_frequent")`: imputación de valores faltantes con la categoría más frecuente.
   * `OneHotEncoder(handle_unknown="ignore")`: codificación binaria segura frente a categorías no vistas durante el entrenamiento.
4. **Integración y Modelo:** `ColumnTransformer` une ambas ramas en paralelo dentro de un `Pipeline` final conectado a `LogisticRegression`.
5. **Persistencia:** El pipeline entrenado se exporta mediante `joblib` en `pipeline_preprocesamiento.joblib`.
-----------------------------------------------------------------------------------------------------------------------------------------------------
## 🚀 Requisitos y Ejecución
1. Instala las dependencias necesarias:
   ```bash
   pip install pandas numpy scikit-learn joblib

2- Ejecuta el script desde la carpeta pre_entrega 9
python pipeline_preprocesamiento.py'''
