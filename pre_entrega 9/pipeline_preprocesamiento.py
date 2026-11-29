import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def main():
    # 1. Carga y exploración inicial del dataset propio
    df = pd.read_csv("dataset_ventas_clientes.csv")
    print("Dimensiones del dataset:", df.shape)
    print("\nValores nulos por columna:\n", df.isnull().sum())

    # Separar variables predictoras (X) y objetivo (y), excluyendo el ID
    X = df.drop(columns=["cliente_id", "abandono"])
    y = df["abandono"]

    numeric_features = ["edad", "antiguedad_meses", "monto_promedio_compra"]
    categorical_features = ["ciudad", "canal_preferido", "segmento"]

    # 2. Definición de transformadores por tipo de variable
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    # 3. Ensamblaje del Pipeline final con el estimador
    full_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(random_state=42))
    ])

    # 4. División Train / Test ANTES de ajustar cualquier parámetro (evita data leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    full_pipeline.fit(X_train, y_train)

    # Validación y reporte de métricas en test
    y_pred = full_pipeline.predict(X_test)
    print(f"\nAccuracy en Test: {accuracy_score(y_test, y_pred):.2f}")
    print("\nReporte de clasificación:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Prueba de .predict() sobre nuevos registros (con nulos y categoría nueva)
    nuevos_clientes = pd.DataFrame({
        "edad": [26, np.nan],
        "antiguedad_meses": [3, 32],
        "monto_promedio_compra": [90.0, 750.0],
        "ciudad": ["Bilbao", "Madrid"],
        "canal_preferido": ["App", np.nan],
        "segmento": ["Bronce", "Oro"]
    })
    predicciones = full_pipeline.predict(nuevos_clientes)
    print("Predicciones sobre nuevos clientes:", predicciones)

    # 5. Persistencia del pipeline entrenado con joblib
    output_model = "pipeline_preprocesamiento.joblib"
    joblib.dump(full_pipeline, output_model)
    print(f"\nPipeline exportado correctamente en '{output_model}'.")


if __name__ == "__main__":
    main()
