"""
Pipeline de inferencia del Ensemble_top3, compartido por la app Streamlit y
por los scripts de evaluación (p. ej. robustez ante datos faltantes).

Es el mismo camino que recorre una predicción real en la app:
  1. 8 variables derivadas calculadas desde las 32 crudas (con NaN), con los
     mismos valores por defecto de `add_clinical_features` (paso previo a MICE);
  2. imputador serializado (IterativeImputer + BayesianRidge, ajustado en train);
  3. escalador serializado;
  4. 3 clasificadores calibrados en cascada y promedio igual.

No modifica ni reentrena ningún artefacto.
"""
import numpy as np
import pandas as pd

from src.sepsis_model import FEATS_STRUCT, FE_COLS, add_clinical_features


def predict_from_raw(models: dict, df_raw: pd.DataFrame, features=None):
    """Predice p(muerte 28 d) para un DataFrame con las 32 variables crudas.

    Args:
        models:   dict con 'ensemble', 'mice', 'scaler' (y opcionalmente 'features').
        df_raw:   DataFrame con columnas FEATS_STRUCT (NaN = no ingresado).
        features: orden canónico de las 40 columnas; por defecto models['features'].

    Returns:
        dict con:
          'prob'       : np.ndarray (n,) probabilidad del ensemble
          'per_member' : dict {nombre: np.ndarray (n,)}
          'X_raw'      : np.ndarray (n, 40) antes de imputar (con NaN)
          'X_imp'      : np.ndarray (n, 40) imputado, en unidades clínicas
          'derived'    : DataFrame con las 8 derivadas calculadas antes de imputar
    """
    features = list(features or models["features"])
    row_struct = pd.DataFrame({f: df_raw[f] if f in df_raw.columns else np.nan
                               for f in FEATS_STRUCT}, index=df_raw.index)
    row_fe = add_clinical_features(row_struct)
    X_raw = row_fe[features].astype(float).values
    X_imp = models["mice"].transform(X_raw)
    X_scl = models["scaler"].transform(X_imp)
    ens = models["ensemble"]
    per_member = {name: np.asarray(p, dtype=float)
                  for name, p in ens.predict_proba_per_member(X_scl).items()}
    prob = np.asarray(ens.predict_proba(X_scl)[:, 1], dtype=float)
    derived = row_fe[[c for c in FE_COLS if c in row_fe.columns]]
    return {"prob": prob, "per_member": per_member,
            "X_raw": X_raw, "X_imp": X_imp, "derived": derived}
