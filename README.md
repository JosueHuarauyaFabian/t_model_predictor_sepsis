# Predicción de mortalidad a 28 días en sepsis con Machine Learning

Proyecto de tesis · **Universidad Peruana Cayetano Heredia (UPCH)** — Facultad de
Ciencias e Ingeniería.

---

## Sobre el proyecto

La **sepsis** es una de las principales causas de mortalidad en las unidades de
cuidados intensivos (UCI). Identificar tempranamente a los pacientes con mayor
riesgo de fallecer permite priorizar recursos y decisiones terapéuticas.

Este trabajo desarrolla un **modelo de aprendizaje automático** que estima la
**probabilidad de muerte a 28 días** en pacientes con sepsis, a partir de
variables clínicas y de laboratorio. Como el modelo usa la **estancia total en
UCI** (dato conocido recién al alta), su resultado es una **evaluación
retrospectiva**, no una alerta al ingreso; sin esa variable el AUC baja de 0.900
a 0.883. Es un estudio de factibilidad (fase 1 / estadio 1 del marco de la OMS)
sobre datos de un solo centro, sin validación externa. El proyecto replica y extiende el estudio de
**Zhang et al. (2024)**, evaluando además el subgrupo de pacientes con
**síndrome de disfunción cerebral aguda (SAD)** —delirium/encefalopatía
detectada con CAM-ICU—, un grupo asociado a peor pronóstico.

El resultado se entrega en dos formas:

1. Un **modelo predictivo** entrenado y calibrado (`Ensemble_top3`).
2. Una **aplicación web interactiva** (Streamlit, bilingüe español/inglés) que
   permite ingresar los datos de un paciente y obtener su probabilidad de
   mortalidad estimada, pensada como herramienta de apoyo exploratorio.

> ⚠️ Herramienta de investigación con fines académicos. **No es un dispositivo
> médico** ni sustituye el juicio clínico profesional.

---

## Resultados principales

El modelo se entrenó sobre una cohorte de **12 564 pacientes** con sepsis
extraída de MIMIC-IV v3.1 (prevalencia de muerte a 28 días = **14.3 %**).

### Selección de la cohorte

![Flujograma de selección de cohorte](artifacts/figuras_conceptuales_v11/flujograma_seleccion_cohorte.png)

### Comparación de modelos

| Modelo | AUC (test) | IC 95 % | Sensibilidad | Especificidad | Calibración (HL p) |
|---|---|---|---|---|---|
| **Ensemble_top3** ✅ | **0.900** | [0.883 – 0.918] | 0.836 | 0.797 | 0.62 (buena) |
| Stacking_top3 | 0.907 | [0.889 – 0.924] | 0.889 | 0.750 | 0.00 (deficiente) |
| LightGBM | 0.894 | — | — | — | — |
| XGBoost | 0.892 | — | — | — | — |
| ExtraTrees | 0.885 | — | — | — | — |

Aunque el *Stacking_top3* obtuvo un AUC ligeramente superior, su **calibración
era deficiente** (la probabilidad predicha no reflejaba el riesgo real). Se
eligió como modelo final el **`Ensemble_top3`**: cruza el 90 % de AUC, está
**bien calibrado** (test de Hosmer-Lemeshow p = 0.62) y es más ligero.

Sensibilidad y especificidad corresponden al umbral de Youden **0.1475**, fijado
en el conjunto de calibración (n = 1 885) y aplicado al de prueba; para los demás
modelos el umbral sale de su propia curva en prueba (exploratorio).

### Hallazgo del subgrupo SAD

Los pacientes con disfunción cerebral aguda (SAD+, n = 5 213) presentaron una
mortalidad del **23.0 %**, frente al **8.1 %** de los pacientes sin ella
(SAD−, n = 7 351) — un riesgo **2.8× mayor**.

![Composición del subgrupo SAD](artifacts/figuras_conceptuales_v11/figura_3_1_composicion_sad.png)

### Interpretabilidad (SHAP)

Las variables de mayor impacto en la predicción fueron la **edad**, los **días
de estancia en UCI**, la **saturación de O₂** y la razón **BUN/albúmina**.

*SHAP summary del modelo final (Ensemble_top3):*

![SHAP summary del Ensemble](artifacts/figuras_conceptuales_v11/figura_4_6_shap_summary_ensemble.png)

*SHAP summary del componente XGBoost del ensemble:*

![SHAP summary de XGBoost](artifacts/figuras_conceptuales_v11/figura_4_5_shap_summary_xgboost.png)

*Explicación individual de una predicción (SHAP waterfall):*

![SHAP waterfall](artifacts/figuras_conceptuales_v11/figura_4_7_shap_waterfall.png)

---

## Arquitectura del sistema

El sistema sigue una arquitectura por capas (metodología CRISP-DM), desde la
extracción de datos hasta el despliegue:

![Arquitectura del sistema](artifacts/figuras_conceptuales_v11/figura_arquitectura_sistema.png)

1. **Datos** — extracción desde **MIMIC-IV v3.1** (módulos ICU, HOSP y NOTE) vía
   SQL en Google BigQuery.
2. **Preprocesamiento** — construcción de la cohorte (criterios de inclusión y
   exclusión), imputación de valores faltantes (MICE), normalización
   (StandardScaler) e ingeniería de 8 variables clínicas derivadas. En paralelo,
   las notas clínicas se procesan con embeddings BioBERT reducidos por PCA.
3. **Modelado** — entrenamiento y comparación de múltiples algoritmos;
   optimización de hiperparámetros con Optuna; construcción del ensemble final.
4. **Evaluación** — AUC-ROC con intervalos de confianza por *bootstrap*,
   sensibilidad/especificidad, coeficiente Kappa, *Brier score*, test de
   calibración de Hosmer-Lemeshow e interpretabilidad con SHAP.
5. **Despliegue** — serialización del modelo (`joblib`) y aplicación web
   en Streamlit.

*Metodología CRISP-DM aplicada al proyecto:*

![Metodología CRISP-DM](artifacts/figuras_conceptuales_v11/figura_3_2_crisp_dm.png)

---

## Marco de evaluación

Las métricas de desempeño se interpretan sobre las siguientes escalas
conceptuales utilizadas en el documento de tesis:

*Curva ROC y significado del AUC:*

![Curva ROC conceptual](artifacts/figuras_conceptuales_v11/figura_3_5_roc_conceptual.png)

*Escala de interpretación del coeficiente Kappa de Cohen:*

![Escala de interpretación de Kappa](artifacts/figuras_conceptuales_v11/figura_3_6_escala_kappa.png)

*Ciclo de la OMS para modelos de IA en salud — guía el monitoreo posterior al
despliegue:*

![Ciclo OMS de modelos en salud](artifacts/figuras_conceptuales_v11/figura_3_7_ciclo_oms.png)

---

## Selección de variables y reducción dimensional

La importancia relativa de las variables estructurales se exploró con un
Random Forest de referencia (índice de Gini):

![Importancia Gini RF-200](artifacts/figuras_conceptuales_v11/figura_importancia_gini_rf200.png)

Para las notas clínicas se aplicó PCA sobre los embeddings BioBERT. La curva de
codo (*scree plot*) y la varianza acumulada justificaron el número de
componentes retenidos:

*Scree plot (autovalores por componente):*

![Scree plot PCA](artifacts/figuras_conceptuales_v11/figura_pca_scree.png)

*Varianza explicada acumulada:*

![Varianza acumulada PCA](artifacts/figuras_conceptuales_v11/figura_pca_varianza_acumulada.png)

---

## ¿Cómo funciona la predicción?

Cuando se ingresan los datos de un paciente, la app aplica el pipeline del
modelo final (**`Ensemble_top3`**):

```
Variables clínicas ingresadas
        │
        ▼
1. Ingeniería de variables → se calculan 8 razones clínicas derivadas
                              (índice de shock, BUN/albúmina, Edad×SOFA, ...)
        ▼
2. Imputación (MICE)        → las variables no ingresadas se estiman a partir
                              de las correlaciones aprendidas en la cohorte
        ▼
3. Normalización            → StandardScaler
        ▼
4. Tres modelos base        → XGBoost, LightGBM y ExtraTrees predicen por
                              separado; cada uno calibrado en cascada
                              (Platt + isotónica)
        ▼
5. Ensemble                 → se promedian las 3 probabilidades calibradas
        ▼
6. Umbral                  → se indica si P queda por encima o por debajo
                              del umbral de Youden (0.1475)
```

La app muestra siempre la **probabilidad estimada de muerte a 28 días**, con su
categoría de riesgo, su lectura en frecuencia natural ("de cada 100 pacientes
similares…") y el rango entre los tres clasificadores; no da un veredicto
determinista. El modelo trabaja con **40 variables**: 32 clínicas estructurales
+ 8 derivadas.

Gracias al imputador, la app acepta **datos incompletos** (mínimo las 5
variables obligatorias), pero el desempeño cae con la proporción imputada: con
solo esas 5 variables el AUC fue **0.726** y la calibración dejó de ser aceptable
(prueba de robustez, sección 4.6.4 de la tesis). Por eso la app muestra cuántas
variables se imputaron, sus valores estimados y una advertencia graduada
(informativa hasta 30 %, precaución por encima de 30 %, alerta desde 70 %).

La pestaña 5 contiene una **demostración por palabras clave, no validada**: busca
38 palabras clave en la nota clínica traducida al inglés. No usa BioBERT ni forma
parte del modelo final; en la tesis, BioBERT no mejoró el desempeño
(DeLong p = 0.547).

---

## Tecnologías utilizadas

- **Lenguaje:** Python 3.11
- **Datos:** MIMIC-IV v3.1 · SQL en Google BigQuery
- **Manipulación de datos:** pandas, NumPy
- **Machine Learning:** scikit-learn, XGBoost, LightGBM, CatBoost
- **Optimización de hiperparámetros:** Optuna
- **Balanceo de clases:** imbalanced-learn (SMOTE)
- **Interpretabilidad:** SHAP
- **NLP de notas clínicas:** BioBERT (embeddings) + PCA
- **Visualización:** Matplotlib
- **Aplicación web:** Streamlit
- **Serialización del modelo:** joblib
- **Traducción de notas (ES→EN):** deep-translator (Google Translate)

Las versiones exactas están fijadas en [`requirements.txt`](requirements.txt).

---

## Estructura del repositorio

```
proyecto-v7/
├── app.py                         Aplicación Streamlit v8 (interfaz + predicción)
├── src/
│   ├── sepsis_model.py            Clases del modelo: EnsembleTop3, CascadeCal,
│   │                              ingeniería de las 8 variables derivadas
│   └── inference.py               Pipeline de inferencia (app y pruebas de robustez)
├── scripts/                       Scripts reproducibles
│   ├── build_app_model.py         Reconstruye el modelo desplegable
│   └── gen_figuras_*_v11.py       Generación de las figuras de la tesis
├── artifacts/
│   └── figuras_conceptuales_v11/  Figuras finales de la tesis (PNG)
├── assets/logos/                  Logotipos para los diagramas
├── sepsis_v21_final.ipynb         Notebook de entrenamiento del modelo final
├── sepsis_v20.ipynb · ..._v2/v3   Notebooks de iteraciones previas
├── requirements.txt               Dependencias (Python 3.11)
└── *.md                           Documentación y bitácoras del proceso
```

> **No se versionan** (ver [`.gitignore`](.gitignore)): `data_local/` (datos
> MIMIC-IV de acceso restringido), los modelos `*.joblib` (binarios grandes),
> `app_sepsis_local/` (versiones antiguas) y artefactos temporales.

---

## Instalación

Requiere **Python 3.11**.

```bash
# 1. Clonar el repositorio
git clone https://github.com/<usuario>/<repositorio>.git
cd <repositorio>

# 2. Crear y activar un entorno virtual
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Instalar las dependencias
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Uso de la aplicación

```bash
streamlit run app.py
```

Se abre en `http://localhost:8501`. La app permite ingresar las variables
clínicas de un paciente y obtener su probabilidad estimada de muerte a 28 días,
con interfaz bilingüe (español / inglés) y desglose del cálculo.

- Casos de prueba listos para validar: [`casos_prueba_app_sepsis.md`](casos_prueba_app_sepsis.md)
- Guía de despliegue autónomo: [`app_sepsis_estructura_e_instalacion.md`](app_sepsis_estructura_e_instalacion.md)

> La app necesita el modelo entrenado en `artifacts/app_model_v21/` (ver sección
> siguiente). La traducción de la nota clínica usa internet; la predicción
> numérica funciona sin conexión.

---

## Datos (MIMIC-IV) — acceso restringido

Este proyecto usa **MIMIC-IV v3.1**, una base de datos de **acceso
credencializado** (PhysioNet). Por su acuerdo de uso de datos, **la cohorte
derivada NO se incluye en el repositorio** (`data_local/` está en `.gitignore`).

Para reproducir la extracción se requiere:
1. Credencial de PhysioNet y curso CITI "Data or Specimens Only Research".
2. Acceso a MIMIC-IV v3.1 → https://physionet.org/content/mimiciv/
3. Ejecutar las consultas SQL / scripts de extracción del proyecto.

---

## Modelo entrenado

El modelo desplegable (`artifacts/app_model_v21/ensemble_top3.joblib`, ~139 MB)
supera el límite de 100 MB de GitHub, por eso los `*.joblib` se versionan con
**Git LFS** (ver `.gitattributes`). Al clonar, ejecutar `git lfs pull` si los
archivos llegan como punteros. También puede regenerarse con
`python scripts/build_app_model.py` (requiere la cohorte).

La app espera en `artifacts/app_model_v21/`: `ensemble_top3.joblib`,
`mice.joblib`, `scaler.joblib` y `meta.json`.

---

## Cómo publicar este proyecto en GitHub

```bash
# 1. Inicializar el repositorio local
git init
git add .
git commit -m "Versión inicial — tesis predicción de mortalidad en sepsis (UPCH)"

# 2. Verificar que NO se incluyan datos ni modelos pesados
git status          # no deben aparecer data_local/ ni archivos .joblib

# 3. Crear un repositorio vacío en GitHub y enlazarlo
git remote add origin https://github.com/<usuario>/<repositorio>.git
git branch -M main
git push -u origin main
```

> Si se desea incluir el modelo entrenado en el repositorio, usar **Git LFS**:
> `git lfs install && git lfs track "*.joblib"` antes del primer commit.

---

## Autores

- **Huaraya Fabián, Josué Eduardo**
- **Oviedo Chahua, Gilmar Rony**

Tesis · Facultad de Ciencias e Ingeniería · Universidad Peruana Cayetano Heredia · 2026.

## Referencia base

Zhang, Z. et al. (2024). *Machine learning for the prediction of mortality in
patients with sepsis-associated acute brain dysfunction.*
DOI: [10.1038/s41598-024-69332-4](https://doi.org/10.1038/s41598-024-69332-4)

## Licencia

Definir antes de publicar. Sugerencia: **MIT** para el código; los datos de
MIMIC-IV se rigen por su propio acuerdo de uso (PhysioNet) y no se redistribuyen.
