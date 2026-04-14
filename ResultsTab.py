import pandas as pd
import re
import ipywidgets as widgets
from IPython.display import display, clear_output

def parse_results(text):
    rows = []
    current_feature = None
    current_model = None
    mae = rmse = r2 = None

    for line in text.split("\n"):
        line = line.strip()

        if line.startswith("--------------------"):
            current_feature = line.replace("-", "").strip()

        elif line in ["TabPFN:", "Random Forest:", "XGBoost:", "MLPRegressor:"]:
            current_model = line.replace(":", "")

        elif line.startswith("MAE"):
            vals = re.findall(r"-?\d+\.\d+", line)
            if vals:
                mae = float(vals[0])

        elif line.startswith("RMSE"):
            vals = re.findall(r"-?\d+\.\d+", line)
            if vals:
                rmse = float(vals[0])

        elif line.startswith("R²") or line.startswith("R2"):
            vals = re.findall(r"-?\d+\.\d+", line)
            if vals:
                r2 = float(vals[0])

            if current_feature is not None and current_model is not None:
                rows.append({
                    "Feature": current_feature,
                    "Model": current_model,
                    "MAE": mae,
                    "RMSE": rmse,
                    "R2": r2
                })

    return pd.DataFrame(rows)

# Widgets
text_area = widgets.Textarea(
    value="",
    placeholder="Colle ici ton output console...",
    description="Texte :",
    layout=widgets.Layout(width="100%", height="300px")
)

button = widgets.Button(
    description="Créer le tableau",
    button_style="success"
)

output = widgets.Output()

def on_button_click(b):
    with output:
        clear_output()
        text = text_area.value.strip()

        if not text:
            print("Aucun texte fourni.")
            return

        df = parse_results(text)

        if df.empty:
            print("Je n'ai rien pu parser. Vérifie le format du texte.")
            return

        print("Tableau brut :")
        display(df)

        print("Pivot sur R2")
        pivot_r2 = df.pivot(index="Feature", columns="Model", values="R2")
        display(pivot_r2)
