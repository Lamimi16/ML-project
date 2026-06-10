import numpy as np
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


class SCBPredictionPipeline:

    def __init__(self, df):

        self.df = df
        self.models = {}

        os.makedirs("../models", exist_ok=True)
        os.makedirs("../reports", exist_ok=True)

    # =====================================================
    # DATA PREPARATION
    # =====================================================
    def prepare_segment(self):

        data = self.df.copy()

        data = data.sort_values("ds").reset_index(drop=True)

        return data

    # =====================================================
    # MODEL COMPARISON (VERSION UNIFIÉE ET CONTINUE)
    # =====================================================
    def compare_models(self, name, data):

        print("\n" + "=" * 60)
        print(f"SEGMENT : {name}")
        print("=" * 60)

        # =================================================
        # FEATURES
        # =================================================
        features = [

            "month_sin",
            "month_cos",

            "lag_1",
            "lag_7",
            "lag_30",

            "ma_7",
            "ma_30",
            
            "trend"
        ]

        X = data[features]

        y = data["y"]

        # =================================================
        # TEMPORAL SPLIT
        # =================================================
        split = int(len(data) * 0.8)

        X_train = X.iloc[:split]
        X_test = X.iloc[split:]

        y_train = y.iloc[:split]
        y_test = y.iloc[split:]
        
        print("Début train :", data["ds"].iloc[0])
        print("Fin train :", data["ds"].iloc[split-1])

        print("Début test :", data["ds"].iloc[split])
        print("Fin test :", data["ds"].iloc[-1])

        # =================================================
        # DATES TEST
        # =================================================
        dates_test = pd.to_datetime(
            data["ds"].iloc[split:]
        )

        print(f"Train: {len(X_train)} | Test: {len(X_test)}")

        # =================================================
        # MODELS
        # =================================================
        models = {

            "Linear Regression": LinearRegression(),

            "Random Forest": RandomForestRegressor(
                n_estimators=200,
                random_state=42
            ),

            "Gradient Boosting": GradientBoostingRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=4
            ),

            "XGBoost": XGBRegressor(
                n_estimators=500,
                learning_rate=0.03,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42
            )
        }

        print("\nAlgorithme           MAE        MSE       RMSE        R²")
        print("-" * 65)

        best_model = None
        best_rmse = float("inf")
        best_name = ""
        best_pred_test = None

        # =================================================
        # TRAINING + EVALUATION
        # =================================================
        for model_name, model in models.items():

            model.fit(X_train, y_train)

            pred = model.predict(X_test)

            mae = mean_absolute_error(y_test, pred)

            mse = mean_squared_error(y_test, pred)

            rmse = np.sqrt(mse)

            r2 = r2_score(y_test, pred)

            print(
                f"{model_name:<18} "
                f"{mae:>10.2f} "
                f"{mse:>12.2f} "
                f"{rmse:>10.2f} "
                f"{r2:>10.4f}"
            )

            # =============================================
            # SAVE BEST MODEL
            # =============================================
            if rmse < best_rmse:

                best_rmse = rmse

                best_model = model

                best_name = model_name

                best_pred_test = pred

        # =================================================
        # BEST MODEL
        # =================================================
        print("\n🏆 Meilleur modèle :", best_name)

        self.models[name] = best_model

        joblib.dump(
            best_model,
            f"../models/scb_{name}.pkl"
        )

        print("✅ Modèle sauvegardé")

        # =================================================
        # FUTURE FORECASTING (2023)
        # =================================================
        print("\n📈 Génération prévisions futures...")

        # =================================================
        # TRAIN FINAL MODEL SUR TOUTES LES DONNÉES
        # =================================================
        final_model = best_model

        final_model.fit(X, y)

        # =================================================
        # CREATION DES DATES FUTURES
        # =================================================
        future_dates = pd.date_range(
    start=data["ds"].max() + pd.Timedelta(days=1),
    end="2023-02-20",  # On force l'arrêt au 20 février
    freq="D"
)

        future_df = pd.DataFrame({
            "ds": future_dates
        })

        # =================================================
        # FEATURES FUTURES
        # =================================================
        future_df["month"] = future_df["ds"].dt.month

        future_df["month_sin"] = np.sin(
            2 * np.pi * future_df["month"] / 12
        )

        future_df["month_cos"] = np.cos(
            2 * np.pi * future_df["month"] / 12
        )

        # =================================================
        # DERNIERES VALEURS CONNUES
        # =================================================
        last_lag_1 = data["y"].iloc[-1]
        last_lag_7 = data["y"].iloc[-7]
        last_lag_30 = data["y"].iloc[-30]

        last_ma_7 = data["ma_7"].iloc[-1]
        last_ma_30 = data["ma_30"].iloc[-1]

        last_trend = data["trend"].iloc[-1]

        # =================================================
        # FEATURES FUTURES
        # =================================================
        future_df["lag_1"] = last_lag_1
        future_df["lag_7"] = last_lag_7
        future_df["lag_30"] = last_lag_30

        future_df["ma_7"] = last_ma_7
        future_df["ma_30"] = last_ma_30

        future_df["trend"] = np.arange(
            last_trend + 1,
            last_trend + 1 + len(future_df)
        )

        # =================================================
        # PREDICTIONS FUTURES
        # =================================================
        # =================================================
        # FUTURE FORECASTING DYNAMIQUE (RECURSIF)
        # =================================================
        print("\n📈 Génération prévisions dynamiques...")

        final_model = best_model
        final_model.fit(X, y)

        # 1. Préparation de la structure
        future_dates = pd.date_range(
            start=data["ds"].max() + pd.Timedelta(days=1),
            periods=32,
            freq="D"
        )
        
        # On va stocker les prédictions une par une
        predictions_rec = []
        
        # On a besoin des dernières données réelles pour démarrer
        current_y_history = list(data["y"].values)
        current_trend = data["trend"].max()

        # 2. Boucle de prédiction jour par jour
        for i in range(len(future_dates)):
            current_date = future_dates[i]
            
            # Calcul des features temporelles
            m = current_date.month
            m_sin = np.sin(2 * np.pi * m / 12)
            m_cos = np.cos(2 * np.pi * m / 12)
            
            # Calcul des Lags à partir de l'historique qui grandit
            lag1 = current_y_history[-1]
            lag7 = current_y_history[-7]
            lag30 = current_y_history[-30]
            
            # Moyennes mobiles
            ma7 = np.mean(current_y_history[-7:])
            ma30 = np.mean(current_y_history[-30:])
            
            # Trend
            current_trend += 1
            
            # Création du vecteur de features (doit être dans le même ordre que 'features')
            X_curr = pd.DataFrame([[
                m_sin, m_cos, lag1, lag7, lag30, ma7, ma30, current_trend
            ]], columns=features)
            
            # Prédiction
            pred = final_model.predict(X_curr)[0]
            
            # On ajoute la prédiction à l'historique pour le jour suivant
            predictions_rec.append(pred)
            current_y_history.append(pred)

        future_predictions = np.array(predictions_rec)
        
        # =================================================
        # FUSION POUR LIGNE ORANGE CONTINUE
        # =================================================
        all_pred_dates = pd.concat(
            [
                pd.Series(dates_test),
                pd.Series(future_dates)
            ],
            ignore_index=True
        )

        all_pred_values = np.concatenate(
            [
                best_pred_test,
                future_predictions
            ]
        )

        # =================================================
        # VISUALISATION
        # =================================================
        plt.figure(figsize=(16, 7))

        # =================================================
        # COURBE BLEUE (DONNÉES RÉELLES)
        # =================================================
        plt.plot(

            dates_test,

            y_test.values,

            color='#0047AB',

            marker='o',

            markersize=4,

            linewidth=1,

            alpha=0.7,

            label="Quantité vendue réelle"
        )

        # =================================================
        # COURBE ORANGE CONTINUE
        # =================================================
        plt.plot(

            all_pred_dates,

            all_pred_values,

            color="#3BC273",
            marker='o',
            markersize=3,

            #linestyle='--',

            linewidth=1,

            label=f"Quantité vendue prédite"
        )

        

        # =================================================
        # CONFIGURATION AXE X
        # =================================================
        ax = plt.gca()

        ax.xaxis.set_major_locator(
            mdates.WeekdayLocator(
                byweekday=0,
                interval=1
            )
        )

        ax.xaxis.set_major_formatter(
            mdates.DateFormatter('%d %b %Y')
        )

        # =================================================
        # ZOOM SUR FIN 2022 + FUTUR
        # =================================================
        plt.xlim(pd.Timestamp('2022-10-17'), pd.Timestamp('2023-02-01'))

        # =================================================
        # TITRES
        # =================================================
        plt.title(

            f"Modéle Linéaire Regression - "
            f"Quantité vendue réelle vs prédite",

            fontsize=12,


            pad=20
        )

        plt.ylabel(

            "Quantité (Tonnes)",

            fontsize=12
        )

        plt.xlabel(

            "Chronologie (Vue hebdomadaire)",

            fontsize=12
        )
        plt.legend(loc='center right', bbox_to_anchor=(1, 0.5), fontsize=12, shadow=True)
        
        
        # =================================================
        # STYLE
        # =================================================
        plt.xticks(rotation=45)

        plt.legend(
            loc='upper right',
            shadow=True
        )

        plt.grid(
            True,
            linestyle='--',
            alpha=0.4
        )

        plt.tight_layout()

        # =================================================
        # SAVE FIGURE
        # =================================================
        plt.savefig(
            f"../reports/{name}_prediction_continue.png",
            dpi=300
        )
        
        
        # On vérifie que les variables existent bien ici
        try:
            df_export = pd.DataFrame({
                'Date': all_pred_dates,
                'Quantite_Predite': all_pred_values
            })
            
            # Création du dossier data s'il n'existe pas
            os.makedirs("../data", exist_ok=True)
            
            export_path = "../data/predictions_ciment_pbi.csv"
            df_export.to_csv(export_path, index=False)
            print(f"✅ Export réussi dans : {export_path}")
            
        except NameError as e:
            print(f"❌ Erreur : {e}. Vérifie que l'export est bien placé AVANT la fin de compare_models.")



        plt.show()
        print(f"✅ Graphique unique généré pour {name}")
        
        
        
        
         
        
    # =====================================================
    # RUN PIPELINE
    # =====================================================
    def run_all(self):

        print("\n🔥 PIPELINE STARTED")

        data = self.prepare_segment()

        print("Shape:", data.shape)

        print("\n📊 Aperçu dataset :")

        print(data.head())

        self.compare_models(

            "CIMENT_100",

            data
        )

        print("\n✅ PIPELINE FINISHED")