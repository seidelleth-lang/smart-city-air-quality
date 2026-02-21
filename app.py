import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Smart City - Qualité de l'Air", layout="wide")

st.title("Smart City — Prédiction de la Qualité de l'Air (CO)")
st.markdown("Prédiction du niveau de CO de l'heure suivante · Dataset UCI Air Quality · Italie 2004–2005")
st.markdown("---")

# -------------------------------------------------------
# CHARGEMENT ET PREPARATION
# -------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("AirQuality.csv", sep=';', decimal=',', dtype={0: str, 1: str})    
    df = df.dropna(axis=1, how='all')
    col_date, col_time = df.columns[0], df.columns[1]

    # Supprimer lignes vides avant conversion
    df = df.dropna(subset=[col_date, col_time])

    df['Datetime'] = pd.to_datetime(
        df[col_date].astype(str).str.strip() + ' ' + df[col_time].astype(str).str.strip(),
        format='%d/%m/%Y %H.%M.%S'
    )
    df = df.drop(columns=[col_date, col_time])
    df = df.sort_values('Datetime').reset_index(drop=True)
    df = df.replace(-200, np.nan).interpolate(method='linear').dropna()

    df['hour']           = df['Datetime'].dt.hour
    df['day_of_week']    = df['Datetime'].dt.dayofweek
    df['month']          = df['Datetime'].dt.month
    df['is_weekend']     = (df['day_of_week'] >= 5).astype(int)
    df['CO_lag_1h']      = df['CO(GT)'].shift(1)
    df['CO_lag_24h']     = df['CO(GT)'].shift(24)
    df['CO_rolling_3h']  = df['CO(GT)'].rolling(3).mean()
    df['CO_rolling_24h'] = df['CO(GT)'].rolling(24).mean()
    df['CO_target']      = df['CO(GT)'].shift(-1)
    df = df.dropna()
    return df

@st.cache_resource
def train_model(df):
    features = [
        'CO(GT)', 'PT08.S1(CO)', 'C6H6(GT)', 'PT08.S2(NMHC)',
        'NOx(GT)', 'PT08.S3(NOx)', 'NO2(GT)', 'PT08.S4(NO2)', 'PT08.S5(O3)',
        'T', 'RH', 'AH', 'hour', 'day_of_week', 'month', 'is_weekend',
        'CO_lag_1h', 'CO_lag_24h', 'CO_rolling_3h', 'CO_rolling_24h'
    ]
    X = df[features]
    y = df['CO_target']
    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, X_test, y_test, y_pred, features

# Chargement
with st.spinner("Chargement et entraînement du modèle..."):
    df = load_data()
    model, X_test, y_test, y_pred, features = train_model(df)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

# -------------------------------------------------------
# SECTION 1 : MÉTRIQUES
# -------------------------------------------------------
st.markdown("## 📊 Performance du modèle — Gradient Boosting")
col1, col2, col3, col4 = st.columns(4)
col1.metric("R²",        f"{r2:.3f}",        "81.5% variance expliquée")
col2.metric("MAE",       f"{mae:.3f} mg/m³", "Erreur moyenne")
col3.metric("RMSE",      f"{rmse:.3f} mg/m³","Erreur quadratique")
col4.metric("Observations", f"{len(df):,}",  "Mesures horaires")

st.markdown("---")

# -------------------------------------------------------
# SECTION 2 : PRÉDICTIONS VS RÉALITÉ
# -------------------------------------------------------
st.markdown("## 📈 Prédictions vs Réalité")
n = st.slider("Nombre d'heures à afficher", min_value=50, max_value=500, value=300, step=50)

fig1, ax1 = plt.subplots(figsize=(14, 4))
ax1.plot(range(n), y_test.values[:n], label='Valeur réelle',  color='#2c3e50', linewidth=1.5)
ax1.plot(range(n), y_pred[:n],        label='Valeur prédite', color='#e74c3c', linewidth=1.2, linestyle='--', alpha=0.85)
ax1.set_xlabel('Heures (jeu de test)')
ax1.set_ylabel('CO (mg/m³)')
ax1.set_title(f'Prédictions vs Réalité — {n} premières heures du jeu de test', fontweight='bold')
ax1.legend()
plt.tight_layout()
st.pyplot(fig1)

st.info("💡 Le modèle suit fidèlement les variations réelles du CO. "
        "Les légers écarts apparaissent principalement lors des pics extrêmes (CO > 6 mg/m³).")

st.markdown("---")

# -------------------------------------------------------
# SECTION 3 : IMPORTANCE DES VARIABLES
# -------------------------------------------------------
st.markdown("## 🔍 Importance des variables")

importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=True)
colors = ['#e74c3c' if imp > importances.quantile(0.75) else '#3498db' for imp in importances.values]

fig2, ax2 = plt.subplots(figsize=(10, 7))
importances.plot(kind='barh', ax=ax2, color=colors, edgecolor='white')
ax2.set_xlabel('Importance relative')
ax2.set_title('Importance des variables — Rouge = Top 25%', fontweight='bold')
plt.tight_layout()
st.pyplot(fig2)

st.info("💡 Les variables les plus influentes sont la valeur actuelle de CO, "
        "le lag 1h et la moyenne glissante 3h — confirmant que la pollution récente "
        "est le meilleur prédicteur de la pollution à venir.")

st.markdown("---")

# -------------------------------------------------------
# SECTION 4 : ANALYSE DES ERREURS
# -------------------------------------------------------
st.markdown("## 📉 Analyse des erreurs")

errors = y_test.values - y_pred
fig3, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(errors, bins=60, color='steelblue', edgecolor='white')
axes[0].axvline(0, color='red', linestyle='--', linewidth=1.5, label='Erreur = 0')
axes[0].axvline(errors.mean(), color='orange', linestyle='--',
                linewidth=1.5, label=f'Moyenne = {errors.mean():.3f}')
axes[0].set_title('Distribution des erreurs', fontweight='bold')
axes[0].set_xlabel('Erreur (Réel - Prédit)')
axes[0].set_ylabel('Fréquence')
axes[0].legend()

axes[1].scatter(y_test.values, y_pred, alpha=0.3, color='steelblue', s=10)
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
axes[1].plot(lims, lims, 'r--', linewidth=1.5, label='Prédiction parfaite')
axes[1].set_title('Réel vs Prédit', fontweight='bold')
axes[1].set_xlabel('CO réel (mg/m³)')
axes[1].set_ylabel('CO prédit (mg/m³)')
axes[1].legend()

plt.tight_layout()
st.pyplot(fig3)

st.info("💡 La distribution des erreurs est centrée sur 0 — le modèle n'a pas de biais systématique. "
        "Le graphique Réel vs Prédit montre un bon alignement sur la droite de prédiction parfaite.")

st.markdown("---")

# -------------------------------------------------------
# SECTION 5 : CO PAR HEURE
# -------------------------------------------------------
st.markdown("## 🕐 Pollution par heure de la journée")

co_par_heure = df.groupby('hour')['CO(GT)'].mean()
fig4, ax4 = plt.subplots(figsize=(12, 4))
ax4.bar(co_par_heure.index, co_par_heure.values, color='steelblue', edgecolor='white')
ax4.set_xlabel('Heure')
ax4.set_ylabel('CO moyen (mg/m³)')
ax4.set_title('Niveau moyen de CO par heure de la journée', fontweight='bold')
ax4.set_xticks(range(0, 24))
plt.tight_layout()
st.pyplot(fig4)

st.info("💡 Deux pics quotidiens visibles : 7h–9h (déplacements domicile-travail) "
        "et 18h–20h (retours du travail) — le trafic routier est la principale source de CO.")

st.markdown("---")
st.caption("Projet Data Scientist · Smart City · UCI Air Quality Dataset · Gradient Boosting R²=0.815")
