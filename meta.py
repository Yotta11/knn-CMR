import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
# --- 1. Lecture du fichier principal ---
data = pd.read_csv(
    "API_CMR_DS2_fr_csv_v2_23757.csv",
    sep=",",
    skiprows=4,
    quotechar='"'
)

# --- 2. Sélectionner uniquement les colonnes nécessaires pour 2023 ---
df_2023 = data[["Country Code", "Indicator Code", "2023"]]

# --- 3. Pivot pour transformer les indicateurs en colonnes ---
df_pivot = df_2023.pivot(
    index="Country Code",
    columns="Indicator Code",
    values="2023"
)

# --- 4. Remplacer les valeurs manquantes par la moyenne de la colonne ---
df_pivot = df_pivot.fillna(df_pivot.mean(numeric_only=True))

# --- 5. Lecture du fichier metadata des pays ---
df_country = pd.read_csv("Metadata_Country_API_CMR_DS2_fr_csv_v2_23757.csv", sep=",")


# Nettoyer les noms de colonnes
df_country.columns = df_country.columns.str.strip()

# Garder seulement les colonnes importantes et renommer si nécessaire
df_country = df_country[["Country Code", "Income_Group"]]
df_country.rename(columns={"IncomeGroup": "Income_Group"}, inplace=True)

# --- 6. Fusionner les données pivotées avec le metadata pays ---
df_final = df_pivot.merge(df_country, on="Country Code")

# --- 7. Séparer X et y pour ML ---
X = df_final.drop(columns=["Income_Group", "Country Code"])
y = df_final["Income_Group"]

# Nettoyer X
X = X.fillna(X.mean())  # remplir les NaN restants
X = X.dropna(axis=1, how='all')  # supprimer colonnes complètement vides

# Normalisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#ANALYSE DES DONNEE ET ANALYSE DE LA CORRELATION

# --- 8. Affichage vertical (transposé) ---
print("\n--- Données verticales (transposées) ---")
df_vertical = df_final.set_index("Country Code").T
print(df_vertical.head(20))  # affiche les 20 premiers indicateurs

# --- 9. Statistiques descriptives ---
print("\n--- Statistiques descriptives ---")
print(df_final.describe())

# --- 10. Boxplots pour visualiser la distribution des indicateurs ---
plt.figure(figsize=(15,6))
sns.boxplot(data=df_pivot.sample(n=20, axis=1))  # 20 indicateurs aléatoires pour lisibilité
plt.xticks(rotation=90)
plt.title("Boxplot de 20 indicateurs aléatoires")
plt.show()

# --- 11. Matrice de corrélation ---
corr_matrix = df_pivot.corr()
plt.figure(figsize=(12,10))
sns.heatmap(corr_matrix, cmap="coolwarm", center=0)
plt.title("Matrice de corrélation entre les indicateurs")
plt.show()

# --- 12. Sauvegarder le dataset final nettoyé pour 2023 ---
df_final.to_csv("data1_2023.csv", index=False)

print("Fichier data1_2023.csv créé avec succès !")
print(df_final.shape)
print(df_final.head())
