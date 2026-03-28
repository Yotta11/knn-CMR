import pandas as pd

data = pd.read_csv("API_CMR_DS2_fr_csv_v2_23757.csv", sep="," ,skiprows=4,quotechar='"')
print(data.head())
print(data.columns)
df_2023 = data[["Country Code", "Indicator Code", "2023"]]

df_pivot = df_2023.pivot(
    index="Country Code",
    columns="Indicator Code",
    values="2023"
)
#print(data.columns.tolist())

#nettoyage des donnees
print(df_pivot.shape)
print(df_pivot.isnull().sum())

#valeurs manquates traitement
df_pivot = df_pivot.fillna(df_pivot.mean(numeric_only=True))

#fusionner avec la metadata_country
df_country = pd.read_csv("Metadata_Country_API_CMR_DS2_fr_csv_v2_23757.csv", sep="," )

# nettoyer les noms
df_country.columns = df_country.columns.str.strip()

print(df_country.columns.tolist())
# garder les bonnes colonnes
df_country = df_country[["Country Code", "Income_Group"]]

df_country.rename(columns={"IncomeGroup": "Income_Group"}, inplace=True)

df_final = df_pivot.merge(df_country, on="Country Code")

#dataset final


print(df_final.shape)
print(df_final.head())
print(df_final["Income_Group"].value_counts())


#
#X = df_final.drop(columns=["Income_Group", "Country Code"])
#y = df_final["Income_Group"]
#
# conversion
#X = X.apply(pd.to_numeric, errors='coerce')
#
# supprimer colonnes vides
#X = X.dropna(axis=1, how='all')
#
# supprimer colonnes trop vides
#X = X.loc[:, X.notnull().mean() > 0.5]
#
# remplir les NaN
#X = X.fillna(X.mean())
#
# vérifier
#print("NaN restants :", X.isnull().sum().sum())
#
# normalisation
#from sklearn.preprocessing import StandardScaler
#scaler = StandardScaler()
#X_scaled = scaler.fit_transform(X)
#


#separer x et y
X = df_final.drop(columns=["Income_Group", "Country Code"])
print(X.dtypes)
X = X.fillna(X.mean())
X = X.dropna(axis=1, how='all')
print(X.isnull().sum().sum())
#X = df_final.drop(columns=["Income_Group"])
y = df_final["Income_Group"]


#normalisation
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

df_final.to_csv("data1.csv", index=False)
