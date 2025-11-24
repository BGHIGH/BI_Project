import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns



# On charge le fichier Excel contenant les transactions
df = pd.read_excel('fraude.xlsx')


# 2. Aperçu rapide du dataset
# Affiche les 5 premières lignes pour comprendre la structure des données
print("🔹 Aperçu des données :")
print(df.head())


# 3. Informations générales
# df.info() donne : nombre de lignes, colonnes, types de données, valeurs non nulles
print("\n🔹 Informations sur les données :")
df.info()


# 4. Qualité des données
# Vérifier s’il y a des valeurs manquantes
print("\n🔹 Valeurs manquantes par colonne :")
print(df.isnull().sum())

# Vérifier s’il y a des doublons
print("\n🔹 Nombre de doublons :", df.duplicated().sum())


# 5. Transformation utile et création de features temporelles
# ================================
# Si la colonne Timestamp existe, on la convertit en datetime et on crée plusieurs colonnes temporelles
if 'Timestamp' in df.columns:
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df['Hour'] = df['Timestamp'].dt.hour
    df['DayOfWeek'] = df['Timestamp'].dt.dayofweek  # 0 = Lundi, 6 = Dimanche
    df['DayName'] = df['Timestamp'].dt.day_name()
    df['Month'] = df['Timestamp'].dt.month
    df['MonthName'] = df['Timestamp'].dt.month_name()
    df['Day'] = df['Timestamp'].dt.day
    df['Year'] = df['Timestamp'].dt.year
    print("\n🔹 Features temporelles créées : Hour, DayOfWeek, DayName, Month, MonthName, Day, Year")


# 6. Exploration initiale
# ================================
# Dimensions du dataset (nb lignes, nb colonnes)
print("\n🔹 Dimensions du dataset :", df.shape)

# Distribution de la variable cible (Fraud_Label)
if 'Fraud_Label' in df.columns:
    print("\n🔹 Distribution de la variable cible :")
    print(df['Fraud_Label'].value_counts())

    print("\n🔹 Pourcentage de classes (fraude vs normal) :")
    print(df['Fraud_Label'].value_counts(normalize=True) * 100)

# Liste des colonnes disponibles
print("\n🔹 Colonnes disponibles :")
print(df.columns.tolist())

# -------------------------------
# 7. RÉSUMÉ INITIAL
# -------------------------------
print("\n" + "="*60)
print("RÉSUMÉ DE L'EXPLORATION INITIALE")
print("="*60)

print(f"\n Dimensions : {df.shape[0]} lignes × {df.shape[1]} colonnes")
print(f" Types de données :")
print(f"   - Numériques : {len(df.select_dtypes(include=[np.number]).columns)}")
print(f"   - Catégorielles : {len(df.select_dtypes(include=['object', 'category']).columns)}")

missing_total = df.isnull().sum().sum()
if missing_total > 0:
    print(f" Valeurs manquantes totales : {missing_total}")
else:
    print(f"Aucune valeur manquante détectée")

duplicates = df.duplicated().sum()
if duplicates > 0:
    print(f" Doublons détectés : {duplicates}")
else:
    print(f"Aucun doublon détecté")

if 'Fraud_Label' in df.columns:
    fraud_rate = (df['Fraud_Label'].sum() / len(df)) * 100
    print(f"\n Variable cible (Fraud_Label) :")
    print(f"   - Taux de fraude : {fraud_rate:.2f}%")
    print(f"   - Transactions normales : {len(df) - df['Fraud_Label'].sum()} ({(100-fraud_rate):.2f}%)")
    print(f"   - Transactions frauduleuses : {df['Fraud_Label'].sum()} ({fraud_rate:.2f}%)")

if 'Timestamp' in df.columns:
    print(f"\n Période couverte :")
    print(f"   - Début : {df['Timestamp'].min()}")
    print(f"   - Fin : {df['Timestamp'].max()}")
    print(f"   - Durée : {(df['Timestamp'].max() - df['Timestamp'].min()).days} jours")

print("\n" + "="*60)
print("Exploration initiale terminée")
print("="*60)
print("\n Prochaine étape : Exécutez 'eda_statistique.py' pour une analyse approfondie.")
