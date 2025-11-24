# ================================
# Feature Engineering - Création de nouvelles variables
# ================================

# Importation des librairies
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, MinMaxScaler, StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Dictionnaire pour documenter toutes les transformations
transformations_log = {
    'temporal_features': [],
    'log_transformations': [],
    'ratios': [],
    'interactions': [],
    'encoded_categorical': [],
    'normalized': [],
    'standardized': []
}

print("="*60)
print("FEATURE ENGINEERING - CRÉATION DE NOUVELLES VARIABLES")
print("="*60)

# -------------------------------
# 1. Chargement des données
# -------------------------------
df = pd.read_excel('fraude.xlsx')
print(f"\nDataset initial : {df.shape[0]} lignes × {df.shape[1]} colonnes")

# Sauvegarder les colonnes originales
original_cols = df.columns.tolist()

# -------------------------------
# 2. Création de variables temporelles
# -------------------------------
print("\n" + "="*60)
print("2. CRÉATION DE VARIABLES TEMPORELLES")
print("="*60)

if 'Timestamp' in df.columns:
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    
    # Variables temporelles de base
    df['Hour'] = df['Timestamp'].dt.hour
    df['DayOfWeek'] = df['Timestamp'].dt.dayofweek  # 0 = Lundi, 6 = Dimanche
    df['DayName'] = df['Timestamp'].dt.day_name()
    df['Month'] = df['Timestamp'].dt.month
    df['MonthName'] = df['Timestamp'].dt.month_name()
    df['Day'] = df['Timestamp'].dt.day
    df['Year'] = df['Timestamp'].dt.year
    
    # Variables temporelles avancées (vérifier si Is_Weekend existe déjà)
    if 'Is_Weekend' not in df.columns:
        df['IsWeekend'] = (df['DayOfWeek'] >= 5).astype(int)  # Samedi ou Dimanche
        df['IsWeekday'] = (df['DayOfWeek'] < 5).astype(int)   # Lundi à Vendredi
    else:
        # Utiliser la colonne existante et créer IsWeekday
        df['IsWeekday'] = (~df['Is_Weekend'].astype(bool)).astype(int)
        print("   - Is_Weekend existe déjà, IsWeekday créé")
    
    # Période de la journée
    df['IsMorning'] = ((df['Hour'] >= 6) & (df['Hour'] < 12)).astype(int)
    df['IsAfternoon'] = ((df['Hour'] >= 12) & (df['Hour'] < 18)).astype(int)
    df['IsEvening'] = ((df['Hour'] >= 18) & (df['Hour'] < 22)).astype(int)
    df['IsNight'] = ((df['Hour'] >= 22) | (df['Hour'] < 6)).astype(int)
    
    # Mois de l'année (cyclique)
    df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
    df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
    
    # Heure de la journée (cyclique)
    df['Hour_sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
    df['Hour_cos'] = np.cos(2 * np.pi * df['Hour'] / 24)
    
    print(" Variables temporelles créées :")
    print("   - Hour, DayOfWeek, DayName, Month, MonthName, Day, Year")
    print("   - IsWeekend, IsWeekday")
    print("   - IsMorning, IsAfternoon, IsEvening, IsNight")
    print("   - Month_sin, Month_cos (encodage cyclique)")
    print("   - Hour_sin, Hour_cos (encodage cyclique)")
    
    # Enregistrer dans le log
    transformations_log['temporal_features'] = ['Hour', 'DayOfWeek', 'DayName', 'Month', 
                                                'MonthName', 'Day', 'Year', 'IsWeekend', 
                                                'IsWeekday', 'IsMorning', 'IsAfternoon', 
                                                'IsEvening', 'IsNight', 'Month_sin', 
                                                'Month_cos', 'Hour_sin', 'Hour_cos']
else:
    print(" Colonne 'Timestamp' non trouvée, pas de variables temporelles créées")

# -------------------------------
# 3. Transformations logarithmiques
# -------------------------------
print("\n" + "="*60)
print("3. TRANSFORMATIONS LOGARITHMIQUES")
print("="*60)

# Identifier les colonnes numériques à transformer
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [col for col in numeric_cols 
                if col not in ['Fraud_Label', 'DayOfWeek', 'Month', 'Day', 'Year', 
                              'IsWeekend', 'IsWeekday', 'Is_Weekend', 'IsMorning', 'IsAfternoon', 
                              'IsEvening', 'IsNight', 'Month_sin', 'Month_cos', 
                              'Hour_sin', 'Hour_cos', 'IP_Address_Flag', 'Previous_Fraudulent_Activity']]

log_transformed = []

for col in numeric_cols:
    if col in df.columns:
        # Vérifier si la distribution est asymétrique (skewness > 1 ou < -1)
        # et si toutes les valeurs sont positives
        if df[col].min() > 0:  
            skewness = df[col].skew()
            if abs(skewness) > 1:  # Distribution asymétrique
              
                df[f'{col}_log'] = np.log1p(df[col])  # log1p = log(1+x) pour gérer les zéros
                log_transformed.append(col)
                print(f" {col} : skewness = {skewness:.2f} → {col}_log créé")

if len(log_transformed) == 0:
    print("ℹ Aucune variable n'a nécessité de transformation logarithmique")
else:
    print(f"\n Total : {len(log_transformed)} variables transformées")
    transformations_log['log_transformations'] = [f"{var} → {var}_log" for var in log_transformed]

# -------------------------------
# 4. Création de ratios et interactions
# -------------------------------
print("\n" + "="*60)
print("4. CRÉATION DE RATIOS ET INTERACTIONS")
print("="*60)

ratios_created = []
interactions_created = []

# Ratios potentiellement utiles pour la détection de fraude
if 'Transaction_Amount' in df.columns and 'Account_Balance' in df.columns:
    # Ratio montant/solde
    df['Amount_Balance_Ratio'] = df['Transaction_Amount'] / (df['Account_Balance'] + 1)  # +1 pour éviter division par zéro
    ratios_created.append('Amount_Balance_Ratio')
    print(" Amount_Balance_Ratio créé")

if 'Transaction_Amount' in df.columns and 'Risk_Score' in df.columns:
    # Ratio montant/risque
    df['Amount_Risk_Ratio'] = df['Transaction_Amount'] / (df['Risk_Score'] + 1)
    ratios_created.append('Amount_Risk_Ratio')
    print(" Amount_Risk_Ratio créé")

if 'Account_Balance' in df.columns and 'Risk_Score' in df.columns:
    # Ratio solde/risque
    df['Balance_Risk_Ratio'] = df['Account_Balance'] / (df['Risk_Score'] + 1)
    ratios_created.append('Balance_Risk_Ratio')
    print(" Balance_Risk_Ratio créé")

# Interactions entre variables importantes
if 'Transaction_Amount' in df.columns and 'Risk_Score' in df.columns:
    df['Amount_x_Risk'] = df['Transaction_Amount'] * df['Risk_Score']
    interactions_created.append('Amount_x_Risk')
    print(" Amount_x_Risk (interaction) créé")

if 'Transaction_Amount' in df.columns and 'Account_Balance' in df.columns:
    df['Amount_x_Balance'] = df['Transaction_Amount'] * df['Account_Balance']
    interactions_created.append('Amount_x_Balance')
    print(" Amount_x_Balance (interaction) créé")

if 'Hour' in df.columns and 'Transaction_Amount' in df.columns:
    df['Hour_x_Amount'] = df['Hour'] * df['Transaction_Amount']
    interactions_created.append('Hour_x_Amount')
    print(" Hour_x_Amount (interaction) créé")

# Ratios supplémentaires basés sur les colonnes disponibles dans votre dataset
if 'Transaction_Amount' in df.columns and 'Avg_Transaction_Amount_7d' in df.columns:
    df['Amount_vs_Avg7d_Ratio'] = df['Transaction_Amount'] / (df['Avg_Transaction_Amount_7d'] + 1)
    ratios_created.append('Amount_vs_Avg7d_Ratio')
    print(" Amount_vs_Avg7d_Ratio créé")

if 'Daily_Transaction_Count' in df.columns and 'Transaction_Amount' in df.columns:
    df['DailyCount_x_Amount'] = df['Daily_Transaction_Count'] * df['Transaction_Amount']
    interactions_created.append('DailyCount_x_Amount')
    print(" DailyCount_x_Amount (interaction) créé")

if 'Failed_Transaction_Count_7d' in df.columns and 'Daily_Transaction_Count' in df.columns:
    df['Failed_Rate_7d'] = df['Failed_Transaction_Count_7d'] / (df['Daily_Transaction_Count'] + 1)
    ratios_created.append('Failed_Rate_7d')
    print(" Failed_Rate_7d créé")

if 'Previous_Fraudulent_Activity' in df.columns and 'Risk_Score' in df.columns:
    df['PrevFraud_x_Risk'] = df['Previous_Fraudulent_Activity'] * df['Risk_Score']
    interactions_created.append('PrevFraud_x_Risk')
    print(" PrevFraud_x_Risk (interaction) créé")

if len(ratios_created) == 0 and len(interactions_created) == 0:
    print(" Aucun ratio ou interaction créé (colonnes requises non disponibles)")
else:
    print(f"\n Total : {len(ratios_created)} ratios, {len(interactions_created)} interactions créés")
    transformations_log['ratios'] = ratios_created
    transformations_log['interactions'] = interactions_created

# -------------------------------
# 5. Encodage des variables catégorielles
# -------------------------------
print("\n" + "="*60)
print("5. ENCODAGE DES VARIABLES CATÉGORIELLES")
print("="*60)

# Identifier les variables catégorielles (exclure celles déjà créées et les identifiants)
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
# Exclure les identifiants (Transaction_ID, User_ID) et les colonnes temporelles
categorical_cols = [col for col in categorical_cols 
                   if col not in ['DayName', 'MonthName', 'Timestamp', 
                                 'Transaction_ID', 'User_ID', 'IP_Address']]

encoded_features = []

for col in categorical_cols:
    if col in df.columns:
        unique_count = df[col].nunique()
        
        # One-Hot Encoding pour les variables avec peu de catégories (< 10)
        if unique_count <= 10:
            # Créer les colonnes one-hot
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
            df = pd.concat([df, dummies], axis=1)
            encoded_features.append(f"{col} (One-Hot: {len(dummies.columns)} colonnes)")
            print(f" {col} : One-Hot Encoding ({unique_count} catégories → {len(dummies.columns)} colonnes)")
        
        # Label Encoding pour les variables avec beaucoup de catégories
        else:
            le = LabelEncoder()
            df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
            encoded_features.append(f"{col} (Label Encoded)")
            print(f" {col} : Label Encoding ({unique_count} catégories)")

if len(encoded_features) == 0:
    print(" Aucune variable catégorielle à encoder")
else:
    print(f"\n Total : {len(encoded_features)} variables encodées")
    transformations_log['encoded_categorical'] = encoded_features

# -------------------------------
# 6. Normalisation et Standardisation
# -------------------------------
print("\n" + "="*60)
print("6. NORMALISATION ET STANDARDISATION")
print("="*60)

# 6.1 Normalisation de Transaction_Amount (MinMaxScaler: 0-1)
if 'Transaction_Amount' in df.columns:
    scaler_minmax = MinMaxScaler()
    df['Transaction_Amount_normalized'] = scaler_minmax.fit_transform(df[['Transaction_Amount']])
    transformations_log['normalized'].append({
        'variable': 'Transaction_Amount',
        'method': 'MinMaxScaler',
        'range': '0-1',
        'min_original': float(df['Transaction_Amount'].min()),
        'max_original': float(df['Transaction_Amount'].max())
    })
    print(" Transaction_Amount : Normalisé (MinMaxScaler, range 0-1)")
    print(f"   - Min original : {df['Transaction_Amount'].min():.2f}")
    print(f"   - Max original : {df['Transaction_Amount'].max():.2f}")
    print(f"   - Min normalisé : {df['Transaction_Amount_normalized'].min():.4f}")
    print(f"   - Max normalisé : {df['Transaction_Amount_normalized'].max():.4f}")

# 6.2 Standardisation des features numériques importantes
print("\n Standardisation des features numériques (StandardScaler: mean=0, std=1)")

# Identifier les features numériques à standardiser (exclure les variables déjà transformées)
numeric_features_to_standardize = df.select_dtypes(include=[np.number]).columns.tolist()
# Exclure : target, variables temporelles, flags binaires, variables déjà normalisées
exclude_from_standardization = ['Fraud_Label', 'DayOfWeek', 'Month', 'Day', 'Year',
                                'IsWeekend', 'IsWeekday', 'Is_Weekend', 'IsMorning', 
                                'IsAfternoon', 'IsEvening', 'IsNight', 'Month_sin', 
                                'Month_cos', 'Hour_sin', 'Hour_cos', 'IP_Address_Flag',
                                'Previous_Fraudulent_Activity', 'Transaction_Amount_normalized']

# Exclure aussi les colonnes avec "_log", "_encoded", "_Ratio", "_x_" dans le nom
# (ce sont des features déjà transformées)
numeric_features_to_standardize = [col for col in numeric_features_to_standardize
                                  if col not in exclude_from_standardization
                                  and '_log' not in col
                                  and '_encoded' not in col
                                  and '_Ratio' not in col
                                  and '_x_' not in col
                                  and '_normalized' not in col]

# Standardiser les features importantes pour la modélisation
important_features = ['Account_Balance', 'Risk_Score', 'Card_Age', 'Transaction_Distance',
                      'Daily_Transaction_Count', 'Avg_Transaction_Amount_7d', 
                      'Failed_Transaction_Count_7d']

features_standardized = []

for feature in important_features:
    if feature in numeric_features_to_standardize and feature in df.columns:
        scaler_std = StandardScaler()
        df[f'{feature}_standardized'] = scaler_std.fit_transform(df[[feature]])
        
        transformations_log['standardized'].append({
            'variable': feature,
            'method': 'StandardScaler',
            'mean_original': float(df[feature].mean()),
            'std_original': float(df[feature].std()),
            'mean_standardized': float(df[f'{feature}_standardized'].mean()),
            'std_standardized': float(df[f'{feature}_standardized'].std())
        })
        
        features_standardized.append(feature)
        print(f" {feature} : Standardisé (mean=0, std=1)")
        print(f"   - Mean original : {df[feature].mean():.2f}, Std original : {df[feature].std():.2f}")
        print(f"   - Mean standardisé : {df[f'{feature}_standardized'].mean():.4f}, Std standardisé : {df[f'{feature}_standardized'].std():.4f}")

if len(features_standardized) == 0:
    print(" Aucune feature standardisée (colonnes requises non disponibles)")
else:
    print(f"\n Total : {len(features_standardized)} features standardisées")

# -------------------------------
# 7. Documentation des transformations
# -------------------------------
print("\n" + "="*60)
print("7. DOCUMENTATION DES TRANSFORMATIONS")
print("="*60)

print("\n RÉSUMÉ DES TRANSFORMATIONS APPLIQUÉES :")
print(f"\n 1. Variables temporelles créées : {len(transformations_log.get('temporal_features', []))}")
if 'Hour' in df.columns:
    print("    - Hour, DayOfWeek, DayName, Month, MonthName, Day, Year")
    print("    - IsWeekend, IsWeekday, IsMorning, IsAfternoon, IsEvening, IsNight")
    print("    - Month_sin, Month_cos, Hour_sin, Hour_cos")

print(f"\n 2. Transformations logarithmiques : {len(log_transformed)}")
if len(log_transformed) > 0:
    for var in log_transformed:
        print(f"    - {var} → {var}_log")

print(f"\n 3. Ratios créés : {len(ratios_created)}")
for ratio in ratios_created:
    print(f"    - {ratio}")

print(f"\n 4. Interactions créées : {len(interactions_created)}")
for interaction in interactions_created:
    print(f"    - {interaction}")

print(f"\n 5. Variables catégorielles encodées : {len(transformations_log.get('encoded_categorical', []))}")
for encoded in transformations_log.get('encoded_categorical', []):
    print(f"    - {encoded}")

print(f"\n 6. Variables normalisées : {len(transformations_log.get('normalized', []))}")
for norm in transformations_log.get('normalized', []):
    print(f"    - {norm['variable']} : {norm['method']} (range {norm['range']})")

print(f"\n 7. Variables standardisées : {len(transformations_log.get('standardized', []))}")
for std in transformations_log.get('standardized', []):
    print(f"    - {std['variable']} : {std['method']} (mean=0, std=1)")

# Sauvegarder le log des transformations dans un fichier
import json
try:
    with open('transformations_log.json', 'w', encoding='utf-8') as f:
        json.dump(transformations_log, f, indent=2, ensure_ascii=False)
    print(f"\n Log des transformations sauvegardé : transformations_log.json")
except Exception as e:
    print(f"\n Erreur lors de la sauvegarde du log : {e}")

# -------------------------------
# 8. Nettoyage et résumé final
# -------------------------------
print("\n" + "="*60)
print("8. RÉSUMÉ FINAL DU FEATURE ENGINEERING")
print("="*60)

new_cols = [col for col in df.columns if col not in original_cols]
print(f"\n Statistiques :")
print(f"   - Colonnes initiales : {len(original_cols)}")
print(f"   - Nouvelles colonnes créées : {len(new_cols)}")
print(f"   - Total colonnes finales : {len(df.columns)}")

print(f"\n Nouvelles variables créées ({len(new_cols)}) :")
for i, col in enumerate(new_cols, 1):
    print(f"   {i}. {col}")

# Sauvegarder le dataset avec les nouvelles features
output_file = 'fraude_engineered.xlsx'
try:
    df.to_excel(output_file, index=False)
    print(f"\n Dataset avec features engineering sauvegardé : {output_file}")
except Exception as e:
    print(f"\n Erreur lors de la sauvegarde : {e}")
    # Alternative : sauvegarder en CSV
    try:
        output_file = 'fraude_engineered.csv'
        df.to_csv(output_file, index=False)
        print(f" Dataset sauvegardé en CSV : {output_file}")
    except Exception as e2:
        print(f" Erreur lors de la sauvegarde CSV : {e2}")

print("\n" + "="*60)
print(" FEATURE ENGINEERING TERMINÉ")
print("="*60)
print("\n Le dataset enrichi est prêt pour l'analyse et la modélisation.")
print(" Fichier de sortie : fraude_engineered.xlsx (ou .csv)")

