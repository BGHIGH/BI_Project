# ================================
# Data Splitting - Division des données
# ================================


# Importation des librairies
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("DATA SPLITTING - DIVISION DES DONNÉES")
print("="*60)

# -------------------------------
# 1. Chargement des données
# -------------------------------
print("\n" + "="*60)
print("1. CHARGEMENT DES DONNÉES")
print("="*60)

# Essayer de charger le dataset avec features engineering, sinon le dataset original
try:
    df = pd.read_excel('fraude_engineered.xlsx')
    print(" Dataset chargé : fraude_engineered.xlsx (avec features engineering)")
except:
    try:
        df = pd.read_excel('fraude.xlsx')
        print(" Dataset chargé : fraude.xlsx (dataset original)")
    except Exception as e:
        print(f" Erreur lors du chargement : {e}")
        exit(1)

print(f" Dimensions : {df.shape[0]} lignes × {df.shape[1]} colonnes")

# -------------------------------
# 2. Préparation des données pour le splitting
# -------------------------------
print("\n" + "="*60)
print("2. PRÉPARATION DES DONNÉES")
print("="*60)

# Vérifier la présence de la variable cible
if 'Fraud_Label' not in df.columns:
    print(" ERREUR : Colonne 'Fraud_Label' non trouvée")
    exit(1)

# Afficher la distribution des classes
print("\n Distribution de la variable cible (Fraud_Label) :")
class_distribution = df['Fraud_Label'].value_counts()
print(class_distribution)
print("\n Pourcentages :")
class_percentages = df['Fraud_Label'].value_counts(normalize=True) * 100
print(class_percentages)

# Séparer les features et la target
# Exclure les colonnes qui ne sont pas des features (identifiants, target)
exclude_cols = ['Fraud_Label', 'Transaction_ID', 'User_ID', 'Timestamp']

# Identifier les colonnes de features
feature_cols = [col for col in df.columns if col not in exclude_cols]

X = df[feature_cols]
y = df['Fraud_Label']

print(f"\n Features (X) : {X.shape[1]} colonnes")
print(f" Target (y) : {y.shape[0]} échantillons")

# -------------------------------
# 3. Split Train/Test (80/20)
# -------------------------------
print("\n" + "="*60)
print("3. DIVISION TRAIN/TEST")
print("="*60)


# Pour automatisation, on utilise 80/20
test_size = 0.2  # 20% pour le test, 80% pour le train
random_state = 42  # Pour la reproductibilité

print(f" Ratio de division : {(1-test_size)*100:.0f}% Train / {test_size*100:.0f}% Test")
print(f" Random state : {random_state} (pour reproductibilité)")
print(f" Stratification : Oui (pour préserver la distribution des classes)")

# Split avec stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=test_size, 
    random_state=random_state,
    stratify=y,  # Stratification pour préserver la distribution
    shuffle=True
)

print("\n Résultats de la division Train/Test :")
print(f" Training set : {X_train.shape[0]} échantillons ({X_train.shape[0]/len(df)*100:.1f}%)")
print(f" Test set : {X_test.shape[0]} échantillons ({X_test.shape[0]/len(df)*100:.1f}%)")

# Vérifier la distribution des classes dans chaque set
print("\n Distribution des classes dans le Training set :")
train_dist = y_train.value_counts()
print(train_dist)
print(" Pourcentages :")
print(y_train.value_counts(normalize=True) * 100)

print("\n Distribution des classes dans le Test set :")
test_dist = y_test.value_counts()
print(test_dist)
print(" Pourcentages :")
print(y_test.value_counts(normalize=True) * 100)

# -------------------------------
# 4. Split Train/Validation (optionnel)
# -------------------------------
print("\n" + "="*60)
print("4. DIVISION TRAIN/VALIDATION (OPTIONNEL)")
print("="*60)

# Créer un validation set à partir du training set (20% du training = 16% du total)
validation_size = 0.2  # 20% du training set pour la validation

print(f" Création d'un Validation set : {validation_size*100:.0f}% du Training set")
print(f" Résultat final : ~64% Train / ~16% Validation / ~20% Test")

X_train_final, X_val, y_train_final, y_val = train_test_split(
    X_train, y_train,
    test_size=validation_size,
    random_state=random_state,
    stratify=y_train,  # Stratification pour préserver la distribution
    shuffle=True
)

print("\n Résultats de la division finale :")
print(f" Training set : {X_train_final.shape[0]} échantillons ({X_train_final.shape[0]/len(df)*100:.1f}%)")
print(f" Validation set : {X_val.shape[0]} échantillons ({X_val.shape[0]/len(df)*100:.1f}%)")
print(f" Test set : {X_test.shape[0]} échantillons ({X_test.shape[0]/len(df)*100:.1f}%)")

# Vérifier la distribution des classes dans le validation set
print("\n Distribution des classes dans le Validation set :")
val_dist = y_val.value_counts()
print(val_dist)
print(" Pourcentages :")
print(y_val.value_counts(normalize=True) * 100)

# -------------------------------
# 5. Sauvegarde des datasets
# -------------------------------
print("\n" + "="*60)
print("5. SAUVEGARDE DES DATASETS")
print("="*60)

# Créer des DataFrames complets avec les features et la target
train_df = X_train_final.copy()
train_df['Fraud_Label'] = y_train_final.values

val_df = X_val.copy()
val_df['Fraud_Label'] = y_val.values

test_df = X_test.copy()
test_df['Fraud_Label'] = y_test.values

# Sauvegarder en Excel
try:
    train_df.to_excel('train_set.xlsx', index=False)
    print(" Training set sauvegardé : train_set.xlsx")
except Exception as e:
    print(f" Erreur lors de la sauvegarde du training set : {e}")

try:
    val_df.to_excel('validation_set.xlsx', index=False)
    print(" Validation set sauvegardé : validation_set.xlsx")
except Exception as e:
    print(f" Erreur lors de la sauvegarde du validation set : {e}")

try:
    test_df.to_excel('test_set.xlsx', index=False)
    print(" Test set sauvegardé : test_set.xlsx")
except Exception as e:
    print(f" Erreur lors de la sauvegarde du test set : {e}")

# Sauvegarder aussi en CSV (plus léger)
try:
    train_df.to_csv('train_set.csv', index=False)
    val_df.to_csv('validation_set.csv', index=False)
    test_df.to_csv('test_set.csv', index=False)
    print("\n Datasets également sauvegardés en CSV")
except Exception as e:
    print(f" Erreur lors de la sauvegarde CSV : {e}")

# -------------------------------
# 6. Résumé et statistiques
# -------------------------------
print("\n" + "="*60)
print("6. RÉSUMÉ ET STATISTIQUES")
print("="*60)

summary = {
    'Dataset': {
        'Total échantillons': len(df),
        'Nombre de features': len(feature_cols),
        'Distribution originale': {
            'Normal (0)': int(class_distribution[0]),
            'Fraud (1)': int(class_distribution[1]),
            'Taux de fraude': f"{class_percentages[1]:.2f}%"
        }
    },
    'Training Set': {
        'Échantillons': len(X_train_final),
        'Pourcentage': f"{len(X_train_final)/len(df)*100:.1f}%",
        'Normal (0)': int(y_train_final.value_counts()[0]),
        'Fraud (1)': int(y_train_final.value_counts()[1]),
        'Taux de fraude': f"{y_train_final.value_counts(normalize=True)[1]*100:.2f}%"
    },
    'Validation Set': {
        'Échantillons': len(X_val),
        'Pourcentage': f"{len(X_val)/len(df)*100:.1f}%",
        'Normal (0)': int(y_val.value_counts()[0]),
        'Fraud (1)': int(y_val.value_counts()[1]),
        'Taux de fraude': f"{y_val.value_counts(normalize=True)[1]*100:.2f}%"
    },
    'Test Set': {
        'Échantillons': len(X_test),
        'Pourcentage': f"{len(X_test)/len(df)*100:.1f}%",
        'Normal (0)': int(y_test.value_counts()[0]),
        'Fraud (1)': int(y_test.value_counts()[1]),
        'Taux de fraude': f"{y_test.value_counts(normalize=True)[1]*100:.2f}%"
    }
}

print("\n RÉSUMÉ COMPLET :")
for section, data in summary.items():
    print(f"\n {section} :")
    for key, value in data.items():
        if isinstance(value, dict):
            print(f"   {key} :")
            for k, v in value.items():
                print(f"     - {k} : {v}")
        else:
            print(f"   - {key} : {value}")

# Vérifier que la stratification a bien fonctionné
print("\n VÉRIFICATION DE LA STRATIFICATION :")
original_fraud_rate = class_percentages[1]
train_fraud_rate = y_train_final.value_counts(normalize=True)[1] * 100
val_fraud_rate = y_val.value_counts(normalize=True)[1] * 100
test_fraud_rate = y_test.value_counts(normalize=True)[1] * 100

print(f" Taux de fraude original : {original_fraud_rate:.2f}%")
print(f" Taux de fraude Training : {train_fraud_rate:.2f}% (différence : {abs(original_fraud_rate - train_fraud_rate):.2f}%)")
print(f" Taux de fraude Validation : {val_fraud_rate:.2f}% (différence : {abs(original_fraud_rate - val_fraud_rate):.2f}%)")
print(f" Taux de fraude Test : {test_fraud_rate:.2f}% (différence : {abs(original_fraud_rate - test_fraud_rate):.2f}%)")

if all(abs(original_fraud_rate - rate) < 1.0 for rate in [train_fraud_rate, val_fraud_rate, test_fraud_rate]):
    print("\n Stratification réussie : distribution préservée dans tous les sets !")
else:
    print("\n Attention : légères variations dans la distribution (normal avec de grands datasets)")

print("\n" + "="*60)
print(" DATA SPLITTING TERMINÉ")
print("="*60)
print("\n Fichiers créés :")
print("   - train_set.xlsx / train_set.csv")
print("   - validation_set.xlsx / validation_set.csv")
print("   - test_set.xlsx / test_set.csv")
print("\n Les datasets sont prêts pour l'entraînement et l'évaluation des modèles.")

