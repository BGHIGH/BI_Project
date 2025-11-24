# ================================
# Étape 3 : Analyse statistique complète
# ================================

# Importation des librairies
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import ttest_ind, chi2_contingency
import warnings
warnings.filterwarnings('ignore')

# Configuration des graphiques
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    try:
        plt.style.use('seaborn-darkgrid')
    except:
        plt.style.use('default')
sns.set_palette("husl")

# -------------------------------
# 1. Chargement et préparation des données
# -------------------------------
print("="*60)
print("ANALYSE STATISTIQUE COMPLÈTE - DÉTECTION DE FRAUDE")
print("="*60)

df = pd.read_excel('fraude.xlsx')

# Conversion Timestamp et création de features temporelles
if 'Timestamp' in df.columns:
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df['Hour'] = df['Timestamp'].dt.hour
    df['DayOfWeek'] = df['Timestamp'].dt.dayofweek  # 0 = Lundi, 6 = Dimanche
    df['DayName'] = df['Timestamp'].dt.day_name()
    df['Month'] = df['Timestamp'].dt.month
    df['MonthName'] = df['Timestamp'].dt.month_name()
    df['Day'] = df['Timestamp'].dt.day
    df['Year'] = df['Timestamp'].dt.year
    print("\n Features temporelles créées : Hour, DayOfWeek, DayName, Month, MonthName, Day, Year")

# Identification des colonnes numériques et catégorielles
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

print(f"\n Colonnes numériques ({len(numeric_cols)}) : {numeric_cols}")
print(f" Colonnes catégorielles ({len(categorical_cols)}) : {categorical_cols}")

# -------------------------------
# 2. Statistiques descriptives globales
# -------------------------------
print("\n🔹 Statistiques descriptives :")
print(df.describe())

# -------------------------------
# 3. Analyse de toutes les variables numériques
# -------------------------------
print("\n" + "="*60)
print("3. ANALYSE DES VARIABLES NUMÉRIQUES")
print("="*60)

# Exclure Fraud_Label et les colonnes temporelles de l'analyse
numeric_features = [col for col in numeric_cols 
                    if col not in ['Fraud_Label', 'DayOfWeek', 'Month', 'Day', 'Year'] 
                    and col in df.columns]

print(f"\n Variables numériques à analyser ({len(numeric_features)}) : {numeric_features}")

if 'Fraud_Label' in df.columns:
    for feature in numeric_features:
        print(f"\n{'='*60}")
        print(f"🔹 Analyse de : {feature}")
        print(f"{'='*60}")
        
        # Statistiques descriptives
        print(f"\n Statistiques descriptives pour {feature} :")
        stats_desc = df[feature].describe()
        print(stats_desc)
        
        # Statistiques par classe (fraude vs normal)
        if df['Fraud_Label'].nunique() == 2:
            print(f"\n Statistiques par classe (fraude vs normal) :")
            stats_by_class = df.groupby('Fraud_Label')[feature].describe()
            print(stats_by_class)
            
            # Test t de Student pour comparer les moyennes
            normal_values = df[df['Fraud_Label'] == 0][feature].dropna()
            fraud_values = df[df['Fraud_Label'] == 1][feature].dropna()
            
            if len(normal_values) > 0 and len(fraud_values) > 0:
                t_stat, p_value = ttest_ind(normal_values, fraud_values)
                print(f"\n Test t de Student :")
                print(f"   - Statistique t : {t_stat:.4f}")
                print(f"   - p-value : {p_value:.6f}")
                if p_value < 0.05:
                    print(f"   -  Différence significative (p < 0.05)")
                else:
                    print(f"   -  Pas de différence significative (p >= 0.05)")
        
        # Visualisations
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'Analyse complète de {feature}', fontsize=16, fontweight='bold')
        
        # 1. Histogramme global
        axes[0, 0].hist(df[feature].dropna(), bins=50, edgecolor='black', alpha=0.7)
        axes[0, 0].set_title(f'Distribution de {feature}')
        axes[0, 0].set_xlabel(feature)
        axes[0, 0].set_ylabel('Fréquence')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Boxplot par classe
        if 'Fraud_Label' in df.columns:
            df.boxplot(column=feature, by='Fraud_Label', ax=axes[0, 1])
            axes[0, 1].set_title(f'{feature} par classe (fraude vs normal)')
            axes[0, 1].set_xlabel('Classe (0 = normal, 1 = fraude)')
            axes[0, 1].set_ylabel(feature)
            axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Violin plot pour comparer les distributions
        if 'Fraud_Label' in df.columns:
            sns.violinplot(x='Fraud_Label', y=feature, data=df, ax=axes[1, 0])
            axes[1, 0].set_title(f'Distribution de {feature} par classe')
            axes[1, 0].set_xlabel('Classe (0 = normal, 1 = fraude)')
            axes[1, 0].set_ylabel(feature)
        
        # 4. Q-Q plot pour vérifier la normalité
        from scipy.stats import probplot
        probplot(df[feature].dropna(), dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title(f'Q-Q Plot de {feature} (test de normalité)')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        try:
            plt.savefig(f'analyse_{feature}.png', dpi=300, bbox_inches='tight')
            print(f" Graphiques sauvegardés dans 'analyse_{feature}.png'")
        except Exception as e:
            print(f" Erreur lors de la sauvegarde de 'analyse_{feature}.png': {e}")
        finally:
            plt.close()

# -------------------------------
# 4. Analyse temporelle complète
# -------------------------------
print("\n" + "="*60)
print("4. ANALYSE TEMPORELLE")
print("="*60)

if 'Hour' in df.columns and 'Fraud_Label' in df.columns:
    # 4.1 Analyse par heure
    print("\n Analyse par heure de la journée")
    plt.figure(figsize=(12,5))
    sns.countplot(x='Hour', hue='Fraud_Label', data=df)
    plt.title("Transactions par heure (fraude vs normal)", fontsize=14, fontweight='bold')
    plt.xlabel("Heure de la journée", fontsize=12)
    plt.ylabel("Nombre de transactions", fontsize=12)
    plt.legend(title='Type', labels=['Normal', 'Fraude'])
    plt.tight_layout()
    try:
        plt.savefig('fraude_par_heure.png', dpi=300, bbox_inches='tight')
        print(" Graphique sauvegardé : fraude_par_heure.png")
    except Exception as e:
        print(f" Erreur lors de la sauvegarde : {e}")
    finally:
        plt.close()

    taux_fraude_par_heure = df.groupby('Hour')['Fraud_Label'].mean()
    print("\n🔹 Taux de fraude par heure :")
    print(taux_fraude_par_heure.round(4))
    
    # Graphique du taux de fraude par heure
    plt.figure(figsize=(12,5))
    taux_fraude_par_heure.plot(kind='line', marker='o', linewidth=2, markersize=8)
    plt.title("Taux de fraude par heure de la journée", fontsize=14, fontweight='bold')
    plt.xlabel("Heure de la journée", fontsize=12)
    plt.ylabel("Taux de fraude", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    try:
        plt.savefig('taux_fraude_par_heure.png', dpi=300, bbox_inches='tight')
        print(" Graphique sauvegardé : taux_fraude_par_heure.png")
    except Exception as e:
        print(f" Erreur lors de la sauvegarde : {e}")
    finally:
        plt.close()

# 4.2 Analyse par jour de la semaine
if 'DayName' in df.columns and 'Fraud_Label' in df.columns:
    print("\n Analyse par jour de la semaine")
    # Ordre des jours
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    df['DayName'] = pd.Categorical(df['DayName'], categories=day_order, ordered=True)
    
    plt.figure(figsize=(12,5))
    sns.countplot(x='DayName', hue='Fraud_Label', data=df, order=day_order)
    plt.title("Transactions par jour de la semaine (fraude vs normal)", fontsize=14, fontweight='bold')
    plt.xlabel("Jour de la semaine", fontsize=12)
    plt.ylabel("Nombre de transactions", fontsize=12)
    plt.xticks(rotation=45)
    plt.legend(title='Type', labels=['Normal', 'Fraude'])
    plt.tight_layout()
    try:
        plt.savefig('fraude_par_jour_semaine.png', dpi=300, bbox_inches='tight')
        print(" Graphique sauvegardé : fraude_par_jour_semaine.png")
    except Exception as e:
        print(f" Erreur lors de la sauvegarde : {e}")
    finally:
        plt.close()
    
    taux_fraude_par_jour = df.groupby('DayName')['Fraud_Label'].mean()
    print("\n🔹 Taux de fraude par jour de la semaine :")
    print(taux_fraude_par_jour.round(4))

# 4.3 Analyse par mois
if 'MonthName' in df.columns and 'Fraud_Label' in df.columns:
    print("\n Analyse par mois")
    month_order = ['January', 'February', 'March', 'April', 'May', 'June', 
                   'July', 'August', 'September', 'October', 'November', 'December']
    df['MonthName'] = pd.Categorical(df['MonthName'], categories=month_order, ordered=True)
    
    plt.figure(figsize=(12,5))
    sns.countplot(x='MonthName', hue='Fraud_Label', data=df, order=month_order)
    plt.title("Transactions par mois (fraude vs normal)", fontsize=14, fontweight='bold')
    plt.xlabel("Mois", fontsize=12)
    plt.ylabel("Nombre de transactions", fontsize=12)
    plt.xticks(rotation=45)
    plt.legend(title='Type', labels=['Normal', 'Fraude'])
    plt.tight_layout()
    try:
        plt.savefig('fraude_par_mois.png', dpi=300, bbox_inches='tight')
        print(" Graphique sauvegardé : fraude_par_mois.png")
    except Exception as e:
        print(f" Erreur lors de la sauvegarde : {e}")
    finally:
        plt.close()
    
    taux_fraude_par_mois = df.groupby('MonthName')['Fraud_Label'].mean()
    print("\n🔹 Taux de fraude par mois :")
    print(taux_fraude_par_mois.round(4))

# -------------------------------
# 5. Analyse des variables catégorielles avec tests statistiques
# -------------------------------
print("\n" + "="*60)
print("5. ANALYSE DES VARIABLES CATÉGORIELLES")
print("="*60)

# Identifier les variables catégorielles pertinentes (exclure les colonnes temporelles créées)
categorical_features = [col for col in categorical_cols 
                       if col not in ['DayName', 'MonthName'] 
                       and col in df.columns]

print(f"\n Variables catégorielles à analyser : {categorical_features}")

for cat_feature in categorical_features:
    if 'Fraud_Label' in df.columns:
        print(f"\n{'='*60}")
        print(f"🔹 Analyse de : {cat_feature}")
        print(f"{'='*60}")
        
        # Table de contingence
        contingency_table = pd.crosstab(df[cat_feature], df['Fraud_Label'], margins=True)
        print(f"\n Table de contingence ({cat_feature} vs Fraud_Label) :")
        print(contingency_table)
        
        # Taux de fraude par catégorie
        taux_fraude = df.groupby(cat_feature)['Fraud_Label'].mean()
        print(f"\n Taux de fraude par {cat_feature} :")
        print(taux_fraude.round(4))
        
        # Test du Chi-deux
        contingency_table_test = pd.crosstab(df[cat_feature], df['Fraud_Label'])
        if contingency_table_test.shape[0] > 1 and contingency_table_test.shape[1] > 1:
            chi2, p_value, dof, expected = chi2_contingency(contingency_table_test)
            print(f"\n Test du Chi-deux :")
            print(f"   - Statistique Chi² : {chi2:.4f}")
            print(f"   - Degrés de liberté : {dof}")
            print(f"   - p-value : {p_value:.6f}")
            if p_value < 0.05:
                print(f"   - Association significative (p < 0.05)")
            else:
                print(f"   - Pas d'association significative (p >= 0.05)")
        
        # Visualisation
        plt.figure(figsize=(10,6))
        sns.countplot(x=cat_feature, hue='Fraud_Label', data=df)
        plt.title(f"Distribution de {cat_feature} par classe (fraude vs normal)", 
                 fontsize=14, fontweight='bold')
        plt.xlabel(cat_feature, fontsize=12)
        plt.ylabel("Nombre de transactions", fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.legend(title='Type', labels=['Normal', 'Fraude'])
        plt.tight_layout()
        try:
            plt.savefig(f'analyse_{cat_feature}.png', dpi=300, bbox_inches='tight')
            print(f" Graphique sauvegardé : analyse_{cat_feature}.png")
        except Exception as e:
            print(f" Erreur lors de la sauvegarde de 'analyse_{cat_feature}.png': {e}")
        finally:
            plt.close()
        
        # Graphique du taux de fraude
        plt.figure(figsize=(10,6))
        taux_fraude.plot(kind='bar', color='coral', edgecolor='black')
        plt.title(f"Taux de fraude par {cat_feature}", fontsize=14, fontweight='bold')
        plt.xlabel(cat_feature, fontsize=12)
        plt.ylabel("Taux de fraude", fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        try:
            plt.savefig(f'taux_fraude_{cat_feature}.png', dpi=300, bbox_inches='tight')
            print(f" Graphique sauvegardé : taux_fraude_{cat_feature}.png")
        except Exception as e:
            print(f" Erreur lors de la sauvegarde de 'taux_fraude_{cat_feature}.png': {e}")
        finally:
            plt.close()

# -------------------------------
# 6. Analyse de corrélations numériques complète
# -------------------------------
print("\n" + "="*60)
print("6. ANALYSE DES CORRÉLATIONS")
print("="*60)

# Utiliser toutes les colonnes numériques disponibles
correlation_cols = [col for col in numeric_cols 
                   if col not in ['DayOfWeek', 'Month', 'Day', 'Year'] 
                   and col in df.columns]

if len(correlation_cols) > 1:
    print(f"\n Variables incluses dans l'analyse de corrélation : {correlation_cols}")
    
    # Matrice de corrélation
    corr = df[correlation_cols].corr()
    
    plt.figure(figsize=(12,10))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", 
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title("Matrice de corrélation (variables numériques)", 
             fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    try:
        plt.savefig('matrice_correlation.png', dpi=300, bbox_inches='tight')
        print(" Graphique sauvegardé : matrice_correlation.png")
    except Exception as e:
        print(f" Erreur lors de la sauvegarde : {e}")
    finally:
        plt.close()
    
    # Corrélations avec Fraud_Label
    if 'Fraud_Label' in correlation_cols:
        print("\n🔹 Corrélations avec Fraud_Label :")
        fraud_corr = corr['Fraud_Label'].sort_values(ascending=False)
        print(fraud_corr.round(4))
        
        # Graphique des corrélations avec Fraud_Label
        plt.figure(figsize=(10,6))
        fraud_corr_plot = fraud_corr.drop('Fraud_Label')
        fraud_corr_plot.plot(kind='barh', color=['red' if x < 0 else 'green' for x in fraud_corr_plot])
        plt.title("Corrélations avec Fraud_Label", fontsize=14, fontweight='bold')
        plt.xlabel("Coefficient de corrélation", fontsize=12)
        plt.ylabel("Variables", fontsize=12)
        plt.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
        plt.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        try:
            plt.savefig('correlations_fraud_label.png', dpi=300, bbox_inches='tight')
            print(" Graphique sauvegardé : correlations_fraud_label.png")
        except Exception as e:
            print(f" Erreur lors de la sauvegarde : {e}")
        finally:
            plt.close()
else:
    print("\n Pas assez de colonnes numériques disponibles pour la matrice de corrélation")

# -------------------------------
# 7. Détection et analyse des outliers
# -------------------------------
print("\n" + "="*60)
print("7. DÉTECTION DES OUTLIERS")
print("="*60)

outlier_features = [col for col in numeric_features if col in df.columns]

for feature in outlier_features[:5]:  # Limiter à 5 pour éviter trop de graphiques
    print(f"\n🔹 Analyse des outliers pour : {feature}")
    
    # Méthode IQR
    Q1 = df[feature].quantile(0.25)
    Q3 = df[feature].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df[(df[feature] < lower_bound) | (df[feature] > upper_bound)]
    outlier_count = len(outliers)
    outlier_percentage = (outlier_count / len(df)) * 100
    
    print(f"   - Outliers détectés (méthode IQR) : {outlier_count} ({outlier_percentage:.2f}%)")
    print(f"   - Limites : [{lower_bound:.2f}, {upper_bound:.2f}]")
    
    if 'Fraud_Label' in df.columns and outlier_count > 0:
        fraud_in_outliers = outliers['Fraud_Label'].mean() if len(outliers) > 0 else 0
        fraud_in_normal = df[~df.index.isin(outliers.index)]['Fraud_Label'].mean()
        print(f"   - Taux de fraude dans les outliers : {fraud_in_outliers:.4f}")
        print(f"   - Taux de fraude dans les valeurs normales : {fraud_in_normal:.4f}")
    
    # Visualisation
    if 'Fraud_Label' in df.columns:
        plt.figure(figsize=(8,5))
        sns.boxplot(x='Fraud_Label', y=feature, data=df)
        plt.title(f"Outliers de {feature} par classe (fraude vs normal)", 
                 fontsize=14, fontweight='bold')
        plt.xlabel("Classe (0 = normal, 1 = fraude)", fontsize=12)
        plt.ylabel(feature, fontsize=12)
        plt.tight_layout()
        try:
            plt.savefig(f'outliers_{feature}.png', dpi=300, bbox_inches='tight')
            print(f" Graphique sauvegardé : outliers_{feature}.png")
        except Exception as e:
            print(f" Erreur lors de la sauvegarde de 'outliers_{feature}.png': {e}")
        finally:
            plt.close()

# -------------------------------
# 8. RÉSUMÉ ET CONCLUSIONS
# -------------------------------
print("\n" + "="*60)
print("8. RÉSUMÉ ET CONCLUSIONS")
print("="*60)

summary = {
    "Dataset": {
        "Nombre total de transactions": len(df),
        "Nombre de variables": len(df.columns),
        "Variables numériques": len(numeric_features),
        "Variables catégorielles": len(categorical_features)
    }
}

if 'Fraud_Label' in df.columns:
    fraud_count = df['Fraud_Label'].sum()
    normal_count = len(df) - fraud_count
    fraud_rate = (fraud_count / len(df)) * 100
    
    summary["Distribution des classes"] = {
        "Transactions normales": f"{normal_count} ({100-fraud_rate:.2f}%)",
        "Transactions frauduleuses": f"{fraud_count} ({fraud_rate:.2f}%)",
        "Ratio": f"1:{normal_count/fraud_count:.1f}" if fraud_count > 0 else "N/A"
    }
    
    print("\n RÉSUMÉ DU DATASET :")
    for section, data in summary.items():
        print(f"\n{section} :")
        for key, value in data.items():
            print(f"  - {key} : {value}")

# Identifier les variables les plus importantes
print("\n VARIABLES LES PLUS IMPORTANTES :")

if 'Fraud_Label' in df.columns:
    # Pour les variables numériques : corrélations
    if len(correlation_cols) > 1 and 'Fraud_Label' in correlation_cols:
        print("\n Variables numériques (par corrélation avec Fraud_Label) :")
        fraud_corr_sorted = corr['Fraud_Label'].abs().sort_values(ascending=False)
        fraud_corr_sorted = fraud_corr_sorted.drop('Fraud_Label')
        for var, corr_val in fraud_corr_sorted.head(5).items():
            print(f"  - {var} : {corr_val:.4f}")
    
    # Pour les variables catégorielles : taux de fraude
    print("\n Variables catégorielles (par variation du taux de fraude) :")
    for cat_feature in categorical_features[:3]:  # Limiter à 3
        if cat_feature in df.columns:
            taux = df.groupby(cat_feature)['Fraud_Label'].mean()
            variation = taux.max() - taux.min()
            print(f"  - {cat_feature} : variation de {variation:.4f}")

print("\n" + "="*60)
print(" ANALYSE STATISTIQUE TERMINÉE")
print("="*60)
print("\n Tous les graphiques ont été sauvegardés dans le répertoire courant.")
print(" Consultez les résultats ci-dessus pour les détails complets de l'analyse.")
print("="*60)
