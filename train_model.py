import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib

# Charger les données
df = pd.read_csv("train.csv")
df = df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)

y = df['Survived']
X = df.drop('Survived', axis=1)

# Encodage des variables catégorielles
X = pd.get_dummies(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=123
)

# Standardisation des variables numériques
num_cols = ['Age', 'Fare', 'SibSp', 'Parch']
scaler = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

# Modèle
clf = RandomForestClassifier()
clf.fit(X_train, y_train)

# SAUVEGARDE DU MODELE SELON LE COURS
import joblib
joblib.dump(clf, "model")

# FIN DU SCRIPT
print("Modèle entraîné et enregistré sous le nom 'model'")
