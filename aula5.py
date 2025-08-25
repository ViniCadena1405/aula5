import pandas as pd
import pipeline as pp

df = pd.read_csv("dataset_educacao_graduacao_brasil_500.csv")

df.info()

df.describe()

df.isnull().sum()

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

alvo = "Risco_Evasao"
#coluna alvo
varAlvo = df[alvo].astype(int)
#colunas de análise
x = df.drop(columns = [alvo])

#colunas numéricas
num_cols = x.select_dtypes(include = ["int64", "float64"]).columns.to_list()
#colunas categóricas
cat_cols = [col for col in x.columns if col not in num_cols]

#pipeline para colunas numéricas
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy = "median")),
    ("scaler", StandardScaler())
])

#pipeline para colunas categóricas
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy = "most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown = "ignore"))
])

processor = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipeline, cat_cols)
])

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

def treinar_knn(treino_x, treino_y, n_vizinhos = 5, processor = None):
    if processor is not None:
        modelo = Pipeline([
            ("prep", processor),
            ("knn", KNeighborsClassifier(n_neighbors = n_vizinhos))
        ])
    else:
        modelo = KNeighborsClassifier(n_neighbors = n_vizinhos)
    
    modelo.fit(treino_x, treino_y)
    return modelo

treino_x, teste_x, treino_y, teste_y = train_test_split(x, varAlvo, test_size = 0.2, random_state = 42)

modelo = treinar_knn(treino_x, treino_y, n_vizinhos = 3, processor = processor)
y_prev = modelo.predict(teste_x)

print(accuracy_score(teste_y, y_prev))

knn = Pipeline([
    ("prep", processor),
    ("knn", KNeighborsClassifier(n_neighbors = 3, metric = "manhattan"))
])

knn.fit(treino_x, treino_y)

y_pred = knn.predict(teste_x)

import matplotlib.pyplot as plt

ks = range(1, 21)

treino_acc = []
teste_acc = []

for k in ks:
    kn = Pipeline([
        ("prep", processor),
        ("knn", KNeighborsClassifier(n_neighbors = k))
    ])

    kn.fit(treino_x, treino_y)

    treino_acc.append(accuracy_score(treino_y, kn.predict(treino_x)))
    teste_acc.append(accuracy_score(teste_y, kn.predict(teste_x)))

plt.plot(ks, treino_acc, label = "Treino", marker = "o")
plt.plot(ks, teste_acc, label = "Teste", marker = "o")
plt.xlabel("Número de vizinhos (k)")
plt.ylabel("Acurácia")
plt.title("Curvas do desempenho")
plt.legend()
plt.grid(True)
plt.show()

from sklearn.metrics import confusion_matrix, classification_report

print(accuracy_score(teste_y, y_prev))
print(classification_report(teste_y, y_prev))
print(confusion_matrix(teste_y, y_prev))
