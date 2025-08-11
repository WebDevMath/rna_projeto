import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from model.rna_model import create_model


# 1. Carregar o dataset
df = pd.read_csv("data/pokemon.csv")

# 2. Selecionar colunas de entrada e saída
# Selecionar os atributos numéricos
features_raw = df[["HP", "Attack", "Defense", "Speed", "Sp. Atk", "Sp. Def"]]

# Aplicar normalização
scaler = MinMaxScaler()
features = scaler.fit_transform(features_raw)

labels = df["Type 1"]  # Pode ser também "Type 1" ou "Generation"

# 3. Codificar os nomes dos pokémons (transformar em números)
le = LabelEncoder()
labels_encoded = le.fit_transform(labels)
labels_categorical = to_categorical(labels_encoded)

# 4. Dividir treino e teste
X_train, X_test, y_train, y_test = train_test_split(features, labels_categorical, test_size=0.2, random_state=42)

# 5. Criar e treinar o modelo
model = create_model(input_shape=X_train.shape[1], output_shape=labels_categorical.shape[1])
model.fit(X_train, y_train, epochs=200, validation_split=0.2)

# 6. Avaliar
loss, acc = model.evaluate(X_test, y_test)
print(f"Acurácia: {acc:.2f}")