import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from model.rna_model import create_model
import os

# 1. Carregar dados
df = pd.read_csv("data/pokemon.csv")
features_raw = df[["HP", "Attack", "Defense", "Speed", "Sp. Atk", "Sp. Def"]]
scaler = MinMaxScaler()
features = scaler.fit_transform(features_raw)

labels = df["Legendary"]  # ou "Legendary", etc.
le = LabelEncoder()
labels_encoded = le.fit_transform(labels)
labels_categorical = to_categorical(labels_encoded)

X_train, X_test, y_train, y_test = train_test_split(
    features, labels_categorical, test_size=0.2, random_state=42
)

# 2. Criar modelo
model = create_model(input_shape=X_train.shape[1], output_shape=labels_categorical.shape[1])

# 3. Treinar
model.fit(X_train, y_train, epochs=100, batch_size=8, validation_split=0.1)

# 4. Salvar modelo
save_path = "model/checkpoints"
os.makedirs(save_path, exist_ok=True)
model.save_weights(os.path.join(save_path, "pokemons_weights.weights.h5"))

# 5. Teste com 1000 previsões
acertos = 0
total = 100

for _ in range(total):
    idx = np.random.randint(0, len(features))
    entrada = features[idx].reshape(1, -1)  # Garantir shape correto

    try:
        pred = model.predict(entrada, verbose=0)
        pred_label = le.inverse_transform([pred.argmax()])[0]
        real_label = le.inverse_transform([labels_encoded[idx]])[0]

        if pred_label == real_label:
            acertos += 1

    except Exception as e:
        print(f"Erro na previsão #{_}: {e}")
        continue

print(f"\nTotal de acertos: {acertos}/{total} ({(acertos/total)*100:.2f}%)")
