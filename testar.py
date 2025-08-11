import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from model.rna_model import create_model

# 1. Carregar os dados novamente para recriar o LabelEncoder
df = pd.read_csv("data/pokemon.csv")
labels = df["Name"]

le = LabelEncoder()
labels_encoded = le.fit_transform(labels)

# 2. Criar o modelo e carregar os pesos
model = create_model(input_shape=6, output_shape=len(le.classes_))
model.load_weights("pokemon_weights.h5")

# 3. Aplicar o mesmo MinMaxScaler dos dados de treino
scaler = MinMaxScaler()
features_raw = df[["HP", "Attack", "Defense", "Speed", "Sp. Atk", "Sp. Def"]]
scaler.fit(features_raw)  # Treina o scaler com os dados originais

# 4. Testar com um Pokémon manualmente
entrada = np.array([[106, 90, 130, 90, 154, 110]]) 
entrada_normalizada = scaler.transform(entrada)

# 5. Fazer a previsão
pred = model.predict(entrada_normalizada)
classe = le.inverse_transform([np.argmax(pred)])[0]

print(f"O modelo acha que é do tipo: {classe}")
print(f"Confiança: {np.max(pred)*100:.2f}%")
