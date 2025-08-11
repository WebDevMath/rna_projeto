import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from model.rna_model import create_model
from tensorflow.keras.callbacks import EarlyStopping

# 1. Carregar o dataset
df = pd.read_csv("data/pokemon.csv")

# 2. Selecionar atributos de entrada (características do Pokémon)
features_raw = df[["HP", "Attack", "Defense", "Speed", "Sp. Atk", "Sp. Def"]]

# 3. Normalizar os atributos com MinMaxScaler (valores entre 0 e 1)
scaler = MinMaxScaler()
features = scaler.fit_transform(features_raw)

# 4. Selecionar o alvo (rótulo) a ser previsto
labels = df["Legendary"]  # Alternativas: "Generation", "Legendary"

# 5. Codificar os rótulos (transformar texto em números)
le = LabelEncoder()
labels_encoded = le.fit_transform(labels)
labels_categorical = to_categorical(labels_encoded)

# 6. Dividir em dados de treino e teste
X_train, X_test, y_train, y_test = train_test_split(
    features, labels_categorical, test_size=0.2, random_state=42
)

# 7. Criar e treinar a Rede Neural Artificial
model = create_model(input_shape=X_train.shape[1], output_shape=labels_categorical.shape[1])
history = model.fit(X_train, y_train, epochs=100, batch_size=8, validation_split=0.1)

# 8. Avaliar o modelo
loss, acc = model.evaluate(X_test, y_test)
print(f"\nAcurácia final no teste: {acc:.2f}")

# 9. (Opcional) Salvar pesos do modelo
try:
    model.save_weights("model_checkpoints/pokemons.weights.h5")
    print("Modelo salvo com sucesso!")
except Exception as e:
    print("Erro ao salvar modelo:", e)
