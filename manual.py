import numpy as np
import model_checkpoints as model

# Pokémon com atributos desconhecidos
entrada = np.array([[106,90,130,90,154,110]])  # Exemplo: atributos do Venusaur

pred = model.predict(entrada)
classe = le.inverse_transform([pred.argmax()])[0]
print("O modelo acha que é:", classe)
