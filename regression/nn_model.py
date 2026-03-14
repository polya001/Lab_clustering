import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

def create_mlp(input_dim: int,
               hidden_layers: list = [128, 64, 32],
               dropout_rate: float = 0.2,
               l2_reg: float = 0.001) -> tf.keras.Model:
    """
    Создаёт многослойный персептрон для регрессии.

    Args:
        input_dim: размерность входного признака
        hidden_layers: список размеров скрытых слоёв
        dropout_rate: доля dropout после каждого скрытого слоя
        l2_reg: коэффициент L2-регуляризации

    Returns:
        Модель Keras (не скомпилированная)
    """
    model = models.Sequential(name="SalaryPredictorMLP")
    model.add(layers.InputLayer(input_shape=(input_dim,)))

    for units in hidden_layers:
        model.add(layers.Dense(units,
                               activation='relu',
                               kernel_regularizer=regularizers.l2(l2_reg)))
        if dropout_rate > 0:
            model.add(layers.Dropout(dropout_rate))

    model.add(layers.Dense(1, activation='linear', name='output'))

    return model