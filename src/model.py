
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input


def build_model(time_steps, feature_count):

    model = Sequential([

        # Input layer
        Input(shape=(time_steps, feature_count)),

        # LSTM layer
        LSTM(
            64,
            activation='tanh'
        ),

        # Dropout layer
        Dropout(0.2),

        # Dense layer
        Dense(
            32,
            activation='relu'
        ),

        # Output layer
        Dense(
            1,
            activation='sigmoid'
        )
    ])

    # Compile model
    model.compile(

        optimizer='adam',

        loss='binary_crossentropy',

        metrics=['accuracy']
    )

    return model
