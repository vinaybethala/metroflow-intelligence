"""
Neural forecasting architectures implemented in Keras 3 (.keras format):
1. Tuned MLP Regression Baseline (on causal tabular + lag features)
2. Standard GRU & Standard LSTM (ordinary feature concatenation)
3. Adaptive Feature Fusion Network (AFFN-GRU & AFFN-LSTM) with separate modality encoders
   and learnable Modality Attention + Feature-Wise Gated Fusion.

NOTE: Because passenger_flow.csv contains aggregate hourly flow without station IDs or
station-to-station adjacency graphs, no fabricated graph-convolution (EMGC) claims are made.
"""
from __future__ import annotations

import os
import random
from typing import Dict, Tuple

import keras
import numpy as np
import tensorflow as tf
from keras import layers, regularizers


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and TensorFlow/Keras."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


@keras.saving.register_keras_serializable(package="metroflow")
class AdaptiveModalityFusion(layers.Layer):
    """
    Learnable Adaptive Feature Fusion Layer across M modality embeddings [h_1, ..., h_M]:
    1. Computes context-dependent softmax attention weights alpha_m over modalities.
    2. Computes feature-wise sigmoid gates g_m conditioned on concatenated modality context.
    3. Produces fused representation: sum_m(alpha_m * (g_m * h_m)).
    """

    def __init__(self, fusion_dim: int, num_modalities: int = 3, **kwargs):
        super().__init__(**kwargs)
        self.fusion_dim = int(fusion_dim)
        self.num_modalities = int(num_modalities)

    def build(self, input_shape):
        # input_shape is a list of M tensors of shape (batch, fusion_dim)
        self.attn_hidden = layers.Dense(max(16, self.fusion_dim // 2), activation="tanh", name="attn_hidden")
        self.attn_score = layers.Dense(1, use_bias=True, name="attn_score")
        self.gate_proj = layers.Dense(self.num_modalities * self.fusion_dim, activation="sigmoid", name="feature_gate")
        super().build(input_shape)

    def call(self, inputs, return_weights: bool = False):
        # Stack modalities -> (batch, M, fusion_dim)
        stacked = keras.ops.stack(inputs, axis=1)
        # Attention logits per modality -> (batch, M, 1)
        logits = self.attn_score(self.attn_hidden(stacked))
        alpha = keras.ops.softmax(logits, axis=1)

        # Feature-wise gating from concatenated modality context -> (batch, M, fusion_dim)
        concat_ctx = keras.ops.concatenate(inputs, axis=-1)
        gates = keras.ops.reshape(self.gate_proj(concat_ctx), (-1, self.num_modalities, self.fusion_dim))

        gated_modalities = stacked * gates
        fused = keras.ops.sum(alpha * gated_modalities, axis=1)
        if return_weights:
            return fused, keras.ops.squeeze(alpha, axis=-1)
        return fused

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"fusion_dim": self.fusion_dim, "num_modalities": self.num_modalities})
        return cfg


def build_mlp_model(
    tab_dim: int,
    hidden_units: Tuple[int, ...] = (128, 64),
    dropout: float = 0.2,
    l2_reg: float = 1e-4,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Fair, regularized Multi-Layer Perceptron regression baseline."""
    inp = keras.Input(shape=(tab_dim,), name="tab_input")
    x = layers.LayerNormalization(name="tab_norm")(inp)
    for i, units in enumerate(hidden_units):
        x = layers.Dense(
            units,
            activation="gelu",
            kernel_regularizer=regularizers.l2(l2_reg),
            name=f"mlp_dense_{i+1}",
        )(x)
        x = layers.LayerNormalization(name=f"mlp_ln_{i+1}")(x)
        if dropout > 0:
            x = layers.Dropout(dropout, name=f"mlp_drop_{i+1}")(x)
    out = layers.Dense(1, activation="linear", name="flow_output")(x)
    model = keras.Model(inputs=inp, outputs=out, name="Tuned_MLP")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
        steps_per_execution=16,
    )
    return model


def _build_rnn_encoder(x, rnn_type: str, units: int, num_layers: int, bidirectional: bool, dropout: float, prefix: str):
    """Helper to build stacked GRU or LSTM temporal encoder cleanly."""
    rnn_cls = layers.GRU if rnn_type.lower() == "gru" else layers.LSTM
    h = x
    for layer_idx in range(num_layers):
        return_seq = layer_idx < (num_layers - 1)
        rnn_layer = rnn_cls(
            units,
            return_sequences=return_seq,
            dropout=dropout if num_layers > 1 else 0.0,
            name=f"{prefix}_{rnn_type.lower()}_{layer_idx+1}",
        )
        if bidirectional:
            h = layers.Bidirectional(rnn_layer, name=f"{prefix}_bi_{rnn_type.lower()}_{layer_idx+1}")(h)
        else:
            h = rnn_layer(h)
    return h


def build_standard_rnn_model(
    lookback: int,
    seq_dim: int,
    cal_dim: int,
    weather_dim: int,
    rnn_type: str = "gru",
    units: int = 64,
    num_layers: int = 1,
    bidirectional: bool = False,
    dropout: float = 0.2,
    l2_reg: float = 1e-4,
    learning_rate: float = 1e-3,
    include_cal: bool = True,
    include_weather: bool = True,
) -> keras.Model:
    """
    Standard GRU or LSTM forecasting model with ordinary feature concatenation
    (serves as both research baseline and Ablation Experiment A/B/C/D).
    """
    seq_inp = keras.Input(shape=(lookback, seq_dim), name="seq_input")
    cal_inp = keras.Input(shape=(cal_dim,), name="cal_input")
    weather_inp = keras.Input(shape=(weather_dim,), name="weather_input")

    h_seq = _build_rnn_encoder(seq_inp, rnn_type, units, num_layers, bidirectional, dropout, prefix="std")
    h_seq = layers.LayerNormalization(name="std_seq_ln")(h_seq)

    branches = [h_seq]
    if include_cal:
        branches.append(cal_inp)
    if include_weather:
        branches.append(weather_inp)

    x = layers.Concatenate(name="concat_features")(branches) if len(branches) > 1 else h_seq
    x = layers.Dense(64, activation="gelu", kernel_regularizer=regularizers.l2(l2_reg), name="head_dense")(x)
    if dropout > 0:
        x = layers.Dropout(dropout, name="head_drop")(x)
    out = layers.Dense(1, activation="linear", name="flow_output")(x)

    model = keras.Model(
        inputs=[seq_inp, cal_inp, weather_inp],
        outputs=out,
        name=f"Standard_{rnn_type.upper()}",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
        steps_per_execution=16,
    )
    return model


def build_affn_model(
    lookback: int,
    seq_dim: int,
    cal_dim: int,
    weather_dim: int,
    rnn_type: str = "gru",
    units: int = 64,
    fusion_dim: int = 48,
    num_layers: int = 1,
    bidirectional: bool = False,
    dropout: float = 0.2,
    l2_reg: float = 1e-4,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """
    Adaptive Feature Fusion Network (AFFN-GRU or AFFN-LSTM):
    1. Temporal Flow Sequence Encoder: Causal Conv1D + GRU/LSTM -> Dense(fusion_dim)
    2. Calendar & Periodicity Encoder: Dense(fusion_dim) + LayerNorm
    3. Weather & Environmental Encoder: Dense(fusion_dim) + LayerNorm
    4. AdaptiveModalityFusion: Learnable modality attention + feature-wise gating + residual
    """
    seq_inp = keras.Input(shape=(lookback, seq_dim), name="seq_input")
    cal_inp = keras.Input(shape=(cal_dim,), name="cal_input")
    weather_inp = keras.Input(shape=(weather_dim,), name="weather_input")

    # Branch 1: Causal 1D temporal conv + Recurrent sequence encoder
    s = layers.Conv1D(
        filters=fusion_dim,
        kernel_size=3,
        padding="causal",
        activation="gelu",
        kernel_regularizer=regularizers.l2(l2_reg),
        name="temporal_conv1d",
    )(seq_inp)
    s = layers.LayerNormalization(name="conv_ln")(s)
    h_seq = _build_rnn_encoder(s, rnn_type, units, num_layers, bidirectional, dropout, prefix="affn")
    h_flow = layers.Dense(
        fusion_dim, activation="gelu", kernel_regularizer=regularizers.l2(l2_reg), name="flow_proj"
    )(h_seq)
    h_flow = layers.LayerNormalization(name="flow_proj_ln")(h_flow)

    # Branch 2: Calendar & periodicity encoder
    h_cal = layers.Dense(
        fusion_dim, activation="gelu", kernel_regularizer=regularizers.l2(l2_reg), name="cal_proj"
    )(cal_inp)
    h_cal = layers.LayerNormalization(name="cal_proj_ln")(h_cal)
    if dropout > 0:
        h_cal = layers.Dropout(dropout * 0.5, name="cal_drop")(h_cal)

    # Branch 3: Meteorological & environmental encoder
    h_weather = layers.Dense(
        fusion_dim, activation="gelu", kernel_regularizer=regularizers.l2(l2_reg), name="weather_proj"
    )(weather_inp)
    h_weather = layers.LayerNormalization(name="weather_proj_ln")(h_weather)
    if dropout > 0:
        h_weather = layers.Dropout(dropout * 0.5, name="weather_drop")(h_weather)

    # Learnable Adaptive Feature Fusion across the 3 modality embeddings
    fused = AdaptiveModalityFusion(fusion_dim=fusion_dim, num_modalities=3, name="adaptive_fusion")(
        [h_flow, h_cal, h_weather]
    )
    # Residual skip from temporal flow embedding to stabilize optimization
    fused = layers.Add(name="fusion_residual")([fused, h_flow])
    fused = layers.LayerNormalization(name="fusion_ln")(fused)

    x = layers.Dense(
        fusion_dim, activation="gelu", kernel_regularizer=regularizers.l2(l2_reg), name="head_dense"
    )(fused)
    if dropout > 0:
        x = layers.Dropout(dropout, name="head_drop")(x)
    out = layers.Dense(1, activation="linear", name="flow_output")(x)

    model = keras.Model(
        inputs=[seq_inp, cal_inp, weather_inp],
        outputs=out,
        name=f"AFFN_{rnn_type.upper()}",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
        steps_per_execution=16,
    )
    return model
