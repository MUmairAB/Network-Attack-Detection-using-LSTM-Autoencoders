"""Shared data, model, and scoring code for the CIC-IDS2017 notebooks."""

import random
import zipfile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

DATASET_ZIP_PATH = "dataset/CIC-IDS-2017.zip"
TARGET = "Label"
BENIGN_LABEL = "BENIGN"

SEQUENCE_LENGTH = 20
CLIP_VALUE = 10.0
THRESHOLD_QUANTILE = 0.99

# Capture sessions in the order in which they were recorded.
# Monday contains only benign traffic.
MONDAY = "Monday-WorkingHours"
ATTACK_SESSIONS = [
    "Tuesday-WorkingHours",
    "Wednesday-workingHours",
    "Thursday-WorkingHours-Morning-WebAttacks",
    "Thursday-WorkingHours-Afternoon-Infilteration",
    "Friday-WorkingHours-Morning",
    "Friday-WorkingHours-Afternoon-PortScan",
    "Friday-WorkingHours-Afternoon-DDos",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_session(session_name, zip_path=DATASET_ZIP_PATH):
    """Return the features and text labels of one capture session, in file order."""
    with zipfile.ZipFile(zip_path) as dataset_zip:
        csv_name = next(
            name
            for name in dataset_zip.namelist()
            if name.split("/")[-1].startswith(f"{session_name}.") and name.endswith(".csv")
        )
        with dataset_zip.open(csv_name) as csv_file:
            flows = pd.read_csv(csv_file, encoding="latin-1", low_memory=False)

    # Many column names start with a space
    flows.columns = flows.columns.str.strip()

    # The web attack labels contain a broken dash character
    labels = flows[TARGET].str.replace(r"[^\x20-\x7E]+", "-", regex=True)

    # Fwd Header Length.1 repeats Fwd Header Length
    features = flows.drop(columns=[TARGET, "Fwd Header Length.1"]).astype(np.float32)

    # Two rate columns contain missing and infinite values
    valid_rows = np.isfinite(features.to_numpy()).all(axis=1)
    return features.to_numpy()[valid_rows], labels.to_numpy()[valid_rows]


def scale_features(scaler, features):
    """Standardise the features and clip extreme values, which would dominate the loss."""
    return np.clip(scaler.transform(features), -CLIP_VALUE, CLIP_VALUE).astype(np.float32)


def make_windows(rows, window_length=SEQUENCE_LENGTH):
    """Cut consecutive rows into non-overlapping windows and drop the incomplete last one."""
    number_of_windows = len(rows) // window_length
    return rows[: number_of_windows * window_length].reshape(
        number_of_windows, window_length, *rows.shape[1:]
    )


class LSTMAutoencoderDeep(nn.Module):
    """Two LSTM layers in the encoder and two in the decoder."""

    def __init__(self, num_features, hidden_size=64, latent_size=32, dropout=0.1):
        super().__init__()
        self.encoder_lstm_1 = nn.LSTM(num_features, hidden_size, batch_first=True)
        self.encoder_dropout = nn.Dropout(dropout)
        self.encoder_lstm_2 = nn.LSTM(hidden_size, latent_size, batch_first=True)

        self.decoder_lstm_1 = nn.LSTM(latent_size, latent_size, batch_first=True)
        self.decoder_dropout = nn.Dropout(dropout)
        self.decoder_lstm_2 = nn.LSTM(latent_size, hidden_size, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, num_features)

    def forward(self, windows):
        encoded, _ = self.encoder_lstm_1(windows)
        _, (last_hidden_state, _) = self.encoder_lstm_2(self.encoder_dropout(encoded))

        # The decoder receives the same latent vector at every time step
        latent_vector = last_hidden_state[-1]
        repeated = latent_vector.unsqueeze(1).repeat(1, windows.shape[1], 1)

        decoded, _ = self.decoder_lstm_1(repeated)
        decoded, _ = self.decoder_lstm_2(self.decoder_dropout(decoded))
        return self.output_layer(decoded)


class LSTMAutoencoderShallow(nn.Module):
    """One LSTM layer in the encoder and one in the decoder, with a smaller latent vector."""

    def __init__(self, num_features, latent_size=24, decoder_hidden_size=48, dropout=0.1):
        super().__init__()
        self.encoder_lstm = nn.LSTM(num_features, latent_size, batch_first=True)
        self.latent_dropout = nn.Dropout(dropout)
        self.decoder_lstm = nn.LSTM(latent_size, decoder_hidden_size, batch_first=True)
        self.output_layer = nn.Linear(decoder_hidden_size, num_features)

    def forward(self, windows):
        _, (last_hidden_state, _) = self.encoder_lstm(windows)

        latent_vector = self.latent_dropout(last_hidden_state[-1])
        repeated = latent_vector.unsqueeze(1).repeat(1, windows.shape[1], 1)

        decoded, _ = self.decoder_lstm(repeated)
        return self.output_layer(decoded)


def reconstruction_errors(model, windows, device, batch_size=512):
    """Return the mean squared error of every flow, with shape (windows, window length)."""
    model.eval()
    errors = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = torch.from_numpy(windows[start : start + batch_size]).to(device)
            errors.append(((batch - model(batch)) ** 2).mean(dim=2).cpu().numpy())
    return np.concatenate(errors)


def train_autoencoder(
    model,
    train_windows,
    validation_windows,
    device,
    max_epochs=60,
    patience=5,
    batch_size=256,
    learning_rate=1e-3,
):
    """Train on benign windows and restore the weights with the lowest validation loss."""
    model.to(device)
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_windows)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )

    history = {"train_loss": [], "validation_loss": []}
    best_validation_loss = float("inf")
    best_weights = None
    epochs_without_improvement = 0

    for _ in range(max_epochs):
        model.train()
        batch_losses = []
        for (batch,) in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = loss_function(model(batch), batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(loss.item())

        validation_loss = float(reconstruction_errors(model, validation_windows, device).mean())
        scheduler.step(validation_loss)
        history["train_loss"].append(float(np.mean(batch_losses)))
        history["validation_loss"].append(validation_loss)

        if validation_loss < best_validation_loss - 1e-6:
            best_validation_loss = validation_loss
            best_weights = {name: value.cpu().clone() for name, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_weights)
    return history


def fit_isolation_forest(train_rows, seed, max_train_rows=200_000):
    """Fit the baseline on a random subset, because each tree samples only 256 rows."""
    random_generator = np.random.default_rng(seed)
    sample_size = min(max_train_rows, len(train_rows))
    sampled_rows = random_generator.choice(len(train_rows), sample_size, replace=False)
    return IsolationForest(n_estimators=100, random_state=seed, n_jobs=-1).fit(
        train_rows[sampled_rows]
    )


def isolation_forest_scores(isolation_forest, windows):
    """Score every flow, with shape (windows, window length). Higher is more anomalous."""
    rows = windows.reshape(-1, windows.shape[-1])
    return -isolation_forest.decision_function(rows).reshape(windows.shape[:2])


def distance_scores(windows):
    """Mean squared scaled feature value of every flow, a check that needs no model."""
    return (windows**2).mean(axis=2)


def ranking_metrics(is_attack, scores):
    """Metrics that do not depend on a threshold."""
    return {
        "ROC-AUC": roc_auc_score(is_attack, scores),
        "Average precision": average_precision_score(is_attack, scores),
    }


def threshold_metrics(is_attack, scores, threshold):
    """Metrics at one threshold. A score above the threshold is flagged as an attack."""
    is_attack = is_attack.astype(bool)
    is_flagged = scores > threshold
    true_positives = np.sum(is_flagged & is_attack)
    precision = true_positives / max(is_flagged.sum(), 1)
    recall = true_positives / is_attack.sum()
    return {
        "Precision": precision,
        "Recall": recall,
        "F1": 2 * precision * recall / max(precision + recall, 1e-12),
        "False positive rate": np.sum(is_flagged & ~is_attack) / np.sum(~is_attack),
    }
