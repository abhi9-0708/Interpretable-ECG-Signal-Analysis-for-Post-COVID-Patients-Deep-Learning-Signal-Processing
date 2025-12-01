import numpy as np
from scipy.signal import find_peaks, welch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
import tensorflow as tf
from tensorflow.keras import layers, models, Input
from tensorflow.keras.callbacks import EarlyStopping


def load_ecg_dataset():
    N = 100
    num_leads = 12
    num_timesteps = 5000
    fs = 500
    X_ecg = np.random.randn(N, num_leads, num_timesteps).astype(np.float32)
    y = np.random.randint(0, 2, size=(N,))
    return X_ecg, y, fs


def compute_hrv_features_from_rr(rr_intervals_ms):
    if len(rr_intervals_ms) < 5:
        return np.full(17, np.nan, dtype=np.float32)
    rr = rr_intervals_ms.astype(np.float32)
    rr_s = rr / 1000.0
    mean_nni = np.mean(rr)
    median_nni = np.median(rr)
    range_nni = np.max(rr) - np.min(rr)
    sdnn = np.std(rr, ddof=1)
    diff_rr = np.diff(rr)
    rmssd = np.sqrt(np.mean(diff_rr ** 2))
    mean_hr = 60000.0 / mean_nni
    hr_from_rr = 60000.0 / rr
    std_hr = np.std(hr_from_rr, ddof=1)
    pnni20 = np.sum(np.abs(diff_rr) > 20.0) / len(diff_rr) * 100.0
    pnni50 = np.sum(np.abs(diff_rr) > 50.0) / len(diff_rr) * 100.0
    cvnni = sdnn / mean_nni if mean_nni > 0 else 0.0
    cvsd = rmssd / mean_nni if mean_nni > 0 else 0.0
    t_rr = np.cumsum(rr_s)
    fs_interp = 4.0
    t_interp = np.arange(t_rr[0], t_rr[-1], 1.0 / fs_interp)

    if len(t_interp) < 8:
        hf = lf = vlf = lf_hf = hfnu = lfnu = 0.0
    else:
        rr_interp = np.interp(t_interp, t_rr, rr_s)
        rr_interp = rr_interp - np.mean(rr_interp)
        f, pxx = welch(rr_interp, fs=fs_interp, nperseg=min(256, len(rr_interp)))

        def power(f, pxx, band):
            idx = np.logical_and(f >= band[0], f < band[1])
            return np.trapz(pxx[idx], f[idx]) if np.any(idx) else 0.0

        vlf = power(f, pxx, (0.0033, 0.04))
        lf = power(f, pxx, (0.04, 0.15))
        hf = power(f, pxx, (0.15, 0.40))

        lfnu = (lf / (lf + hf + 1e-8)) * 100.0
        hfnu = (hf / (lf + hf + 1e-8)) * 100.0
        lf_hf = lf / (hf + 1e-8)

    return np.array([mean_hr, std_hr, mean_nni, median_nni, range_nni,
                     pnni20, pnni50, sdnn, rmssd, cvnni, cvsd,
                     hf, lf, vlf, hfnu, lfnu, lf_hf], dtype=np.float32)


def extract_hrv(ecg, fs):
    peaks, _ = find_peaks(ecg, distance=int(0.25 * fs))
    if len(peaks) < 3:
        return np.full(17, np.nan, dtype=np.float32)
    rr = np.diff(peaks) / fs * 1000.0
    return compute_hrv_features_from_rr(rr)


def hrv_matrix(X, fs, lead=1):
    features = []
    for i in range(len(X)):
        features.append(extract_hrv(X[i, lead], fs))
    hrv = np.vstack(features)
    col_mean = np.nanmean(hrv, axis=0)
    inds = np.where(np.isnan(hrv))
    hrv[inds] = np.take(col_mean, inds[1])
    return hrv


def Model_I(shape):
    inp = Input(shape=shape)
    x = layers.Conv1D(32, 7, padding="same", activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Conv1D(64, 5, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(50, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inputs=inp, outputs=out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def Model_II(shape, dim):
    ecg_input = Input(shape=shape)
    hrv_input = Input(shape=(dim,))
    x = layers.Conv1D(32, 7, padding="same", activation="relu")(ecg_input)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Conv1D(64, 5, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    f = layers.Concatenate()([x, hrv_input])
    f = layers.Dense(64, activation="relu")(f)
    f = layers.Dropout(0.3)(f)
    out = layers.Dense(1, activation="sigmoid")(f)
    model = models.Model(inputs=[ecg_input, hrv_input], outputs=out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main():
    X, y, fs = load_ecg_dataset()
    X = np.transpose(X, (0, 2, 1))
    H = hrv_matrix(X, fs)

    X1, X2, H1, H2, y1, y2 = train_test_split(X, H, y, test_size=0.2, stratify=y)
    H1 = StandardScaler().fit_transform(H1)
    H2 = StandardScaler().fit_transform(H2)

    model1 = Model_I(X1.shape[1:])
    model1.fit(X1, y1, validation_split=0.2, epochs=40, batch_size=16, callbacks=[EarlyStopping(patience=6)])
    y_pred1 = (model1.predict(X2).ravel() >= 0.5).astype(int)

    print("\nModel-I Results (Raw CNN):")
    print("Accuracy:", accuracy_score(y2, y_pred1))
    print("F1:", f1_score(y2, y_pred1))

    model2 = Model_II(X1.shape[1:], H1.shape[1])
    model2.fit([X1, H1], y1, validation_split=0.2, epochs=40, batch_size=16, callbacks=[EarlyStopping(patience=6)])
    y_pred2 = (model2.predict([X2, H2]).ravel() >= 0.5).astype(int)

    print("\nModel-II Results (CNN + HRV Fusion):")
    print("Accuracy:", accuracy_score(y2, y_pred2))
    print("F1:", f1_score(y2, y_pred2))


if __name__ == "__main__":
    main()
