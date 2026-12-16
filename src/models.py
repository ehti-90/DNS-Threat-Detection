"""Baselines (rule, Logistic Regression) and models (Random Forest, 1D-CNN)."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

from features import FEATURE_NAMES


# ---------------- Rule baseline (binary: normal vs not normal) ----------------
class RuleBaseline:
    """Flag a name if entropy >= e AND length >= l. Limits chosen on validation."""

    def fit(self, X_val, y_val):
        ent = X_val[:, FEATURE_NAMES.index("entropy")]
        ln = X_val[:, FEATURE_NAMES.index("length")]
        yb = (y_val != 0).astype(int)
        best = (-1, 0, 0)
        for e in np.arange(1.5, 4.6, 0.1):
            for l in range(4, 41, 2):
                p = ((ent >= e) & (ln >= l)).astype(int)
                f = f1_score(yb, p)
                if f > best[0]:
                    best = (f, e, l)
        _, self.e, self.l = best
        return self

    def predict_binary(self, X):
        ent = X[:, FEATURE_NAMES.index("entropy")]
        ln = X[:, FEATURE_NAMES.index("length")]
        return ((ent >= self.e) & (ln >= self.l)).astype(int)


def make_logreg(seed=0):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced",
                                            random_state=seed))


def tune_rf(Xtr, ytr, Xva, yva, seed=0):
    """Small search on the validation set."""
    best, best_f = None, -1
    for depth in (None, 20):
        for leaf in (1, 3):
            m = RandomForestClassifier(n_estimators=150, max_depth=depth,
                                       min_samples_leaf=leaf, class_weight="balanced",
                                       n_jobs=-1, random_state=seed)
            m.fit(Xtr, ytr)
            f = f1_score(yva, m.predict(Xva), average="macro")
            if f > best_f:
                best, best_f = (depth, leaf), f
    return {"max_depth": best[0], "min_samples_leaf": best[1]}, best_f


def make_rf(params, seed=0, n_estimators=150):
    return RandomForestClassifier(n_estimators=n_estimators, class_weight="balanced",
                                  n_jobs=-1, random_state=seed, **params)


# ---------------- 1D-CNN on characters ----------------
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789-_.~*"
CHAR_IDX = {c: i + 1 for i, c in enumerate(CHARS)}  # 0 = padding
MAXLEN = 64


def encode(texts):
    X = np.zeros((len(texts), MAXLEN), dtype=np.int32)
    for i, t in enumerate(texts):
        t = t[-MAXLEN:]  # keep the end (closest to the masked parent)
        for j, ch in enumerate(t):
            X[i, j] = CHAR_IDX.get(ch, 0)
    return X


def build_cnn(n_classes=3, seed=0, filters=64, dense=64):
    import tensorflow as tf
    from tensorflow.keras import layers
    tf.keras.utils.set_random_seed(seed)
    inp = layers.Input(shape=(MAXLEN,), dtype="int32")
    x = layers.Embedding(len(CHARS) + 1, 32)(inp)
    pools = []
    for k in (2, 3, 4, 5):
        c = layers.Conv1D(filters, k, activation="relu", padding="same")(x)
        pools.append(layers.GlobalMaxPooling1D()(c))
    x = layers.Concatenate()(pools)
    x = layers.Dense(dense, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    m = tf.keras.Model(inp, out)
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
    return m


def train_cnn(tr_texts, ytr, va_texts, yva, seed=0, epochs=6, verbose=0,
              filters=64, dense=64, batch_size=512, patience=2):
    import tensorflow as tf
    m = build_cnn(seed=seed, filters=filters, dense=dense)
    counts = np.bincount(ytr, minlength=3).astype(float)
    cw = {i: (len(ytr) / (3 * counts[i])) if counts[i] else 0.0 for i in range(3)}
    es = tf.keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True,
                                          monitor="val_loss")
    m.fit(encode(tr_texts), ytr, validation_data=(encode(va_texts), yva),
          epochs=epochs, batch_size=batch_size, class_weight=cw, callbacks=[es],
          verbose=verbose)
    return m


def cnn_proba(m, texts):
    return m.predict(encode(texts), batch_size=2048, verbose=0)
