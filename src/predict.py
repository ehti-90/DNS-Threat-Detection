"""Load the saved models and classify domain names (used by the demo)."""
import os, pickle, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import joblib
import numpy as np
import pandas as pd

import features as F  # noqa: needed so pickle can find BigramModel
from features import clean, model_text, feature_matrix
import models as M

LABELS = ["normal", "dga", "tunneling"]


class Detector:
    def __init__(self, art_dir="artifacts"):
        import tensorflow as tf
        self.rf = joblib.load(os.path.join(art_dir, "rf.joblib"))
        self.bigram = pickle.load(open(os.path.join(art_dir, "bigram.pkl"), "rb"))
        self.cnn = tf.keras.models.load_model(os.path.join(art_dir, "cnn.keras"))

    def classify(self, names, model="cnn"):
        names = [clean(n) for n in names]
        texts = [model_text(n) for n in names]
        if model == "cnn":
            p = M.cnn_proba(self.cnn, texts)
        else:
            p = self.rf.predict_proba(feature_matrix(texts, self.bigram))
        k = p.argmax(1)
        return pd.DataFrame({"domain": names, "model_input": texts,
                             "class": [LABELS[i] for i in k],
                             "confidence": p.max(1).round(4),
                             "alert": k != 0})


def domains_from_pcap(path):
    """Read DNS queries from a capture file. Returns time, domain."""
    from scapy.all import rdpcap, DNS, DNSQR
    rows = []
    for pkt in rdpcap(path):
        if pkt.haslayer(DNS) and pkt[DNS].qr == 0 and pkt.haslayer(DNSQR):
            q = pkt[DNSQR].qname.decode(errors="ignore").rstrip(".")
            rows.append({"time": pd.to_datetime(float(pkt.time), unit="s"), "domain": q})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = Detector()
    print(d.classify(sys.argv[1:] or ["google.com", "xjw9qkzpl3vb.ru",
                                      "4a6f686e20446f65.t.example.com"]).to_string())
