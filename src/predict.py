"""Command line for the v2 detector, and DNS-query extraction from PCAP files.

  python src/predict.py google.com xjw9qkzpl3vb.ru 4a6f686e20446f65.t.example.com
"""
import os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import pandas as pd

from detector import Detector  # noqa: F401  (re-exported for app.py)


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
    art = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "artifacts_v2")
    d = Detector(art)
    names = sys.argv[1:] or ["google.com", "xjw9qkzpl3vb.ru", "4a6f686e20446f65.t.example.com"]
    pd.set_option("display.width", 200, "display.max_colwidth", 60)
    print(d.classify(names, behaviour=False)[["domain", "verdict", "confidence", "reason"]].to_string())
