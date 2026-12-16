"""Command line for the v2 detector, and DNS-query extraction from PCAP files.

  python src/predict.py google.com xjw9qkzpl3vb.ru 4a6f686e20446f65.t.example.com
"""
import os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import pandas as pd

from detector import Detector  # noqa: F401  (re-exported for app.py)


_DOMAIN_RE = r"^(?=.{3,253}$)[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)+\.?$"
_HEADER_NAMES = {"domain", "domains", "query", "qname", "name", "host", "hostname", "fqdn"}


def domains_from_csv(src):
    """Find the column of domain names in a CSV, with or without a header row.
    Uses a column named like 'domain' if there is one, otherwise the column whose
    values most often look like domain names (so a label column such as
    'dga'/'legit' is never mistaken for the domains)."""
    d = pd.read_csv(src, header=None, dtype=str, keep_default_na=False)
    if d.empty:
        return []
    first = [str(v).strip().lower() for v in d.iloc[0]]
    for i, v in enumerate(first):
        if v in _HEADER_NAMES:
            return d.iloc[1:, i].str.strip().loc[lambda s: s != ""].tolist()
    sample = d.head(2000)
    share = {c: sample[c].str.strip().str.match(_DOMAIN_RE).mean() for c in d.columns}
    col = max(share, key=share.get)
    if share[col] < 0.5:
        return []
    s = d[col].str.strip()
    if not pd.Series([s.iloc[0]]).str.match(_DOMAIN_RE).iloc[0]:
        s = s.iloc[1:]          # first row was a header such as "url"
    return s[s != ""].tolist()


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
