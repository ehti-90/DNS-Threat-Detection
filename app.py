"""Streamlit demo for the v2 detector.  Run:  streamlit run app.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import pandas as pd
import streamlit as st
from predict import Detector, domains_from_csv, domains_from_pcap

st.set_page_config(page_title="DNS Threat Detector", layout="wide")
st.title("DNS Tunneling and DGA Detector")
st.caption("Labels each domain as normal, DGA, tunneling, or uncertain (needs a person to check). "
           "It only raises alerts; it does not block anything.")


@st.cache_resource
def load():
    return Detector(os.path.join(os.path.dirname(__file__), "artifacts_v2"))


det = load()
with st.sidebar:
    st.subheader("How it decides")
    st.markdown(
        f"1. **Known domain** in the allowlist ({len(det.allow):,} domains) → normal\n"
        f"2. **Model** (gradient boosting + character CNN) gives a malicious score:\n"
        f"   - ≤ {det.low:.3f} → normal\n"
        f"   - ≥ {det.high:.3f} → DGA or tunneling\n"
        f"   - in between → **uncertain**\n"
        f"3. **Behaviour** (lists and PCAPs only): many distinct long subdomains under one "
        f"parent → tunneling")

COLORS = {"dga": "#ffd6d6", "tunneling": "#ffd6d6", "uncertain": "#fff3cd", "normal": ""}


def show(df):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Domains checked", len(df))
    c2.metric("Alerts", int(df["alert"].sum()))
    c3.metric("Uncertain", int((df["verdict"] == "uncertain").sum()))
    c4.metric("Normal", int((df["verdict"] == "normal").sum()))
    st.dataframe(df.style.apply(lambda r: [f"background-color: {COLORS.get(r['verdict'], '')}" for _ in r], axis=1),
                 use_container_width=True)
    st.download_button("Download results (CSV)", df.to_csv(index=False), "results.csv")


tab1, tab2, tab3 = st.tabs(["Single domain", "Upload a list", "DNS capture (PCAP)"])

with tab1:
    name = st.text_input("Domain name", "r30995.tunnel.tuns.org")
    if st.button("Check") and name.strip():
        r = det.classify([name], behaviour=False).iloc[0]
        msg = f"**{r['verdict'].upper()}** - confidence {r['confidence']:.1%}  \n{r['reason']}"
        {"normal": st.success, "uncertain": st.warning}.get(r["verdict"], st.error)(msg)
        st.caption(f"Malicious score {r['malicious_score']:.3f} · model input after masking: `{r['model_input']}`")
        st.caption("Tunneling is easiest to see across many queries: upload a list or PCAP to use the behaviour check.")

with tab2:
    f = st.file_uploader("Text or CSV file, one domain per line (or a 'domain' column)", type=["txt", "csv"])
    if f:
        if f.name.endswith(".csv"):
            names = domains_from_csv(f)
            if not names:
                st.error("Could not find a column of domain names in this CSV.")
                st.stop()
        else:
            names = [l.strip() for l in f.read().decode(errors="ignore").splitlines() if l.strip()]
        show(det.classify(names))

with tab3:
    st.caption("Use only captures you made yourself in a test setting.")
    p = st.file_uploader("PCAP file", type=["pcap", "pcapng", "cap"])
    if p:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pcap") as t:
            t.write(p.read())
        q = domains_from_pcap(t.name)
        if q.empty:
            st.warning("No DNS queries found.")
        else:
            r = det.classify(q["domain"].tolist())
            show(pd.concat([q[["time"]].reset_index(drop=True), r], axis=1))
