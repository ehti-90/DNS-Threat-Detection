"""Streamlit demo.  Run:  streamlit run app.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import pandas as pd
import streamlit as st
from predict import Detector, domains_from_pcap

st.set_page_config(page_title="DNS Threat Detector", layout="wide")
st.title("DNS Tunneling and DGA Detector")
st.caption("Classifies a domain name as normal, DGA or tunneling. It only raises alerts; it does not block anything.")


@st.cache_resource
def load():
    return Detector(os.path.join(os.path.dirname(__file__), "artifacts"))


det = load()
model = st.sidebar.radio("Model", ["cnn", "random_forest"],
                         format_func=lambda m: "1D-CNN" if m == "cnn" else "Random Forest")


def show(df):
    alerts = int(df["alert"].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Domains checked", len(df))
    c2.metric("Alerts", alerts)
    c3.metric("Normal", len(df) - alerts)
    if alerts:
        st.error(f"{alerts} domain(s) look malicious")
    st.dataframe(df.style.apply(
        lambda r: ["background-color: #ffd6d6" if r["alert"] else "" for _ in r], axis=1),
        use_container_width=True)
    st.download_button("Download results (CSV)", df.to_csv(index=False), "results.csv")


tab1, tab2, tab3 = st.tabs(["Single domain", "Upload a list", "DNS capture (PCAP)"])

with tab1:
    name = st.text_input("Domain name", "4a6f686e20446f65.t.example.com")
    if st.button("Check") and name.strip():
        r = det.classify([name], model).iloc[0]
        (st.error if r["alert"] else st.success)(
            f"**{r['class'].upper()}** - confidence {r['confidence']:.1%}")
        st.caption(f"Model input after masking: `{r['model_input']}`")

with tab2:
    f = st.file_uploader("Text or CSV file, one domain per line (or a 'domain' column)",
                         type=["txt", "csv"])
    if f:
        if f.name.endswith(".csv"):
            d = pd.read_csv(f)
            col = "domain" if "domain" in d.columns else d.columns[0]
            names = d[col].astype(str).tolist()
        else:
            names = [l.strip() for l in f.read().decode().splitlines() if l.strip()]
        show(det.classify(names, model))

with tab3:
    st.caption("Optional extra. Use only captures you made yourself in a test setting.")
    p = st.file_uploader("PCAP file", type=["pcap", "pcapng", "cap"])
    if p:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pcap") as t:
            t.write(p.read())
        q = domains_from_pcap(t.name)
        if q.empty:
            st.warning("No DNS queries found.")
        else:
            r = det.classify(q["domain"].tolist(), model)
            show(pd.concat([q[["time"]].reset_index(drop=True), r], axis=1))
