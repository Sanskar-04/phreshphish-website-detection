from pathlib import Path
from urllib.parse import urlsplit, parse_qsl
from collections import Counter
import ipaddress, math, re, json, warnings

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RESULTS_PATH = ROOT / "all_model_results.json"

st.set_page_config(page_title="PhreshPhish | Phishing Detection", page_icon="🛡️", layout="wide")

URL_FEATURES = [
    "digit_count", "dot_count", "external_domain_count", "has_at_symbol",
    "has_double_slash_path", "has_ip_address", "hostname_digit_ratio",
    "hostname_entropy", "hostname_has_dash", "hostname_length", "https_flag",
    "https_token_in_host", "hyphen_count", "path_length", "path_segment_count",
    "percent_encoded_count", "port_present", "query_length", "query_param_count",
    "special_char_count", "subdomain_count", "underscore_count", "url_digit_ratio",
    "url_entropy", "url_length", "www_present", "has_punycode", "is_shortener"
]

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
    "buff.ly", "cutt.ly", "rebrand.ly", "shorturl.at", "rb.gy",
    "lnkd.in", "youtu.be"
}
ALGORITHMS = ["Gaussian_Naive_Bayes", "Linear_SVM", "XGBoost", "CatBoost", "ANN"]
DISPLAY_NAMES = {
    "Gaussian_Naive_Bayes": "Gaussian Naive Bayes",
    "Linear_SVM": "Linear SVM",
    "XGBoost": "XGBoost",
    "CatBoost": "CatBoost",
    "ANN": "Artificial Neural Network (ANN)"
}

@st.cache_data
def load_results():
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_resource
def load_model(algorithm):
    folder = MODELS / algorithm
    if algorithm == "Gaussian_Naive_Bayes":
        model = joblib.load(folder / "url_analysis_28_features.joblib")
    elif algorithm == "Linear_SVM":
        model = joblib.load(folder / "url_analysis_28_features.joblib")
    elif algorithm == "ANN":
        model = joblib.load(folder / "url_ann.joblib")
    elif algorithm == "XGBoost":
        model = XGBClassifier()
        model.load_model(folder / "url_analysis_28_features.json")
    elif algorithm == "CatBoost":
        model = CatBoostClassifier()
        model.load_model(folder / "url_analysis_28_features.cbm")
    else:
        raise ValueError("Unknown model selected.")
    return model

def entropy(value):
    if not value:
        return 0.0
    counts = Counter(value)
    n = len(value)
    return -sum((c/n) * math.log2(c/n) for c in counts.values())

def normalize_url(raw):
    raw = raw.strip()
    if not raw:
        raise ValueError("Please enter a URL.")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        raw = "https://" + raw
    parts = urlsplit(raw)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Please enter a valid HTTP/HTTPS URL.")
    return raw

def extract_url_features(raw_url):
    url = normalize_url(raw_url)
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().strip(".")
    path, query = parts.path or "", parts.query or ""
    try:
        ipaddress.ip_address(host)
        has_ip = 1
    except ValueError:
        has_ip = 0
    labels = [x for x in host.split(".") if x]
    digits = sum(ch.isdigit() for ch in url)
    host_digits = sum(ch.isdigit() for ch in host)
    try:
        port_present = int(parts.port is not None)
    except ValueError:
        port_present = 0
    shortener = int(host in SHORTENERS or any(host.endswith("." + d) for d in SHORTENERS))
    return {
        "digit_count": digits,
        "dot_count": url.count("."),
        # This feature depends on webpage/link context, which is not available from a URL string alone.
        # The training pipeline replaced missing numeric values with zero for these models.
        "external_domain_count": 0,
        "has_at_symbol": int("@" in url),
        "has_double_slash_path": int("//" in path),
        "has_ip_address": has_ip,
        "hostname_digit_ratio": host_digits / max(1, len(host)),
        "hostname_entropy": entropy(host),
        "hostname_has_dash": int("-" in host),
        "hostname_length": len(host),
        "https_flag": int(parts.scheme.lower() == "https"),
        "https_token_in_host": int("https" in host),
        "hyphen_count": url.count("-"),
        "path_length": len(path),
        "path_segment_count": len([x for x in path.split("/") if x]),
        "percent_encoded_count": len(re.findall(r"%[0-9a-fA-F]{2}", url)),
        "port_present": port_present,
        "query_length": len(query),
        "query_param_count": len(parse_qsl(query, keep_blank_values=True)),
        "special_char_count": sum(not ch.isalnum() for ch in url),
        "subdomain_count": max(0, len(labels) - 2),
        "underscore_count": url.count("_"),
        "url_digit_ratio": digits / max(1, len(url)),
        "url_entropy": entropy(url),
        "url_length": len(url),
        "www_present": int(host.startswith("www.")),
        "has_punycode": int("xn--" in host),
        "is_shortener": shortener,
    }

def decode_qr(upload):
    data = np.frombuffer(upload.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read the uploaded image.")
    decoded, points, _ = cv2.QRCodeDetector().detectAndDecode(image)
    if not decoded:
        raise ValueError("No readable QR code was detected.")
    return normalize_url(decoded)

def predict_url(url, algorithm):
    features = extract_url_features(url)
    frame = pd.DataFrame([[features[name] for name in URL_FEATURES]], columns=URL_FEATURES)
    model = load_model(algorithm)
    prediction = int(np.asarray(model.predict(frame)).reshape(-1)[0])
    return prediction, features

def show_metrics(results, experiment_key, title):
    st.subheader(title)
    rows = []
    for algo in ALGORITHMS:
        record = get_experiment(results[algo], experiment_key)
        if record:
            rows.append({
                "Model": DISPLAY_NAMES[algo],
                "Accuracy": f"{record['accuracy']*100:.2f}%",
                "Precision": f"{record['precision']*100:.2f}%",
                "Recall": f"{record['recall']*100:.2f}%",
                "F1-Score": f"{record['f1_score']*100:.2f}%",
                "ROC-AUC": f"{record['roc_auc']*100:.2f}%"
            })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

def get_experiment(data, key):
    if key in data:
        return data[key]
    short = {"URL ANALYSIS (28 FEATURES)": "URL",
             "HTML ANALYSIS (43 FEATURES)": "HTML",
             "HYBRID ANALYSIS (71 FEATURES)": "HYBRID"}[key]
    return data.get(short)

def main():
    st.title("🛡️ PhreshPhish")
    st.caption("QR Code and URL-Based Phishing Website Detection Using Machine Learning")
    st.info("Live URL/QR predictions use the selected model's trained URL-only (28-feature) version. HTML and Hybrid results below are the saved evaluation results from the project; they are not live webpage scans.")

    tab_scan, tab_results, tab_info = st.tabs(["🔎 Scan Website", "📊 Model Performance", "ℹ️ About"])

    with tab_scan:
        left, right = st.columns(2)
        with left:
            st.subheader("Enter Website URL")
            typed_url = st.text_input("Website URL", placeholder="https://example.com", key="typed_url")
            run_text = st.button("Analyse URL", type="primary", use_container_width=True)
        with right:
            st.subheader("Upload QR Code")
            qr_file = st.file_uploader("Upload PNG/JPG QR image", type=["png", "jpg", "jpeg"])
            run_qr = st.button("Scan QR Code", use_container_width=True, disabled=qr_file is None)

        if run_text or run_qr:
            try:
                target_url = normalize_url(decode_qr(qr_file) if run_qr else typed_url)
                st.session_state["target_url"] = target_url
                st.session_state.pop("prediction_result", None)
            except Exception as exc:
                st.error(str(exc))

        if st.session_state.get("target_url"):
            st.write("**URL to analyse:**", st.session_state["target_url"])
            selected = st.selectbox("Choose trained model", ALGORITHMS,
                                    format_func=lambda x: DISPLAY_NAMES[x])
            if st.button("Run Phishing Detection", type="primary"):
                try:
                    pred, feature_values = predict_url(st.session_state["target_url"], selected)
                    st.session_state["prediction_result"] = (pred, selected, feature_values)
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

        if st.session_state.get("prediction_result"):
            pred, algo, vals = st.session_state["prediction_result"]
            st.divider()
            if pred == 1:
                st.error("🚨 PHISHING DETECTED")
                st.write(f"{DISPLAY_NAMES[algo]} classified this URL as **Phishing** based on its URL features.")
                st.warning("Avoid entering passwords, payment details or personal information.")
            else:
                st.success("✅ LEGITIMATE / BENIGN")
                st.write(f"{DISPLAY_NAMES[algo]} classified this URL as **Benign** based on its URL features.")
                st.warning("A benign prediction does not guarantee that a website is completely safe.")
            st.caption(f"Model used: {DISPLAY_NAMES[algo]} | Feature set: URL-only (28 features)")
            st.subheader("Key URL Indicators")
            keyword_flag = bool(re.search(r"(?i)(login|verify|update|secure|account|bank|password|confirm)", st.session_state["target_url"]))
            display = [
                ["HTTPS", "Yes" if vals["https_flag"] else "No"],
                ["IP Address in Host", "Yes" if vals["has_ip_address"] else "No"],
                ["URL Shortener", "Yes" if vals["is_shortener"] else "No"],
                ["Suspicious Keywords", "Detected" if keyword_flag else "Not detected"],
                ["Subdomain Count", vals["subdomain_count"]],
                ["Special Characters", vals["special_char_count"]],
                ["URL Length", vals["url_length"]],
            ]
            st.dataframe(pd.DataFrame(display, columns=["Feature", "Value"]), hide_index=True, use_container_width=True)

    with tab_results:
        results = load_results()
        st.subheader("Comparison of All Five Trained Models")
        show_metrics(results, "URL ANALYSIS (28 FEATURES)", "URL Analysis — 28 Features")
        show_metrics(results, "HTML ANALYSIS (43 FEATURES)", "HTML / Web-Content Analysis — 43 Features")
        show_metrics(results, "HYBRID ANALYSIS (71 FEATURES)", "Hybrid Analysis — 71 Features")
        with st.expander("Confusion matrices"):
            for key, title in [
                ("URL ANALYSIS (28 FEATURES)", "URL-only"),
                ("HTML ANALYSIS (43 FEATURES)", "HTML/Web-content"),
                ("HYBRID ANALYSIS (71 FEATURES)", "Hybrid")
            ]:
                st.markdown(f"**{title}**")
                rows = []
                for algo in ALGORITHMS:
                    rec = get_experiment(results[algo], key)
                    cm = rec.get("confusion_matrix", [[0,0],[0,0]])
                    rows.append({"Model": DISPLAY_NAMES[algo], "TN": cm[0][0], "FP": cm[0][1], "FN": cm[1][0], "TP": cm[1][1]})
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    with tab_info:
        st.markdown("""
        **Project:** QR Code and URL-Based Phishing Website Detection Using Machine Learning

        **Dataset:** PhreshPhish v1.0.1  
        **Models:** Gaussian Naive Bayes, Linear SVM, XGBoost, CatBoost and ANN  
        **Feature configurations:** URL (28), HTML/Web-content (43), Hybrid (71)  
        **Training:** Saved models are loaded at runtime; the app does not train models during deployment.

        **Important limitation:** A URL string alone provides URL features. HTML/Web-content and Hybrid model metrics are shown for research comparison, but live predictions currently use the selected model's URL-only model. A full HTML/Hybrid live scan needs a verified webpage feature-extraction pipeline.
        """)
        st.caption("This tool is a research prototype and should not be treated as a guarantee of website safety.")

if __name__ == "__main__":
    main()
