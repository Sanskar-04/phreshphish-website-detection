from pathlib import Path
from urllib.parse import urlsplit, parse_qsl
from collections import Counter
import ipaddress
import json
import math
import re

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Compatibility fix for ANN models serialized with a different NumPy version.
# Some NumPy versions pickle MT19937 as a class object, while others expect
# its string name. Normalize both forms before loading the saved model.
def _install_numpy_pickle_compatibility():
    import numpy.random._pickle as np_pickle

    def compatible_bit_generator_ctor(bit_generator="MT19937"):
        if isinstance(bit_generator, type):
            return bit_generator()
        if hasattr(bit_generator, "__name__"):
            bit_generator = bit_generator.__name__
        generators = getattr(np_pickle, "BitGenerators", {})
        if bit_generator in generators:
            return generators[bit_generator]()
        raise ValueError(f"Unsupported NumPy BitGenerator: {bit_generator!r}")

    np_pickle.__bit_generator_ctor = compatible_bit_generator_ctor
    for constructor_name in ("__generator_ctor", "__randomstate_ctor"):
        constructor = getattr(np_pickle, constructor_name, None)
        if constructor is not None:
            defaults = list(constructor.__defaults__ or ())
            if len(defaults) >= 2:
                defaults[1] = compatible_bit_generator_ctor
                constructor.__defaults__ = tuple(defaults)

_install_numpy_pickle_compatibility()

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "ANN" / "url_ann.joblib"
RESULTS_PATH = ROOT / "all_model_results.json"

st.set_page_config(
    page_title="PhreshPhish | QR Phishing Detection",
    page_icon="🛡️",
    layout="centered",
)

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

MODEL_NAMES = {
    "Gaussian_Naive_Bayes": "Gaussian Naive Bayes",
    "Linear_SVM": "Linear SVM",
    "XGBoost": "XGBoost",
    "CatBoost": "CatBoost",
    "ANN": "ANN",
}

@st.cache_resource
def load_ann_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_results():
    with open(RESULTS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def entropy(value):
    if not value:
        return 0.0
    counts = Counter(value)
    n = len(value)
    return -sum((count / n) * math.log2(count / n) for count in counts.values())


def normalize_url(raw_url):
    raw_url = raw_url.strip()
    if not raw_url:
        raise ValueError("The QR code does not contain a URL.")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw_url):
        raw_url = "https://" + raw_url
    parts = urlsplit(raw_url)
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise ValueError("The QR code does not contain a valid HTTP/HTTPS URL.")
    return raw_url


def extract_url_features(raw_url):
    url = normalize_url(raw_url)
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().strip(".")
    path = parts.path or ""
    query = parts.query or ""

    try:
        ipaddress.ip_address(host)
        has_ip = 1
    except ValueError:
        has_ip = 0

    labels = [label for label in host.split(".") if label]
    digits = sum(char.isdigit() for char in url)
    host_digits = sum(char.isdigit() for char in host)
    try:
        port_present = int(parts.port is not None)
    except ValueError:
        port_present = 0

    shortener = int(host in SHORTENERS or any(host.endswith("." + domain) for domain in SHORTENERS))

    return {
        "digit_count": digits,
        "dot_count": url.count("."),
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
        "path_segment_count": len([part for part in path.split("/") if part]),
        "percent_encoded_count": len(re.findall(r"%[0-9a-fA-F]{2}", url)),
        "port_present": port_present,
        "query_length": len(query),
        "query_param_count": len(parse_qsl(query, keep_blank_values=True)),
        "special_char_count": sum(not char.isalnum() for char in url),
        "subdomain_count": max(0, len(labels) - 2),
        "underscore_count": url.count("_"),
        "url_digit_ratio": digits / max(1, len(url)),
        "url_entropy": entropy(url),
        "url_length": len(url),
        "www_present": int(host.startswith("www.")),
        "has_punycode": int("xn--" in host),
        "is_shortener": shortener,
    }


def decode_qr(uploaded_file):
    image_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read this image. Please upload a clear QR image.")
    decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(image)
    if not decoded:
        raise ValueError("No readable QR code was found in this image.")
    return normalize_url(decoded)


def predict_with_ann(url):
    features = extract_url_features(url)
    input_frame = pd.DataFrame([[features[name] for name in URL_FEATURES]], columns=URL_FEATURES)
    model = load_ann_model()
    prediction = int(np.asarray(model.predict(input_frame)).reshape(-1)[0])
    return prediction, features


def show_evaluation_table(results, key, title):
    st.subheader(title)
    rows = []
    for model_key, model_name in MODEL_NAMES.items():
        model_results = results.get(model_key, {})
        short_key = {
            "URL ANALYSIS (28 FEATURES)": "URL",
            "HYBRID ANALYSIS (71 FEATURES)": "HYBRID",
            "HTML ANALYSIS (43 FEATURES)": "HTML",
        }[key]
        record = model_results.get(key, model_results.get(short_key))
        if record is None:
            continue
        rows.append({
            "Model": model_name,
            "Accuracy": f"{record['accuracy'] * 100:.2f}%",
            "Precision": f"{record['precision'] * 100:.2f}%",
            "Recall": f"{record['recall'] * 100:.2f}%",
            "F1-score": f"{record['f1_score'] * 100:.2f}%",
            "ROC-AUC": f"{record['roc_auc'] * 100:.2f}%",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


st.title("PhreshPhish")
st.caption("QR Code Based Phishing Website Detection")
st.markdown("### Upload QR Code")
uploaded_qr = st.file_uploader(
    "Choose a QR code image",
    type=["png", "jpg", "jpeg"],
    help="Upload an image containing a website URL QR code.",
)

if uploaded_qr is not None:
    # Clear old output before processing a newly uploaded QR image.
    current_upload_id = (uploaded_qr.name, len(uploaded_qr.getvalue()))
    if st.session_state.get("processed_upload_id") != current_upload_id:
        st.session_state.pop("scan_result", None)
        st.session_state["processed_upload_id"] = current_upload_id
        try:
            with st.spinner("Reading QR code and analysing the URL..."):
                extracted_url = decode_qr(uploaded_qr)
                prediction, feature_values = predict_with_ann(extracted_url)
                st.session_state["scan_result"] = (extracted_url, prediction, feature_values)
        except Exception as error:
            st.session_state.pop("scan_result", None)
            st.error(f"Could not complete the prediction: {error}")

if st.session_state.get("scan_result"):
    extracted_url, prediction, feature_values = st.session_state["scan_result"]
    st.divider()
    st.markdown("### Extracted URL")
    st.write(extracted_url)

    st.markdown("### Detection Result")
    if prediction == 1:
        st.error("🚨 PHISHING")
        st.write("The ANN model classified this URL as phishing based on its 28 URL features.")
        st.warning("Avoid entering passwords, payment details or personal information.")
    else:
        st.success("✅ LEGITIMATE / BENIGN")
        st.write("The ANN model classified this URL as benign based on its 28 URL features.")
        st.warning("A benign prediction does not guarantee that a website is completely safe.")

    st.caption("Prediction model: Artificial Neural Network (ANN) | URL-only (28 features)")
    st.markdown("### Key URL Indicators")
    keyword_flag = bool(re.search(r"(?i)(login|verify|update|secure|account|bank|password|confirm)", extracted_url))
    indicators = [
        ("HTTPS", "Present" if feature_values["https_flag"] else "Not present"),
        ("IP address in hostname", "Detected" if feature_values["has_ip_address"] else "Not detected"),
        ("URL shortener", "Detected" if feature_values["is_shortener"] else "Not detected"),
        ("Suspicious keywords", "Detected" if keyword_flag else "Not detected"),
        ("Subdomain count", feature_values["subdomain_count"]),
        ("Special character count", feature_values["special_char_count"]),
        ("URL length", feature_values["url_length"]),
    ]
    # Keep the Value column a consistent string dtype so Streamlit/PyArrow
    # can serialize the table when some indicators are text and others numeric.
    indicators_df = pd.DataFrame(indicators, columns=["Indicator", "Value"])
    indicators_df["Value"] = indicators_df["Value"].astype(str)
    st.dataframe(indicators_df, hide_index=True, use_container_width=True)

st.divider()
st.markdown("## Model Evaluation Results")
st.caption("Saved test-set results for all five models. These tables are for model comparison; live QR prediction is performed by ANN.")
results = load_results()
show_evaluation_table(results, "URL ANALYSIS (28 FEATURES)", "URL-only — 28 Features")
show_evaluation_table(results, "HYBRID ANALYSIS (71 FEATURES)", "Hybrid — 71 Features")
show_evaluation_table(results, "HTML ANALYSIS (43 FEATURES)", "Web-content / HTML — 43 Features")

st.caption("Research prototype. A benign prediction is not a guarantee that a website is safe.")
