from pathlib import Path
from urllib.parse import urlsplit, urljoin
from collections import Counter
import ipaddress
import json
import math
import re
import socket

import cv2
import httpx
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from selectolax.parser import HTMLParser

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "ANN" / "html_ann.joblib"
METADATA_PATH = ROOT / "models" / "ANN" / "html_metadata.json"
RESULTS_PATH = ROOT / "all_model_results.json"

st.set_page_config(page_title="QR and Web Content-Based Phishing Website Detection", page_icon="🛡️", layout="centered")

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    HTML_FEATURES = json.load(f)["feature_names"]

MODEL_NAMES = {
    "Gaussian_Naive_Bayes": "Gaussian Naive Bayes",
    "Linear_SVM": "Linear SVM",
    "XGBoost": "XGBoost",
    "CatBoost": "CatBoost",
    "ANN": "ANN",
}
HTML_RESULT_KEY = "HTML ANALYSIS (43 FEATURES)"

@st.cache_resource
def load_ann_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_results():
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_url(raw_url):
    raw_url = (raw_url or "").strip()
    if not raw_url:
        raise ValueError("QR code does not contain a URL.")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw_url):
        raw_url = "https://" + raw_url
    parts = urlsplit(raw_url)
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise ValueError("Only valid HTTP/HTTPS website URLs are supported.")
    return raw_url


def _is_external(reference, base_host):
    if not reference:
        return False
    parsed = urlsplit(reference)
    return bool(parsed.hostname and parsed.hostname.lower().rstrip(".") != base_host.lower().rstrip("."))


def _safe_public_url(url):
    """Avoid fetching localhost/private-network targets from uploaded QR codes."""
    parts = urlsplit(url)
    host = parts.hostname
    if not host:
        raise ValueError("URL has no hostname.")
    try:
        ip = ipaddress.ip_address(host)
        addresses = [ip]
    except ValueError:
        try:
            addresses = [ipaddress.ip_address(item[4][0]) for item in socket.getaddrinfo(host, parts.port or (443 if parts.scheme == "https" else 80), type=socket.SOCK_STREAM)]
        except socket.gaierror as exc:
            raise ValueError(f"Could not resolve website host: {exc}") from exc
    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("This URL resolves to a private or local network address and cannot be scanned.")


def fetch_html(url):
    current = normalize_url(url)
    headers = {"User-Agent": "Mozilla/5.0 (compatible; PhreshPhishScanner/1.0)"}
    with httpx.Client(follow_redirects=False, timeout=15.0, headers=headers, verify=True) as client:
        for _ in range(6):
            _safe_public_url(current)
            response = client.get(current)
            if response.status_code in (301, 302, 303, 307, 308):
                location = response.headers.get("location")
                if not location:
                    raise ValueError("Website returned a redirect without a destination.")
                current = normalize_url(urljoin(current, location))
                continue
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").lower()
            if content_type and "html" not in content_type and "xhtml" not in content_type:
                raise ValueError("The QR destination did not return an HTML webpage.")
            if len(response.content) > 5_000_000:
                raise ValueError("Webpage is larger than the 5 MB scan limit.")
            return current, response.text
    raise ValueError("Too many website redirects.")


def extract_html_features(html, page_url):
    tree = HTMLParser(html)
    page_host = (urlsplit(page_url).hostname or "").lower()
    root_text = tree.root.text(deep=True, separator=" ") if tree.root else ""
    text = " ".join((root_text or "").split())
    lower_text = text.lower()
    raw_lower = html.lower()

    anchors = tree.css("a")
    buttons = tree.css("button")
    forms = tree.css("form")
    inputs = tree.css("input")
    scripts = tree.css("script")
    links = tree.css("link")
    images = tree.css("img")
    styles = tree.css("style")
    iframes = tree.css("iframe")
    headings = tree.css("h1, h2, h3, h4, h5, h6")
    paragraphs = tree.css("p")
    lists = tree.css("ul, ol")
    tables = tree.css("table")
    comments = re.findall(r"<!--.*?-->", html, flags=re.S)

    external_hosts = set()
    external_link_count = 0
    empty_anchor_count = 0
    fragment_present = 0
    javascript_link_count = 0
    mailto_count = 0
    suspicious_extensions = {".exe", ".scr", ".zip", ".rar", ".apk", ".dmg", ".msi", ".bat", ".cmd", ".js"}
    suspicious_extension = 0

    for node in anchors:
        href = (node.attributes.get("href") or "").strip()
        if not node.text(deep=True, separator=" ").strip() and not node.css("img"):
            empty_anchor_count += 1
        if href.startswith("#"):
            fragment_present = 1
        if href.lower().startswith("javascript:"):
            javascript_link_count += 1
        if href.lower().startswith("mailto:"):
            mailto_count += 1
        if _is_external(href, page_host):
            external_link_count += 1
            host = urlsplit(urljoin(page_url, href)).hostname
            if host:
                external_hosts.add(host.lower())
        if urlsplit(href).path.lower().endswith(tuple(suspicious_extensions)):
            suspicious_extension += 1

    external_css_count = 0
    favicon_present = 0
    meta_description_length = 0
    meta_keyword_count = 0
    for node in links:
        href = node.attributes.get("href", "")
        rel = (node.attributes.get("rel") or "").lower()
        if "stylesheet" in rel:
            if _is_external(href, page_host):
                external_css_count += 1
                host = urlsplit(urljoin(page_url, href)).hostname
                if host:
                    external_hosts.add(host.lower())
        if "icon" in rel:
            favicon_present = 1
    for node in tree.css("meta"):
        name = (node.attributes.get("name") or "").lower()
        if name == "description":
            meta_description_length = len(node.attributes.get("content", ""))
        elif name == "keywords":
            keyword_content = node.attributes.get("content") or ""
            meta_keyword_count = len([x for x in keyword_content.split(",") if x.strip()])

    form_action_external_count = 0
    https_form_count = 0
    for form in forms:
        action = (form.attributes.get("action") or "").strip()
        if action and _is_external(action, page_host):
            form_action_external_count += 1
            host = urlsplit(urljoin(page_url, action)).hostname
            if host:
                external_hosts.add(host.lower())
        action_url = urljoin(page_url, action) if action else page_url
        if urlsplit(action_url).scheme.lower() == "https":
            https_form_count += 1

    external_script_count = 0
    for script in scripts:
        src = script.attributes.get("src", "")
        if _is_external(src, page_host):
            external_script_count += 1
            host = urlsplit(urljoin(page_url, src)).hostname
            if host:
                external_hosts.add(host.lower())

    password_input_count = sum((node.attributes.get("type") or "").lower() == "password" for node in inputs)
    email_input_count = sum((node.attributes.get("type") or "").lower() in ("email",) for node in inputs)
    hidden_input_count = sum((node.attributes.get("type") or "").lower() == "hidden" for node in inputs)
    urgent_terms = ("urgent", "verify", "verification", "immediately", "suspended", "expire", "limited", "confirm now", "act now")
    login_terms = ("login", "log in", "sign in", "signin", "password", "account")
    payment_terms = ("payment", "credit card", "debit card", "billing", "bank", "wallet")
    suspicious_words = set(login_terms + payment_terms + urgent_terms + ("secure", "update", "authentication", "support"))
    word_tokens = re.findall(r"[a-z]+", lower_text)
    redirect_pattern = r"(window\s*\.\s*location|document\s*\.\s*location|location\s*\.\s*(href|replace|assign)|http-equiv\s*=\s*['\"]?refresh)"
    html_has_redirect_script = int(bool(re.search(redirect_pattern, raw_lower)))
    meta_refresh_present = int(any((node.attributes.get("http-equiv") or "").lower() == "refresh" for node in tree.css("meta")))
    title_node = tree.css_first("title")
    title_length = len(title_node.text().strip()) if title_node else 0
    # Original lang_score generation logic is unavailable.
    # Pass NaN so the trained SimpleImputer fills it with its learned median.
    lang_score = np.nan
    html_length = len(html)

    features = {
        "anchor_count": len(anchors),
        "button_count": len(buttons),
        "comment_count": len(comments),
        "css_count": len(styles) + sum("stylesheet" in (n.attributes.get("rel") or "").lower() for n in links),
        "email_input_count": email_input_count,
        "empty_anchor_count": empty_anchor_count,
        "external_css_count": external_css_count,
        "external_link_count": external_link_count,
        "external_script_count": external_script_count,
        "favicon_present": favicon_present,
        "form_action_external_count": form_action_external_count,
        "form_count": len(forms),
        "fragment_present": fragment_present,
        "has_login_terms": int(any(term in lower_text for term in login_terms)),
        "has_payment_terms": int(any(term in lower_text for term in payment_terms)),
        "has_urgent_terms": int(any(term in lower_text for term in urgent_terms)),
        "heading_count": len(headings),
        "hidden_input_count": hidden_input_count,
        "html_has_redirect_script": html_has_redirect_script,
        "html_length": html_length,
        "https_form_count": https_form_count,
        "iframe_count": len(iframes),
        "image_count": len(images),
        "image_missing_alt_count": sum("alt" not in n.attributes for n in images),
        "input_count": len(inputs),
        "javascript_link_count": javascript_link_count,
        "lang_score": lang_score,
        "link_count": len(anchors),
        "list_count": len(lists),
        "mailto_count": mailto_count,
        "meta_description_length": meta_description_length,
        "meta_keyword_count": meta_keyword_count,
        "meta_refresh_present": meta_refresh_present,
        "paragraph_count": len(paragraphs),
        "password_input_count": password_input_count,
        "script_count": len(scripts),
        "suspicious_extension": suspicious_extension,
        "suspicious_word_count": sum(word in suspicious_words for word in word_tokens),
        "table_count": len(tables),
        "text_length": len(text),
        "text_to_html_ratio": len(text) / max(1, html_length),
        "title_length": title_length,
        "unique_external_hosts": len(external_hosts),
    }
    if len(features) != 43 or set(features) != set(HTML_FEATURES):
        raise RuntimeError("HTML feature extractor does not match the saved model's 43-feature metadata.")
    return features


def decode_qr(uploaded_file):
    image_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read this image. Upload a clear QR image.")
    decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(image)
    if not decoded:
        raise ValueError("No readable QR code was found in this image.")
    return normalize_url(decoded)


def predict_html(html, page_url):
    features = extract_html_features(html, page_url)
    frame = pd.DataFrame([[features[name] for name in HTML_FEATURES]], columns=HTML_FEATURES)
    prediction = int(np.asarray(load_ann_model().predict(frame)).reshape(-1)[0])
    return prediction, features


def show_html_evaluation(results):
    st.subheader("Web Content / HTML Analysis — 43 Features")
    rows = []
    matrices = []
    for model_key, model_name in MODEL_NAMES.items():
        model_results = results.get(model_key, {})
        record = model_results.get(HTML_RESULT_KEY, model_results.get("HTML"))
        if not record:
            continue
        rows.append({
            "Model": model_name,
            "Accuracy": f"{record['accuracy'] * 100:.2f}%",
            "Precision": f"{record['precision'] * 100:.2f}%",
            "Recall": f"{record['recall'] * 100:.2f}%",
            "F1-score": f"{record['f1_score'] * 100:.2f}%",
            "ROC-AUC": f"{record['roc_auc'] * 100:.2f}%",
        })
        cm = record.get("confusion_matrix")
        if cm:
            matrices.append((model_name, cm))
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.subheader("Confusion Matrices — HTML Analysis")
    for model_name, cm in matrices:
        with st.expander(model_name):
            st.dataframe(pd.DataFrame(cm, index=["Actual Benign", "Actual Phishing"], columns=["Predicted Benign", "Predicted Phishing"]), use_container_width=True)


st.title("QR and Web Content-Based Phishing Website Detection")
st.caption("PhreshPhish | QR scanning and webpage HTML analysis")
st.markdown("### Upload QR Code")
uploaded_qr = st.file_uploader("Choose a QR code image", type=["png", "jpg", "jpeg"], help="Upload an image containing a website URL QR code.")

if uploaded_qr is not None:
    upload_id = (uploaded_qr.name, len(uploaded_qr.getvalue()))
    if st.session_state.get("processed_upload_id") != upload_id:
        st.session_state.pop("scan_result", None)
        st.session_state["processed_upload_id"] = upload_id
        try:
            with st.spinner("Decoding QR code, fetching webpage and analysing HTML content..."):
                qr_url = decode_qr(uploaded_qr)
                final_url, page_html = fetch_html(qr_url)
                prediction, feature_values = predict_html(page_html, final_url)
                st.session_state["scan_result"] = (final_url, prediction, feature_values)
        except Exception as error:
            st.session_state.pop("scan_result", None)
            st.error(f"Website scan could not be completed: {error}")

if st.session_state.get("scan_result"):
    extracted_url, prediction, feature_values = st.session_state["scan_result"]
    st.divider()
    st.markdown("### Extracted URL")
    st.write(extracted_url)
    st.markdown("### Detection Result")
    if prediction == 1:
        st.error("🚨 PHISHING")
        st.write("The webpage's HTML content was classified as phishing.")
        st.warning("Avoid entering passwords, payment details or personal information.")
    else:
        st.success("✅ LEGITIMATE")
        st.write("The webpage's HTML content was classified as legitimate.")
        st.warning("A legitimate prediction does not guarantee that a website is completely safe.")

    st.markdown("### Key Web Content Indicators")
    indicators = [
        ("Password Input Field", feature_values["password_input_count"], feature_values["password_input_count"] > 0),
        ("External Form Action", feature_values["form_action_external_count"], feature_values["form_action_external_count"] > 0),
        ("Urgent Verification Terms", feature_values["has_urgent_terms"], feature_values["has_urgent_terms"] == 1),
        ("HTML Redirect Script", feature_values["html_has_redirect_script"], feature_values["html_has_redirect_script"] == 1),
        ("Multiple External Domains", feature_values["unique_external_hosts"], feature_values["unique_external_hosts"] > 1),
        ("Hidden Input Fields", feature_values["hidden_input_count"], feature_values["hidden_input_count"] > 0),
        ("External Links", feature_values["external_link_count"], feature_values["external_link_count"] > 0),
    ]
    indicator_frame = pd.DataFrame([{"Indicator": name, "Value": value, "Status": "Detected" if detected else "Not detected"} for name, value, detected in indicators])
    st.dataframe(indicator_frame, hide_index=True, use_container_width=True)
    reasons = [name for name, _, detected in indicators[:5] if detected]
    st.markdown("### Detection Reasons")
    if reasons:
        for reason in reasons:
            st.write(f"- {reason} detected in webpage content.")
    else:
        st.write("None of the five primary warning indicators were detected. The model decision is based on all 43 extracted HTML features.")

st.divider()
st.markdown("## Model Evaluation Results")
st.caption("Saved test-set results for Web Content / HTML features only. Live QR prediction uses the saved ANN HTML model.")
show_html_evaluation(load_results())
st.caption("Research prototype. A legitimate prediction is not a guarantee that a website is safe.")
