from pathlib import Path
from urllib.parse import urlsplit, urljoin
from collections import Counter
import ipaddress
import json
import math
import re
import socket
import time

import cv2
import httpx
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from selectolax.lexbor import LexborHTMLParser

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "ANN" / "html_26_easy_ann.joblib"
METADATA_PATH = ROOT / "models" / "ANN" / "html_26_easy_metadata.json"
RESULTS_PATH = ROOT / "all_model_results.json"

st.set_page_config(page_title="QR Code and HTML-Based Phishing Detection", page_icon="🛡️", layout="centered")

if not METADATA_PATH.is_file():
    raise FileNotFoundError(
        f"ANN metadata not found: {METADATA_PATH}. "
        "Keep models/ANN/html_26_easy_metadata.json beside app.py."
    )

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

MODEL_FEATURES = metadata.get("features", metadata.get("feature_names"))
if not isinstance(MODEL_FEATURES, list) or len(MODEL_FEATURES) != 26:
    raise ValueError("html_26_easy_metadata.json must contain exactly 26 feature names.")

HTML_FEATURES = MODEL_FEATURES


MODEL_NAMES = {
    "Gaussian_Naive_Bayes": "Gaussian Naive Bayes",
    "Linear_SVM": "Linear SVM",
    "XGBoost": "XGBoost",
    "CatBoost": "CatBoost",
    "ANN": "ANN",
}
HTML_RESULT_KEY = "HYBRID ANALYSIS (71 FEATURES)"

# Live ANN input: 26 straightforward DOM/count features; other 17 are NaN
# and are median-imputed by the saved training pipeline.
EASY_MODEL_FEATURES = {
    "anchor_count", "button_count", "comment_count", "css_count",
    "email_input_count", "empty_anchor_count", "favicon_present",
    "form_count", "heading_count", "hidden_input_count", "html_length",
    "iframe_count", "image_count", "input_count", "javascript_link_count",
    "link_count", "list_count", "mailto_count", "meta_description_length",
    "meta_keyword_count", "paragraph_count", "password_input_count",
    "script_count", "table_count", "text_length", "title_length",
}

@st.cache_resource
def load_ann_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"ANN model file not found: {MODEL_PATH}. "
            "Keep models/ANN/html_26_easy_ann.joblib beside app.py."
        )
    model = joblib.load(MODEL_PATH)
    if not hasattr(model, "predict"):
        raise TypeError("The saved ANN artifact does not provide a predict() method.")
    return model

@st.cache_data
def load_results():
    candidates = [ROOT / "saved_results.json", RESULTS_PATH]
    for path in candidates:
        if path.is_file():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError("Evaluation results JSON was not found (saved_results.json).")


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
    """
    Fetch a public webpage for HTML analysis.
    Retry only transient network/server failures. Do not attempt to bypass
    authentication, payment, access-control, or missing-page responses.
    """
    current = normalize_url(url)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Cache-Control": "no-cache",
    }

    retryable_statuses = {408, 425, 429, 500, 502, 503, 504}
    max_attempts = 3

    with httpx.Client(
        follow_redirects=False,
        timeout=httpx.Timeout(20.0, connect=10.0),
        headers=headers,
        verify=True,
    ) as client:
        for redirect_count in range(6):
            _safe_public_url(current)
            response = None

            for attempt in range(max_attempts):
                try:
                    response = client.get(current)
                except (httpx.TimeoutException, httpx.NetworkError) as exc:
                    if attempt == max_attempts - 1:
                        raise ValueError(
                            f"Website could not be reached after {max_attempts} attempts: {exc}"
                        ) from exc
                    time.sleep(1.0 * (attempt + 1))
                    continue

                if response.status_code in (301, 302, 303, 307, 308):
                    break

                if response.status_code in retryable_statuses and attempt < max_attempts - 1:
                    retry_after = response.headers.get("retry-after")
                    try:
                        delay = min(float(retry_after), 5.0) if retry_after else (attempt + 1)
                    except (TypeError, ValueError):
                        delay = attempt + 1
                    time.sleep(delay)
                    continue
                break

            if response is None:
                raise ValueError("Website did not return a response.")

            if response.status_code in (301, 302, 303, 307, 308):
                location = response.headers.get("location")
                if not location:
                    raise ValueError("Website returned a redirect without a destination.")
                current = normalize_url(urljoin(current, location))
                continue

            status_messages = {
                400: "HTTP 400: The target server rejected the request as invalid.",
                401: "HTTP 401: The target website requires authentication.",
                402: "HTTP 402: The target server requires payment or blocks this request.",
                403: "HTTP 403: The target server denied access to the webpage.",
                404: "HTTP 404: The requested webpage does not exist at this URL.",
                410: "HTTP 410: The webpage has been permanently removed.",
                429: "HTTP 429: The target server is rate-limiting requests. Try again later.",
            }
            if response.status_code in status_messages:
                raise ValueError(
                    status_messages[response.status_code]
                    + " The ANN model cannot analyse this page because its HTML was not provided."
                )

            if response.status_code >= 400:
                raise ValueError(
                    f"Target website returned HTTP {response.status_code}. "
                    "Its HTML is unavailable to the scanner, so no ANN prediction can be made."
                )

            content_type = (response.headers.get("content-type") or "").lower()
            if content_type and "html" not in content_type and "xhtml" not in content_type:
                raise ValueError("The URL did not return an HTML webpage.")
            if len(response.content) > 5_000_000:
                raise ValueError("Webpage is larger than the 5 MB scan limit.")

            html = response.text or ""
            if not html.strip():
                raise ValueError("The website returned an empty HTML response.")
            return current, html

    raise ValueError("Too many website redirects.")


def _safe_text(value):
    """Return a normalized string even when an HTML parser returns None."""
    if value is None:
        return ""
    return str(value)


def extract_html_features(html, page_url):
    html = _safe_text(html)
    tree = LexborHTMLParser(html)
    page_host = (urlsplit(page_url).hostname or "").lower()
    root_text = tree.root.text(deep=True, separator=" ") if tree.root else ""
    text = " ".join(_safe_text(root_text).split())
    lower_text = text.lower()
    raw_lower = (html or "").lower()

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
    comments = re.findall(r"<!--.*?-->", html or "", flags=re.S)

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
        if not _safe_text(node.text(deep=True, separator=" ")).strip() and not node.css("img"):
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
            meta_content = node.attributes.get("content") or ""
            meta_keyword_count = len([x for x in meta_content.split(",") if x.strip()])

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
    title_length = len(_safe_text(title_node.text()).strip()) if title_node else 0
    # Original lang_score generation logic is unavailable.
    # Pass NaN so the trained SimpleImputer fills it with its learned median.
    lang_score = np.nan
    html_length = len(html or '')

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
    # Return the full set of currently calculated HTML indicators.
    # The 26-feature ANN input is selected separately in predict_html().
    if len(features) != 43:
        raise RuntimeError(f"Expected 43 extracted HTML values for dashboard indicators, got {len(features)}.")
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



URL_FEATURES = [
    "digit_count", "dot_count", "external_domain_count", "has_at_symbol",
    "has_double_slash_path", "has_ip_address", "hostname_digit_ratio",
    "hostname_entropy", "hostname_has_dash", "hostname_length", "https_flag",
    "https_token_in_host", "hyphen_count", "path_length", "path_segment_count",
    "percent_encoded_count", "port_present", "query_length", "query_param_count",
    "special_char_count", "subdomain_count", "underscore_count",
    "url_digit_ratio", "url_entropy", "url_length", "www_present",
    "has_punycode", "is_shortener"
]

SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
    "buff.ly", "cutt.ly", "rebrand.ly", "shorturl.at", "rb.gy"
}

def _entropy(value):
    value = str(value or "")
    if not value:
        return 0.0
    counts = Counter(value)
    length = len(value)
    return float(-sum((n / length) * math.log2(n / length) for n in counts.values()))

def extract_url_features(page_url, html):
    parts = urlsplit(page_url)
    host = (parts.hostname or "").lower().strip(".")
    path = parts.path or ""
    query = parts.query or ""
    full_url = page_url or ""
    try:
        ipaddress.ip_address(host)
        has_ip = 1
    except ValueError:
        has_ip = 0

    tree = LexborHTMLParser(_safe_text(html))
    external_hosts = set()
    for node in tree.css("a[href], link[href], script[src], form[action], img[src], iframe[src]"):
        ref = (node.attributes.get("href") or node.attributes.get("src") or node.attributes.get("action") or "").strip()
        if not ref:
            continue
        absolute = urljoin(page_url, ref)
        ref_host = (urlsplit(absolute).hostname or "").lower().strip(".")
        if ref_host and ref_host != host:
            external_hosts.add(ref_host)

    hostname_labels = host.split(".") if host else []
    subdomain_count = max(0, len(hostname_labels) - 2)
    special_chars = sum(not c.isalnum() for c in full_url)
    query_params = [x for x in query.split("&") if x]
    try:
        port_present = int(parts.port is not None)
    except ValueError:
        port_present = 0

    values = {
        "digit_count": sum(c.isdigit() for c in full_url),
        "dot_count": full_url.count("."),
        "external_domain_count": len(external_hosts),
        "has_at_symbol": int("@" in full_url),
        "has_double_slash_path": int("//" in path),
        "has_ip_address": has_ip,
        "hostname_digit_ratio": sum(c.isdigit() for c in host) / max(1, len(host)),
        "hostname_entropy": _entropy(host),
        "hostname_has_dash": int("-" in host),
        "hostname_length": len(host),
        "https_flag": int(parts.scheme.lower() == "https"),
        "https_token_in_host": int("https" in host),
        "hyphen_count": full_url.count("-"),
        "path_length": len(path),
        "path_segment_count": len([x for x in path.split("/") if x]),
        "percent_encoded_count": len(re.findall(r"%[0-9a-fA-F]{2}", full_url)),
        "port_present": port_present,
        "query_length": len(query),
        "query_param_count": len(query_params),
        "special_char_count": special_chars,
        "subdomain_count": subdomain_count,
        "underscore_count": full_url.count("_"),
        "url_digit_ratio": sum(c.isdigit() for c in full_url) / max(1, len(full_url)),
        "url_entropy": _entropy(full_url),
        "url_length": len(full_url),
        "www_present": int(host.startswith("www.")),
        "has_punycode": int("xn--" in host),
        "is_shortener": int(host in SHORTENER_DOMAINS or any(host.endswith("." + d) for d in SHORTENER_DOMAINS)),
    }
    return values


def predict_html(html, page_url):
    # Extract the same HTML indicators already implemented in this deployed app.
    html_features = extract_html_features(html, page_url)

    missing = [name for name in MODEL_FEATURES if name not in html_features]
    if missing:
        raise RuntimeError("HTML feature extractor is missing model inputs: " + ", ".join(missing))

    # Strictly follow the uploaded 26-feature metadata order.
    frame = pd.DataFrame(
        [[html_features[name] for name in MODEL_FEATURES]],
        columns=MODEL_FEATURES,
    )

    try:
        raw_prediction = load_ann_model().predict(frame)
    except Exception as exc:
        raise RuntimeError(
            "26-feature ANN prediction failed. Confirm that "
            "models/ANN/html_26_easy_ann.joblib and "
            "models/ANN/html_26_easy_metadata.json belong to the same training run. "
            f"Details: {exc}"
        ) from exc

    prediction = int(np.asarray(raw_prediction).reshape(-1)[0])
    if prediction not in (0, 1):
        raise RuntimeError(f"ANN returned unexpected class label: {prediction}")
    return prediction, html_features


def show_html_evaluation(results):
    st.subheader("Previous Five Models – HTML Evaluation (43 Features)")
    st.caption(
        "Historical comparison from the earlier 43-feature HTML experiment. "
        "These metrics are not the evaluation scores of the new 26-feature ANN."
    )

    rows = []
    confusion_rows = []

    for model_key, model_name in MODEL_NAMES.items():
        model_results = results.get(model_key, {})

        if model_key == "ANN":
            record = model_results.get("HTML", {})
        else:
            record = model_results.get(
                "HTML ANALYSIS (43 FEATURES)",
                model_results.get("HTML", {})
            )

        if not record or "accuracy" not in record:
            continue

        rows.append({
            "Model": model_name,
            "Accuracy": f"{record['accuracy'] * 100:.2f}%",
            "Precision": f"{record['precision'] * 100:.2f}%",
            "Recall": f"{record['recall'] * 100:.2f}%",
            "F1-score": f"{record['f1_score'] * 100:.2f}%",
            "ROC-AUC": f"{record['roc_auc'] * 100:.2f}%",
        })

        matrix = record.get("confusion_matrix")
        if matrix and len(matrix) == 2 and len(matrix[0]) == 2 and len(matrix[1]) == 2:
            confusion_rows.append({
                "Model": model_name,
                "TN": matrix[0][0],
                "FP": matrix[0][1],
                "FN": matrix[1][0],
                "TP": matrix[1][1],
            })

    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.warning("Previous HTML evaluation metrics were not found in all_model_results.json.")

    if confusion_rows:
        st.markdown("#### Confusion Matrix")
        st.dataframe(pd.DataFrame(confusion_rows), hide_index=True, use_container_width=True)
        st.caption("TN = True Negative • FP = False Positive • FN = False Negative • TP = True Positive")


st.title("QR Code and HTML-Based Phishing Detection")
st.caption("Live prediction: saved ANN trained on 26 HTML features.")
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
            st.caption(
                "ANN prediction requires the target server to return readable HTML. "
                "If DNS fails or the server returns 400/401/402/403/404, the page "
                "cannot be parsed and no ANN prediction can be made."
            )

if st.session_state.get("scan_result"):
    extracted_url, prediction, feature_values = st.session_state["scan_result"]
    st.divider()
    st.markdown("### Extracted URL")
    st.code(extracted_url, language=None)

    st.markdown("### Final Prediction")
    if prediction == 1:
        st.error("🚨 PHISHING")
    else:
        st.success("✅ LEGITIMATE")

    st.markdown("### Key Indicators")
    indicators = [
        ("Password Input", feature_values["password_input_count"], feature_values["password_input_count"] > 0),
        ("External Form Action", feature_values["form_action_external_count"], feature_values["form_action_external_count"] > 0),
        ("Urgent Terms", feature_values["has_urgent_terms"], feature_values["has_urgent_terms"] == 1),
        ("HTML Redirect Script", feature_values["html_has_redirect_script"], feature_values["html_has_redirect_script"] == 1),
        ("Multiple External Domains", feature_values["unique_external_hosts"], feature_values["unique_external_hosts"] > 1),
        ("Hidden Input", feature_values["hidden_input_count"], feature_values["hidden_input_count"] > 0),
        ("External Links", feature_values["external_link_count"], feature_values["external_link_count"] > 0),
    ]
    indicator_frame = pd.DataFrame([
        {
            "Key Indicator": name,
            "Value": value,
            "Status": "Detected" if detected else "Not Detected",
        }
        for name, value, detected in indicators
    ])
    st.dataframe(indicator_frame, hide_index=True, use_container_width=True)

st.divider()
show_html_evaluation(load_results())

