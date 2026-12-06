PHRESHPHISH - PHISHING WEBSITE DETECTION

PROJECT CONTENTS
----------------
app.py                  Streamlit application
models/                 Saved models for all five algorithms
all_model_results.json  Evaluation metrics and confusion matrices
requirements.txt        Python packages required by the application
runtime.txt             Python version used on Streamlit Community Cloud
upload_project.bat      Windows helper to upload the project to GitHub
upload_project.ps1      PowerShell commands used by the upload helper

RUN THE APPLICATION ON YOUR COMPUTER
------------------------------------
1. Install Python 3.11 and Git for Windows.
2. Open this project folder in Command Prompt or PowerShell.
3. Install the required packages:

   pip install -r requirements.txt

4. Start the dashboard:

   streamlit run app.py

PUBLISH THE PROJECT ON STREAMLIT COMMUNITY CLOUD
------------------------------------------------
1. Create an empty repository on GitHub.
2. Double-click upload_project.bat in this folder.
3. Paste the HTTPS URL of your GitHub repository when asked.
4. Complete GitHub sign-in if Git requests it.
5. Open https://share.streamlit.io/ and sign in with GitHub.
6. Select the repository, choose branch main, and set the main file path to app.py.
7. Click Deploy.

MODEL AND PREDICTION DETAILS
----------------------------
The application includes saved model files for Gaussian Naive Bayes, Linear SVM,
XGBoost, CatBoost and ANN. The URL-only, HTML/Web-content and Hybrid model
artifacts and their saved evaluation results are included where available.

Live URL and QR-code predictions currently use the selected algorithm's URL-only
28-feature model. HTML/Web-content and Hybrid metrics are displayed for model
comparison; they are not live webpage predictions. A URL or QR code by itself
does not provide the webpage HTML needed for those feature sets.

The application loads saved models and does not train them during deployment.
A benign prediction is not a guarantee that a website is completely safe.
