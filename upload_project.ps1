$ErrorActionPreference = "Stop"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "Git is not installed. Install Git for Windows and try again." -ForegroundColor Red
    exit 1
}

$repository = Read-Host "Enter your empty GitHub repository URL"
if ([string]::IsNullOrWhiteSpace($repository)) {
    Write-Host "Repository URL is required." -ForegroundColor Red
    exit 1
}

if (-not (Test-Path ".git")) {
    git init
    if ($LASTEXITCODE -ne 0) { throw "Could not initialize Git repository." }
}

git add .
if ($LASTEXITCODE -ne 0) { throw "Could not add project files." }

git diff --cached --quiet
if ($LASTEXITCODE -eq 0) {
    Write-Host "There are no new changes to upload." -ForegroundColor Yellow
} else {
    git commit -m "Add phishing detection application"
    if ($LASTEXITCODE -ne 0) { throw "Git commit failed." }
}

git branch -M main
if ($LASTEXITCODE -ne 0) { throw "Could not set the main branch." }

$remotes = git remote
if ($remotes -contains "origin") {
    git remote set-url origin $repository
} else {
    git remote add origin $repository
}
if ($LASTEXITCODE -ne 0) { throw "Could not configure GitHub repository." }

git push -u origin main
if ($LASTEXITCODE -ne 0) { throw "Upload failed. Check the repository URL and GitHub sign-in." }

Write-Host "Project files uploaded to GitHub." -ForegroundColor Green
Write-Host "Next, open https://share.streamlit.io/ and create an app from this repository."
Write-Host "Set the branch to main and the main file path to app.py."
