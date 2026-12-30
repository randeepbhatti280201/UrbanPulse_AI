# UrbanPulse AI — Ludhiana Smart Mobility

This version adds a multi-page FastAPI website, separate user/admin sign-in, an interactive OpenStreetMap view, a Ludhiana survey dashboard and the existing experimental traffic prediction API.

## Setup (Windows PowerShell, from this folder)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again.

## Start the website and API

```powershell
$env:SESSION_SECRET = (py -c "import secrets; print(secrets.token_urlsafe(32))")
$env:ADMIN_USERNAME = "admin"
# Create a password hash with the command below, then paste the printed hash into ADMIN_PASSWORD_HASH.
py -c "from pwdlib import PasswordHash; print(PasswordHash.recommended().hash(input('New admin password: ')))"
$env:ADMIN_PASSWORD_HASH = "PASTE_HASH_HERE"
py -m uvicorn api.main:app --reload
```

Website: http://127.0.0.1:8000 · API docs: http://127.0.0.1:8000/docs

## Start the traffic dashboard (second terminal)

```powershell
py -m streamlit run app/dashboard.py
```

Dashboard: http://localhost:8501

## Website pages

Home, About, Services, Traffic Updates, Our Team, Contact, Interactive Ludhiana Map, User Register/Login and Admin Login. User accounts are stored locally in `data/urbanpulse_users.sqlite3` with hashed passwords. Admin credentials are supplied through environment variables; do not commit secrets.

## Data and model limitations

The original Ludhiana survey file contains four observed 15-minute records and is kept unchanged. A separate file, `data/surveys/ludhiana_traffic_synthetic_demo.csv`, contains 50 simulated demonstration records. These simulated rows are not genuine field observations. The model-training script uses both files to demonstrate the training pipeline, but deliberately does not calculate accuracy metrics because simulated data is included. Predictions are experimental estimates only, not verified or live traffic forecasts. Run `py -m src.train_traffic_model` from the project root to rebuild the model. OpenStreetMap supplies map/road context, not live traffic speed or volume. Add verified, repeated observations before making performance claims.

## Notes

- The original Minnesota traffic dataset is not used by the new Ludhiana dashboard.
- Map search requires internet access and uses OpenStreetMap Nominatim; please follow its usage policy.
- The contact page currently prepares an email to a placeholder address. Replace it with the project's real contact address before publishing.
- Set `COOKIE_HTTPS_ONLY=true` behind HTTPS in production and use a stable, private `SESSION_SECRET`.
