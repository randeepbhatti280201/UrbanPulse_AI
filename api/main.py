"""UrbanPulse AI FastAPI application: public site, user accounts and traffic API."""
from datetime import datetime
from pathlib import Path
from secrets import token_urlsafe
import os, sqlite3, html
import smtplib
from email.message import EmailMessage
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware
from pwdlib import PasswordHash
from dotenv import load_dotenv
from pydantic import BaseModel, Field
env_file = Path(__file__).resolve().parent / ".env"

if env_file.exists():
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "ludhiana_traffic_model.joblib"
DB_PATH = ROOT / "data" / "urbanpulse_users.sqlite3"
LOCATIONS = [
    {"id":"ferozepur_road","name":"Ferozepur Road","area":"South-west Ludhiana"},
    {"id":"gt_road","name":"GT Road","area":"Central / east Ludhiana"},
    {"id":"pakhowal_road","name":"Pakhowal Road","area":"South Ludhiana"},
    {"id":"chandigarh_road","name":"Chandigarh Road","area":"East Ludhiana"},
    {"id":"jalandhar_bypass","name":"Jalandhar Bypass","area":"North Ludhiana"},
    {"id":"gill_road","name":"Gill Road","area":"South Ludhiana"},
    {"id":"dugri_road","name":"Dugri Road","area":"South Ludhiana"},
]
app = FastAPI(title="UrbanPulse AI - Ludhiana Traffic API", description="Ludhiana traffic analytics and experimental forecasting API.", version="2.0.0")
app.add_middleware(SessionMiddleware, secret_key=os.getenv("SESSION_SECRET", token_urlsafe(32)), max_age=3600, same_site="lax", https_only=os.getenv("COOKIE_HTTPS_ONLY","false").lower()=="true")
app.mount("/static", StaticFiles(directory=ROOT/"static"), name="static")
templates = Jinja2Templates(directory=str(ROOT/"templates"))
password_hasher = PasswordHash.recommended()
if not os.getenv("ADMIN_PASSWORD_HASH") and os.getenv("ADMIN_PASSWORD"):
    os.environ["ADMIN_PASSWORD_HASH"] = password_hasher.hash(
        os.getenv("ADMIN_PASSWORD")
    )
NAV=[("Home","/"),("About","/about"),("Services","/services"),("Traffic Updates","/blog"),("Our Team","/team"),("Contact","/contact")]

def db():
    DB_PATH.parent.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(DB_PATH); conn.execute("CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, email TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL, created_at TEXT NOT NULL)"); conn.commit(); return conn

def page(request:Request, name:str, title:str, active:str, **extra):
        return templates.TemplateResponse(
        request=request,
        name=name + ".html",
        context={"request": request, "title": title, "active": active, "nav_items": NAV, **extra}
    )
@app.get("/",response_class=HTMLResponse)
def home(request:Request): return page(request,"home","Smarter mobility","/")
@app.get("/about",response_class=HTMLResponse)
def about(request:Request): return page(request,"about","About","/about")
@app.get("/services",response_class=HTMLResponse)
def services(request:Request): return page(request,"services","Services","/services")
@app.get("/blog",response_class=HTMLResponse)
def blog(request:Request): return page(request,"blog","Traffic updates","/blog")
@app.get("/team",response_class=HTMLResponse)
def team(request:Request): return page(request,"team","Our team","/team")
@app.get("/contact",response_class=HTMLResponse)
def contact(request:Request): return page(request,"contact","Contact","/contact")
@app.post("/contact", response_class=HTMLResponse)
def send_contact_message(
    request: Request,
    name: str = Form(...),
    email: str = Form(...),
    message: str = Form(...)
):
    # Reload the private local .env file for this request so the contact
    # route uses the same SMTP settings that were verified from CMD.
    load_dotenv(dotenv_path=env_file, override=True)
    sender_email = os.getenv("SMTP_EMAIL", "").strip()
    app_password = os.getenv("SMTP_APP_PASSWORD", "").strip().replace(" ", "")

    if not sender_email or not app_password:
        print("CONTACT EMAIL ERROR: SMTP_EMAIL or SMTP_APP_PASSWORD is missing from api/.env")
        return RedirectResponse("/contact?error=1", status_code=303)

    try:
        msg = EmailMessage()
        msg["Subject"] = "New UrbanPulse AI Contact Message"
        msg["From"] = sender_email
        msg["To"] = sender_email
        msg["Reply-To"] = email.strip()
        msg.set_content(
            f"Name: {name.strip()}\\n"
            f"Email: {email.strip()}\\n\\n"
            f"Message:\\n{message.strip()}"
        )

        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as server:
            server.login(sender_email, app_password)
            server.send_message(msg)

        print("CONTACT EMAIL SENT SUCCESSFULLY")
        return RedirectResponse("/contact?sent=1", status_code=303)

    except Exception as e:
        print("CONTACT EMAIL ERROR:", type(e).__name__, str(e))
        return RedirectResponse("/contact?error=1", status_code=303)
@app.get("/map",response_class=HTMLResponse)
def map_page(request:Request): return page(request,"map","Ludhiana map","/services")

@app.get("/dashboard", response_class=HTMLResponse)
def dashboard_page(request: Request):
    return page(request, "dashboard", "Analytics Dashboard", "/dashboard")
@app.get("/dashboard/data")
def dashboard_data():
    survey_file = ROOT / "data" / "surveys" / "ludhiana_traffic_survey.csv"

    df = pd.read_csv(survey_file)

    vehicles = [
        "two_wheelers", "cars", "buses",
        "trucks", "autos", "other_vehicles"
    ]

    for column in vehicles + ["average_speed_kmh"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["total_vehicles"] = df[vehicles].sum(axis=1)

    road_data = (
        df.groupby("location")["total_vehicles"]
        .sum()
        .reset_index()
    )

    vehicle_data = df[vehicles].sum()

    return {
        "intervals": int(len(df)),
        "vehicles": int(df["total_vehicles"].sum()),
        "average": round(float(df["total_vehicles"].mean()), 1),
        "speed": round(float(df["average_speed_kmh"].mean()), 1),
        "roads": road_data["location"].tolist(),
        "road_counts": road_data["total_vehicles"].tolist(),
        "vehicle_labels": [
            name.replace("_", " ").title()
            for name in vehicles
        ],
        "vehicle_counts": vehicle_data.tolist()
    }


@app.get("/user/register",response_class=HTMLResponse)
def register_page(request:Request): return page(request,"register","Create account","/user/register")
@app.post("/user/register",response_class=HTMLResponse)
def register_user(request:Request,name:str=Form(...),email:str=Form(...),password:str=Form(...)):
    name=name.strip(); email=email.strip().lower()
    if len(name)>80 or len(password)<8 or len(email)>254: return page(request,"register","Create account","/user/register",message="Please enter a valid name, email and password of at least 8 characters.")
    conn=db()
    try:
        conn.execute("INSERT INTO users(name,email,password_hash,created_at) VALUES(?,?,?,?)",(name,email,password_hasher.hash(password),datetime.utcnow().isoformat()));conn.commit()
    except sqlite3.IntegrityError:
        conn.close();return page(request,"register","Create account","/user/register",message="An account with that email already exists. Please sign in.")
    conn.close();request.session["user_email"]=email;request.session["user_name"]=name
    return RedirectResponse("/user/account",status_code=303)
@app.get("/user/login",response_class=HTMLResponse)
def user_login_page(request:Request): return page(request,"login","User sign in","/user/login")
@app.post("/user/login",response_class=HTMLResponse)
def user_login(request:Request,email:str=Form(...),password:str=Form(...)):
    conn=db(); row=conn.execute("SELECT name,email,password_hash FROM users WHERE email=?",(email.strip().lower(),)).fetchone();conn.close()
    if not row or not password_hasher.verify(password,row[2]): return page(request,"login","User sign in","/user/login",message="Email or password is incorrect.")
    request.session["user_email"]=row[1];request.session["user_name"]=row[0];return RedirectResponse("/user/account",status_code=303)
@app.get("/user/account",response_class=HTMLResponse)
def user_account(request:Request):
    if not request.session.get("user_email"): return RedirectResponse("/user/login",status_code=303)
    safe_name=html.escape(str(request.session.get("user_name","User")))
    return HTMLResponse(f"<!doctype html><html><meta name='viewport' content='width=device-width'><title>Your account</title><body style='font-family:Arial;background:#f5f8f7;padding:40px'><main style='max-width:650px;margin:auto;background:white;padding:32px;border-radius:12px'><h1>Welcome, {safe_name}!</h1><p>You are signed in to the UrbanPulse AI demo website.</p><p><a href='/'>Return to home</a> · <a href='/user/logout'>Sign out</a></p></main></body></html>")
@app.get("/user/logout")
def user_logout(request:Request): request.session.pop("user_email",None);request.session.pop("user_name",None);return RedirectResponse("/",status_code=303)

class TrafficPredictionRequest(BaseModel):
    location_id:str=Field(...,description="One of the IDs returned by /traffic/locations")
    prediction_time:datetime
    temperature_c:float=Field(25,ge=-10,le=60)
    rain_1h_mm:float=Field(0,ge=0,le=500)
    weather:str=Field("Clear",min_length=1,max_length=40)
@app.get("/health")
def health(): return {"status":"ok","service":"UrbanPulse AI Ludhiana Traffic API","ludhiana_model_ready":MODEL_PATH.exists()}
@app.get("/traffic/locations")
def get_locations(): return {"city":"Ludhiana","locations":LOCATIONS}
@app.post("/traffic/predict")
def predict_traffic(payload:TrafficPredictionRequest):
    location=next((item for item in LOCATIONS if item["id"]==payload.location_id),None)
    if location is None: raise HTTPException(404,"Unknown road. Fetch available roads from /traffic/locations.")
    if not MODEL_PATH.exists(): raise HTTPException(503,"Ludhiana model is not trained. Add local observations and train it first.")
    t=payload.prediction_time
    features=pd.DataFrame([{"location":location["name"],"hour":t.hour,"day_of_week":t.weekday(),"month":t.month,"is_weekend":int(t.weekday()>=5),"temperature_c":payload.temperature_c,"rain_1h_mm":payload.rain_1h_mm,"weather":payload.weather}])
    try: predicted=max(0.0,float(joblib.load(MODEL_PATH).predict(features)[0]))
    except Exception as exc: raise HTTPException(500,f"Could not run the Ludhiana model: {exc}") from exc
    return {"city":"Ludhiana","location":location,"prediction_time":t.isoformat(),"predicted_vehicles_per_hour":round(predicted,1),"congestion_level":None,"congestion_note":"Experimental estimate only. Road-specific thresholds and reliable accuracy require more local observations.","data_status":"experimental_model_prediction","training_rows_note":"Model uses 4 observed sample rows plus 50 simulated demonstration rows. This is not live traffic and accuracy has not been validated; do not treat the estimate as reliable."}

@app.get("/admin/login",response_class=HTMLResponse)
def admin_login_page(): return HTMLResponse((ROOT/"templates"/"admin_login.html").read_text(encoding="utf-8"))
@app.post("/admin/login")
def admin_login(request: Request, username: str = Form(...), password: str = Form(...)):
    admin_username = os.getenv("ADMIN_USERNAME")
    admin_password = os.getenv("ADMIN_PASSWORD")
    admin_password_hash = os.getenv("ADMIN_PASSWORD_HASH")

    if not admin_password_hash and admin_password:
        admin_password_hash = password_hasher.hash(admin_password)

    if not admin_username or not admin_password_hash:
        raise HTTPException(503, "Admin credentials are not configured.")

    if username != admin_username or not password_hasher.verify(password, admin_password_hash):
        raise HTTPException(401, "Incorrect username or password.")

    request.session.clear()
    request.session["admin_authenticated"] = True

    return RedirectResponse("/admin/dashboard", status_code=303)
@app.get("/admin/dashboard", response_class=HTMLResponse)
def admin_dashboard(request:Request):
    if not request.session.get("admin_authenticated"): return RedirectResponse("/admin/login",status_code=303)
    return HTMLResponse((ROOT/"templates"/"adminlte_dashboard.html").read_text(encoding="utf-8"))
@app.get("/admin/logout")
def admin_logout(request:Request): request.session.clear();return RedirectResponse("/admin/login",status_code=303)
