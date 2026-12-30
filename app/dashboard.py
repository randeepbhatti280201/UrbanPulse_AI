from pathlib import Path
from datetime import datetime, date, time
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import folium
from streamlit_folium import st_folium

ROOT=Path(__file__).resolve().parents[1]
SURVEY=ROOT/"data"/"surveys"/"ludhiana_traffic_survey.csv"
VEHICLES=["two_wheelers","cars","buses","trucks","autos","other_vehicles"]
ROAD_OPTIONS={"Ferozepur Road":"ferozepur_road","GT Road":"gt_road","Pakhowal Road":"pakhowal_road","Chandigarh Road":"chandigarh_road","Dugri Road":"dugri_road","Gill Road":"gill_road"}
st.set_page_config(page_title="UrbanPulse AI | Ludhiana",page_icon="🏙️",layout="wide")
st.markdown("""<style>@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;600;700&display=swap');html,body,[class*='css']{font-family:'Times New Roman',serif}.stApp{background:#f5f8f7;color:#173247}.block-container{max-width:1450px;padding-top:1.3rem}.hero{background:linear-gradient(110deg,#12364a,#147e78);padding:30px 34px;border-radius:12px;color:white;margin-bottom:22px}.hero h1{color:white;font:700 34px Georgia,serif;margin:0 0 8px}.hero p{color:#d8ece8;margin:0}.metric-card{background:white;border:1px solid #e2ece9;padding:16px;border-radius:10px}.stButton>button{background:#12a89d;color:white;border:0;border-radius:7px}.stTabs [aria-selected=true]{color:#087d75}</style>""",unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>UrbanPulse AI · Ludhiana Traffic Intelligence</h1><p>Local traffic observations, road-level analytics and experimental forecasting.</p></div>',unsafe_allow_html=True)
st.markdown("""
<style>
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
.stCaption,
.stMarkdown p,
label {
    color: #173247 !important;
}
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
.stSelectbox label,
.stNumberInput label,
.stDateInput label,
.stTimeInput label {
    color: #173247 !important;
    opacity: 1 !important;
}

.stButton button {
    color: #ffffff !important;
    font-weight: bold !important;
}

.stCaption,
.stMarkdown p {
    color: #526575 !important;
    opacity: 1 !important;
}
.stButton button,
.stButton button p {
    color: #ffffff !important;
    background-color: #12A89D !important;
    opacity: 1 !important;
    font-weight: bold !important;
}

[data-testid="stCaptionContainer"] p,
.stMarkdown p {
    color: #354b5e !important;
    opacity: 1 !important;
}
</style>
""", unsafe_allow_html=True)
if not SURVEY.exists(): st.error(f"Survey file not found: {SURVEY}");st.stop()
df=pd.read_csv(SURVEY)
for c in VEHICLES+['average_speed_kmh']: df[c]=pd.to_numeric(df[c],errors='coerce')
df['total_vehicles']=df[VEHICLES].sum(axis=1,min_count=len(VEHICLES))
df['date_time']=pd.to_datetime(df['date'].astype(str)+' '+df['start_time'].astype(str),errors='coerce')
df=df.dropna(subset=['total_vehicles','date_time']).copy()
df['period']=df['date_time'].dt.strftime('%H:%M')+'–'+df['end_time'].astype(str)
st.caption("Data source: data/surveys/ludhiana_traffic_survey.csv · These are manual survey intervals, not live traffic readings.")
with st.sidebar:
 st.title("UrbanPulse AI")
 roads=['All roads']+sorted(df['location'].dropna().unique().tolist())
 selected=st.selectbox("Filter by road",roads)
 if selected!='All roads': view=df[df.location==selected].copy()
 else: view=df.copy()
 st.markdown('---');st.caption(f"{len(view)} of {len(df)} survey intervals shown")
if view.empty: st.warning("No observations match this filter.");st.stop()
total=int(view.total_vehicles.sum());avg=float(view.total_vehicles.mean());speed=float(view.average_speed_kmh.mean())
c1,c2,c3,c4=st.columns(4)
c1.metric("Survey intervals",len(view));c2.metric("Vehicles counted",f"{total:,}");c3.metric("Avg. vehicles / interval",f"{avg:,.1f}");c4.metric("Avg. observed speed",f"{speed:.1f} km/h")
st.markdown("### Traffic observations by road")
road_summary=view.groupby('location',as_index=False).agg(total_vehicles=('total_vehicles','sum'),avg_speed=('average_speed_kmh','mean'),intervals=('total_vehicles','count'))
left,right=st.columns(2)
with left: st.plotly_chart(px.bar(road_summary,x='location',y='total_vehicles',color='location',labels={'location':'Road','total_vehicles':'Vehicles counted'},title='Vehicles counted in available intervals'),use_container_width=True)
with right:
 vehicle_totals=view[VEHICLES].sum().rename_axis('vehicle_type').reset_index(name='count');vehicle_totals['vehicle_type']=vehicle_totals.vehicle_type.str.replace('_',' ').str.title()
 st.plotly_chart(px.pie(vehicle_totals,names='vehicle_type',values='count',hole=.55,title='Vehicle category mix'),use_container_width=True)
st.markdown("### Road-level observations")
st.dataframe(view[['date','start_time','end_time','location','direction',*VEHICLES,'total_vehicles','average_speed_kmh','weather','observer_notes']],use_container_width=True,hide_index=True)
st.download_button("Download filtered survey CSV",view.to_csv(index=False).encode('utf-8'),"urbanpulse_ludhiana_survey.csv","text/csv")
st.markdown("### Interactive Ludhiana map")
m=folium.Map(location=[30.9000,75.8573],zoom_start=12,tiles='OpenStreetMap')
# No road-specific pins are fabricated: use the website map search for geocoded road locations.
st_folium(m,use_container_width=True,height=440)
st.caption("Map centre is a city locator. Road-level pins are not geocoded in this offline dashboard; use the website map search for precise OpenStreetMap place results.")
st.markdown("### Experimental prediction")
st.warning("The current local survey contains only four observations. The trained model is for pipeline demonstration; its estimates are not reliable traffic forecasts.")
with st.form('predict'):
 col1,col2=st.columns(2)
 with col1:
  road=st.selectbox('Select road',list(ROAD_OPTIONS.keys()));pred_date=st.date_input('Prediction date',date.today());pred_time=st.time_input('Prediction time',time(17,0))
 with col2:
  temp=st.number_input('Temperature (°C)',-10.0,60.0,25.0);rain=st.number_input('Rainfall in 1 hour (mm)',0.0,500.0,0.0);weather=st.selectbox('Weather',['Clear','Clouds','Rain','Drizzle','Fog','Haze','Thunderstorm'])
 api_url=st.text_input('FastAPI address','http://127.0.0.1:8000')
 submitted=st.form_submit_button('Get experimental estimate')
if submitted:
 payload={'location_id':ROAD_OPTIONS[road],'prediction_time':datetime.combine(pred_date,pred_time).isoformat(),'temperature_c':temp,'rain_1h_mm':rain,'weather':weather}
 try:
  response=requests.post(api_url.rstrip('/')+'/traffic/predict',json=payload,timeout=20)
  if response.ok:
   result=response.json();st.metric('Estimated vehicles per hour',f"{result['predicted_vehicles_per_hour']:,.1f}");st.caption(result.get('training_rows_note','Experimental model output.'))
  else: st.error(f"API returned {response.status_code}: {response.text}")
 except requests.RequestException as exc: st.error(f"Could not connect to FastAPI. Start the API server first. Details: {exc}")
st.markdown('---');st.caption('UrbanPulse AI · Data transparency: observed counts, map context and experimental estimates are presented separately.')
