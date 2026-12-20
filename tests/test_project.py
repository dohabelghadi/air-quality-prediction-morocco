import os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.airsense.demo import sample_data
from src.airsense.features import prepare,engineer,PM25,AQI,WEATHER
from scripts.benchmark import split_time,run
from federated.task import initialize,train_local,evaluate
_DB=tempfile.TemporaryDirectory()
os.environ["AIRSENSE_MODE"]="demo"
os.environ["APP_DATABASE"]=str(Path(_DB.name)/"test.sqlite3")
from air_quality_web_app.app import app,model_hub,weather_service,build_feature_row
from src.airsense.history import load_history,filter_history,summarise,aggregate,clean_observations
ROOT=Path(__file__).resolve().parents[1]
AGGREGATE=ROOT/"data/historical/daily_city_summary.csv"


class DataTests(unittest.TestCase):
    def test_contract(self):
        self.assertEqual((len(WEATHER),len(PM25),len(AQI)),(16,29,33))
        self.assertFalse(set(PM25)&{"pm2_5","aqi","pm_total","pm25_pm10_ratio","pollution_load","city","lat","lon"})
        self.assertNotIn("aqi",AQI)
    def test_engineering(self):
        raw=sample_data(hours=12);d=prepare(raw)
        self.assertEqual(len(d),120)
        self.assertTrue(np.isfinite(d[PM25+AQI]).all().all())
        self.assertTrue(np.allclose(d["pm_total"],d.pm2_5+d.pm10))
        self.assertTrue(np.allclose(d["day_of_week_sin"]**2+d["day_of_week_cos"]**2,1))
    def test_clean_split(self):
        raw=sample_data(hours=20); raw=pd.concat([raw,raw.iloc[:1]])
        d=prepare(raw); a,b,c=split_time(d)
        self.assertEqual(len(d),200)
        self.assertLess(a.timestamp_slot_utc.max(),b.timestamp_slot_utc.min())
        self.assertLess(b.timestamp_slot_utc.max(),c.timestamp_slot_utc.min())
    def test_weighted_training(self):
        init=initialize(3,"aqi_group");x=np.eye(3);y=np.array([0,1,2])
        w=train_local(init,x,y,"aqi_group",np.array([1,1,8]))
        no=train_local(init,x,y,"aqi_group",np.ones(3))
        self.assertFalse(np.allclose(w[0],no[0]))
        self.assertTrue(np.isfinite(evaluate(w,x,y,"aqi_group",0,1)["log_loss"]))
    def test_live_feature_builder(self):
        from datetime import datetime,timezone
        weather={"weather":[{"main":"Clear","description":"clear"}],"main":{"temp":25,"feels_like":26,"temp_min":23,"temp_max":27,"pressure":1010,"humidity":50},"wind":{"speed":3,"deg":45},"clouds":{"all":10},"visibility":10000}
        air={"list":[{"main":{"aqi":2},"components":dict(co=120,no=1,no2=12,o3=40,so2=2,pm2_5=10,pm10=20,nh3=1)}]}
        row=build_feature_row("Fes",weather,air,34,-5,datetime.now(timezone.utc))
        d=engineer(pd.DataFrame([row]));self.assertTrue(np.isfinite(d[PM25+AQI]).all().all())
        with self.assertRaises(ValueError):build_feature_row("Fes",weather,{},34,-5,datetime.now(timezone.utc))
    def test_demo_model_predictions(self):
        row=weather_service.fetch_city("Fes")
        p,source=model_hub.predict_pm25(row);a,source2=model_hub.predict_aqi(row)
        self.assertTrue(np.isfinite(p));self.assertIn(a,[1,2,3]);self.assertEqual(source,source2);self.assertEqual(source,"synthetic_demo")

class HistoricalTests(unittest.TestCase):
    def test_original_aggregate(self):
        with tempfile.TemporaryDirectory() as d:
            agg,raw=load_history(Path(d)/"absent.csv",AGGREGATE)
        self.assertIsNone(raw)
        whole=summarise(agg)
        self.assertEqual((whole["observations"],whole["cities"],whole["days"]),(6020,10,28))
        self.assertEqual(whole["aqi"],[239,4198,1579,4,0])
        self.assertAlmostEqual(whole["pm25"],10.1731611296,places=7)
        self.assertEqual(str(agg.day.min()),"2026-05-24")
        self.assertEqual(str(agg.day.max()),"2026-06-21")
        f=filter_history(agg,"Fes","2026-06-01","2026-06-02")
        self.assertTrue(len(f)>0)
        self.assertTrue((f.city=="Fes").all())
        self.assertTrue(f.day.between("2026-06-01","2026-06-02").all())

    def test_local_csv_readonly_and_weighting(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"authorized.csv"
            fixture=sample_data(hours=12)
            fixture.to_csv(path,index=False)
            before=path.read_bytes()
            agg,raw=load_history(path,AGGREGATE)
            self.assertIsNotNone(raw)
            self.assertEqual(summarise(agg)["observations"],120)
            self.assertAlmostEqual(summarise(agg)["pm25"],raw.pm2_5.mean())
            self.assertEqual(path.read_bytes(),before)
            pd.DataFrame({"city":["Fes"]}).to_csv(path,index=False)
            with self.assertRaises(ValueError): load_history(path,AGGREGATE)

class AppTests(unittest.TestCase):
    def post(self,c,url,**form):
        with c.session_transaction() as s: form["csrf_token"]=s["csrf_token"]
        return c.post(url,data=form,follow_redirects=True)
    def account(self,email):
        c=app.test_client();c.get("/register")
        self.assertEqual(self.post(c,"/register",full_name="Test User",email=email,password="testing123",confirm_password="testing123").status_code,200)
        self.post(c,"/login",email=email,password="testing123")
        return c
    def test_historical_page(self):
        c=self.account("history@example.invalid")
        self.assertEqual(app.test_client().get("/historical").status_code,302)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"data.csv"
            with patch("air_quality_web_app.app.HISTORICAL_CSV",path):
                r=c.get("/historical")
                self.assertEqual(r.status_code,200)
                self.assertIn("6,020 observations",r.text)
                self.assertIn("Original study aggregates",r.text)
                self.assertNotIn("OFFLINE DEMO",r.text)
                self.assertEqual(c.get("/historical?city=NotARealCity").status_code,400)
                self.assertEqual(c.get("/historical?start=bad").status_code,400)
                self.assertEqual(c.get("/historical?start=2026-06-04&end=2026-06-01").status_code,400)
                self.assertEqual(c.get("/historical?city=Fes&start=2026-06-01&end=2026-06-02").status_code,200)
                sample_data(hours=12).to_csv(path,index=False)
                local=c.get("/historical")
                self.assertEqual(local.status_code,200)
                self.assertIn("120 observations",local.text)
                self.assertIn("Detailed historical observations",local.text)
                self.assertEqual(c.get("/api/latest").json,[])
            c2=c.get("/dashboard")
            self.assertIn("OFFLINE DEMO",c2.text)

    def test_routes_auth_and_isolation(self):
        c=self.account("one@example.invalid");d=self.account("two@example.invalid")
        self.assertEqual(c.post("/collect",data={"city":"all"}).status_code,400)
        self.assertEqual(self.post(c,"/collect",city="all").status_code,200)
        rows=c.get("/api/latest").json
        self.assertEqual(len(rows),10); self.assertTrue(all(r["predicted_pm25"] is not None and r["predicted_aqi"] is not None for r in rows))
        self.assertEqual(d.get("/api/latest").json,[])
        self.assertNotIn("Fes",d.get("/export/history.csv").text)
        for page in ["/dashboard","/live-data","/predictions","/statistics","/settings","/about","/export/history.csv"]:
            self.assertEqual(c.get(page).status_code,200,page)
        self.assertEqual(self.post(c,"/predictions",city="Fes").status_code,200)
        self.assertIn("synthetic_demo",c.get("/export/history.csv").text)
        self.post(c,"/logout")
        self.assertEqual(c.get("/api/latest").status_code,302)

if __name__=="__main__": unittest.main()
