"""In-process API contract checks with actual saved models."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from app.backend.main import app
def main():
    b={'height_inches':72,'weight_lb':190}
    with TestClient(app) as c:
        assert c.get('/health').json()['models_loaded']
        assert c.get('/insights').status_code==200
        assert c.get('/samples').status_code==200
        response=c.post('/predict',json=b)
        assert response.status_code==200 and response.json()['model_used']=='ridge_conventional'
        tr=dict(peak_speed=11,a_p95=5.5,t_to_90pct_peak=2.7)
        for payload in [dict(b,tracking=tr),dict(b,**tr),dict(b,tracking=tr,**tr)]:
            response=c.post('/predict',json=payload)
            assert response.status_code==200 and response.json()['model_used']=='ridge_tracking',response.text
        for payload in [dict(b,unknown=1),dict(b,tracking={'unknown':1}),dict(b,tracking=tr,peak_speed=10)]:
            response=c.post('/predict',json=payload)
            assert response.status_code==422,response.text
            print(response.json())
        print('PASS: health, insights, samples, conventional and tracking prediction, unknown fields and conflict.')
if __name__=='__main__':main()
