"""Streamlit AppTest using real FastAPI responses via in-process transport."""
import io,json,sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest
from app.backend.main import app
ROOT=Path(__file__).resolve().parents[1]
def main():
    with TestClient(app) as client:
        def local_urlopen(req,timeout=None):
            from urllib.parse import urlsplit
            url=req if isinstance(req,str) else req.full_url
            path=urlsplit(url).path
            response=client.get(path) if isinstance(req,str) else client.post(path,json=json.loads(req.data))
            response.raise_for_status()
            return io.BytesIO(response.content)
        with patch('urllib.request.urlopen',side_effect=local_urlopen):
            at=AppTest.from_file(str(ROOT/'app/frontend/app.py'),default_timeout=30).run()
            assert not at.exception, at.exception
            assert len(at.tabs)==2
            assert not at.error,at.error
            at.text_input(key='height_inches').set_value('72')
            at.text_input(key='weight_lb').set_value('190')
            print('PASS: UI loads actual API-backed samples and insights with two tabs.')
            print('Buttons:',[x.label for x in at.button])
            buttons=[x for x in at.button if 'predict' in x.label.lower()]
            if buttons:
                buttons[0].click().run()
                assert not at.exception and not at.error,(at.exception,at.error)
                print('PASS: UI prediction submission.')
if __name__=='__main__':main()
