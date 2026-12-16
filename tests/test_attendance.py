from datetime import datetime, timezone
import numpy as np
import pytest
from fastapi.testclient import TestClient
from app.vision import unit, choose_match, FaceError
from app.storage import Store
from app.verification import VerificationGate
from app.main import create_app,csv_safe

def test_normalize():assert np.linalg.norm(unit([3,4]))==pytest.approx(1)
def test_invalid_vector():
    with pytest.raises(FaceError):unit([0,0])
def test_nonfinite_vector():
    with pytest.raises(FaceError):unit([float('nan'),1])
def test_known_match():assert choose_match([1,0],[('a',[1,0]),('b',[0,1])])[0]=='a'
def test_unknown_match():assert choose_match([-1,0],[('a',[1,0])])[0] is None
def test_ambiguous_match():assert choose_match([1,0],[('a',[1,0]),('b',[.99,.01])])[0] is None
def test_distinct_frames():
    g=VerificationGate();assert g.observe('s','a','1')==(False,1);assert g.observe('s','a','2')==(False,2);assert g.observe('s','a','3')==(True,3)
def test_replay_not_counted():
    g=VerificationGate();g.observe('s','a','same');assert g.observe('s','a','same')==(False,1)
def test_unknown_resets_streak():
    g=VerificationGate();g.observe('s','a','1');g.observe('s',None,'2');assert g.observe('s','a','3')==(False,1)
def test_session_expiry():
    g=VerificationGate(ttl=2);g.observe('s','a','1',now=0);assert g.observe('s','a','2',now=3)==(False,1)
def test_session_limit():
    g=VerificationGate(max_sessions=2)
    for s in ['a','b','c']:g.observe(s,'p','1')
    assert len(g.sessions)==2
def test_model_version_isolation(tmp_path):
    s=Store(tmp_path/'db');s.enroll('a','A',[1,0],'v1');assert len(s.candidates('v1'))==1 and s.candidates('v2')==[]
def test_idempotent_and_local_date(tmp_path):
    s=Store(tmp_path/'db');s.enroll('a','A',[1,0],'v1');now=datetime(2026,12,16,18,tzinfo=timezone.utc)
    assert s.record('a',.9,now) and not s.record('a',.9,now);assert s.attendance()[0]['day']=='2026-12-17'
def test_delete_cascades(tmp_path):
    s=Store(tmp_path/'db');s.enroll('a','A',[1,0],'v1');s.record('a',.9);assert s.delete('a');assert s.attendance()==[]
def test_csv_formula_escape():assert csv_safe('=HYPERLINK("x")').startswith("'") and csv_safe('normal')=='normal'

class FakeEngine:
    version='synthetic-test-v1'
    def extract(self,raw):
        if raw==b'invalid':raise FaceError('bad image')
        return np.array([1,0],dtype=np.float32),{'test':True}

@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setenv('ATTENDANCE_TOKEN','test-token')
    with TestClient(create_app(tmp_path/'api.db',FakeEngine())) as c:yield c

H={'X-API-Key':'test-token'}
def enroll(c,consent='true'):return c.post('/api/enroll',headers=H,data={'person_id':'demo','name':'Demo','consent':consent},files={'file':('face.jpg',b'frame0')})
def test_api_auth(client):assert client.get('/api/people').status_code==401
def test_consent_required(client):assert enroll(client,'false').status_code==422
def test_checkin_integration(client):
    assert enroll(client).status_code==200
    statuses=[]
    for i in range(3):statuses.append(client.post('/api/check-in',headers=H,data={'session_id':'session-123'},files={'file':('f.jpg',f'frame{i}'.encode())}).json()['status'])
    assert statuses==['pending','pending','checked_in'];assert len(client.get('/api/attendance',headers=H).json())==1
    assert client.get('/api/attendance.csv',headers=H).status_code==200
def test_no_enrollment_unknown(client):assert client.post('/api/check-in',headers=H,data={'session_id':'session-123'},files={'file':('x.jpg',b'x')}).json()['status']=='unknown'
def test_bad_image_returns_422(client):assert client.post('/api/check-in',headers=H,data={'session_id':'session-123'},files={'file':('x.jpg',b'invalid')}).status_code==422
