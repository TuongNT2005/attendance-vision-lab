import numpy as np
from fastapi.testclient import TestClient
from app.main import create_app

class Engine:
    version='batch-test'
    def extract(self,raw):return (np.array([-1,0] if raw==b'other' else [1,0],np.float32),{})

def test_batch_enrollment_api(tmp_path,monkeypatch):
    monkeypatch.setenv('ATTENDANCE_TOKEN','key')
    with TestClient(create_app(tmp_path/'db',Engine())) as c:
        response=c.post('/api/enroll/batch',headers={'X-API-Key':'key'},data={'person_id':'demo','name':'Demo','consent':'true'},files=[('files',('a.jpg',b'a')),('files',('b.jpg',b'b'))])
        assert response.status_code==200 and response.json()['sample_count']==2
        assert c.get('/api/people',headers={'X-API-Key':'key'}).json()[0]['sample_count']==2

def test_batch_inconsistent_images_no_write(tmp_path,monkeypatch):
    monkeypatch.setenv('ATTENDANCE_TOKEN','key')
    with TestClient(create_app(tmp_path/'db',Engine())) as c:
        response=c.post('/api/enroll/batch',headers={'X-API-Key':'key'},data={'person_id':'demo','name':'Demo','consent':'true'},files=[('files',('a.jpg',b'a')),('files',('b.jpg',b'other'))])
        assert response.status_code==422 and c.get('/api/people',headers={'X-API-Key':'key'}).json()==[]

def test_batch_upload_limit(tmp_path,monkeypatch):
    monkeypatch.setenv('ATTENDANCE_TOKEN','key')
    with TestClient(create_app(tmp_path/'db',Engine())) as c:
        response=c.post('/api/enroll/batch',headers={'X-API-Key':'key'},data={'person_id':'demo','name':'Demo','consent':'true'},files=[('files',(str(i)+'.jpg',b'a')) for i in range(6)])
        assert response.status_code==422
