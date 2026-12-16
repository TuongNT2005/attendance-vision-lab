import csv
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import re
import secrets
from threading import Lock
from fastapi import FastAPI, Depends, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from .storage import Store
from .verification import VerificationGate
from .vision import FaceEngine, FaceError, choose_match

def csv_safe(value):
    s=str(value)
    return "'"+s if s.lstrip().startswith(('=','+','-','@')) else s

def create_app(db_path=None,engine=None):
    app=FastAPI(title='Attendance Vision Lab',version='2.0.0')
    store=Store(db_path or os.getenv('ATTENDANCE_DB','data/attendance.db'))
    gate=VerificationGate();engine_lock=Lock();app.state.engine=engine;app.state.store=store
    def authorize(x_api_key:str=Header(default='')):
        expected=os.getenv('ATTENDANCE_TOKEN','')
        if not expected:raise HTTPException(503,'Set ATTENDANCE_TOKEN before using attendance APIs')
        if not secrets.compare_digest(expected,x_api_key):raise HTTPException(401,'Invalid API key')
    def get_engine():
        with engine_lock:
            if app.state.engine is None:
                try:app.state.engine=FaceEngine(os.getenv('MODEL_DIR','models'))
                except Exception as exc:raise HTTPException(503,'Models unavailable; run python download_models.py') from exc
        return app.state.engine
    async def image_bytes(file):
        raw=await file.read(5*1024*1024+1)
        if len(raw)>5*1024*1024:raise HTTPException(413,'Maximum image size is 5 MiB')
        return raw
    @app.get('/')
    def index():return FileResponse(Path(__file__).parent/'static'/'index.html')
    @app.get('/health')
    def health():return {'status':'ok','models_loaded':app.state.engine is not None,'token_configured':bool(os.getenv('ATTENDANCE_TOKEN'))}
    @app.get('/api/people',dependencies=[Depends(authorize)])
    def people():return store.people()
    @app.post('/api/enroll/batch',dependencies=[Depends(authorize)])
    async def enroll_batch(person_id:str=Form(...),name:str=Form(...),consent:bool=Form(False),files:list[UploadFile]=File(...)):
        if not consent:raise HTTPException(422,'Explicit consent is required')
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',person_id) or not 1<=len(name.strip())<=100:raise HTTPException(422,'Invalid person ID or name')
        if not 1<=len(files)<=5:raise HTTPException(422,'Use between 1 and 5 images')
        model=get_engine();features=[];qualities=[]
        try:
            for file in files:
                feature,quality=model.extract(await image_bytes(file));features.append(feature);qualities.append(quality)
            store.enroll_many(person_id,name.strip(),features,model.version)
        except FaceError as exc:raise HTTPException(422,str(exc)) from exc
        return {'person_id':person_id,'sample_count':len(features),'qualities':qualities,'model_version':model.version}
    @app.post('/api/enroll',dependencies=[Depends(authorize)])
    async def enroll(person_id:str=Form(...),name:str=Form(...),consent:bool=Form(False),file:UploadFile=File(...)):
        if not consent:raise HTTPException(422,'Explicit consent is required to store face embeddings')
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',person_id) or not 1<=len(name.strip())<=100:raise HTTPException(422,'Invalid person ID or name')
        raw=await image_bytes(file);model=get_engine()
        try:feature,quality=model.extract(raw)
        except FaceError as exc:raise HTTPException(422,str(exc)) from exc
        store.enroll(person_id,name.strip(),feature,model.version)
        return {'person_id':person_id,'quality':quality,'model_version':model.version}
    @app.delete('/api/people/{person_id}',dependencies=[Depends(authorize)])
    def delete(person_id:str):
        if not store.delete(person_id):raise HTTPException(404,'Person not found')
        return {'deleted':True,'attendance_deleted':True}
    @app.post('/api/check-in',dependencies=[Depends(authorize)])
    async def check_in(session_id:str=Form(...),file:UploadFile=File(...)):
        if not re.fullmatch(r'[A-Za-z0-9_-]{8,80}',session_id):raise HTTPException(422,'Invalid session ID')
        raw=await image_bytes(file);model=get_engine()
        try:feature,quality=model.extract(raw)
        except FaceError as exc:
            gate.observe(session_id,None,'')
            raise HTTPException(422,str(exc)) from exc
        person,score=choose_match(feature,store.candidates(model.version),threshold=float(os.getenv('MATCH_THRESHOLD','.5')),margin=float(os.getenv('MATCH_MARGIN','.05')))
        verified,count=gate.observe(session_id,person,sha256(raw).hexdigest())
        if not person:return {'status':'unknown','score':round(score,4),'frames':0}
        if not verified:return {'status':'pending','frames':count,'required_frames':gate.required,'score':round(score,4)}
        try:created=store.record(person,score)
        except Exception as exc:raise HTTPException(409,'Enrollment changed during verification; retry') from exc
        return {'status':'checked_in' if created else 'already_checked_in','person_id':person,'score':round(score,4),'frames':count,'quality':quality}
    @app.get('/api/attendance',dependencies=[Depends(authorize)])
    def attendance():return store.attendance()
    @app.get('/api/attendance.csv',dependencies=[Depends(authorize)])
    def export():
        buf=StringIO(newline='');writer=csv.writer(buf);writer.writerow(['person_id','name','day','checked_at','score'])
        for row in store.attendance():writer.writerow([csv_safe(row[k]) for k in ('person_id','name','day','checked_at','score')])
        return Response('\ufeff'+buf.getvalue(),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="attendance.csv"'})
    return app

app=create_app()
