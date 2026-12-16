from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
from app.vision import landmark_pose,enrollment_template,FaceError
from app.storage import Store
from evaluate import summarize

def face(eyes=((100,100),(200,100)),nose=(150,150)):
    return np.array([50,50,200,250,*eyes[0],*eyes[1],*nose,120,200,180,200,.99])
def test_frontal_pose():assert landmark_pose(face())['roll_degrees']==0
def test_tilted_pose_rejected():
    with pytest.raises(FaceError):landmark_pose(face(eyes=((100,100),(200,160))))
def test_offcenter_nose_rejected():
    with pytest.raises(FaceError):landmark_pose(face(nose=(195,150)))
def test_multisample_template():
    vector=enrollment_template([[1,0],[.99,.1]]);assert np.linalg.norm(vector)==pytest.approx(1) and vector[0]>.99
def test_different_identity_samples_rejected():
    with pytest.raises(FaceError):enrollment_template([[1,0],[-1,0]])
def test_too_many_samples_rejected():
    with pytest.raises(FaceError):enrollment_template([[1,0]]*6)
def test_samples_replace_and_cascade(tmp_path):
    s=Store(tmp_path/'samples.db');s.enroll_many('a','A',[[1,0],[.99,.01]],'v1');assert s.people()[0]['sample_count']==2
    s.enroll('a','A',[1,0],'v2');assert s.people()[0]['sample_count']==1
    s.delete('a')
    with s.connect() as db:assert db.execute('SELECT COUNT(*) FROM face_samples').fetchone()[0]==0
def test_inconsistent_update_preserves_previous_template(tmp_path):
    s=Store(tmp_path/'samples.db');s.enroll('a','A',[1,0],'v1')
    with pytest.raises(FaceError):s.enroll_many('a','A',[[1,0],[-1,0]],'v2')
    assert s.people()[0]['model_version']=='v1'
def test_concurrent_checkin_is_unique(tmp_path):
    s=Store(tmp_path/'concurrent.db');s.enroll('a','A',[1,0],'v1')
    with ThreadPoolExecutor(max_workers=8) as pool:results=list(pool.map(lambda _:s.record('a',.9),range(24)))
    assert sum(results)==1 and len(s.attendance())==1
def test_evaluation_distinguishes_wrong_identity_and_rejection():
    candidates=[('a',np.array([1,0])),('b',np.array([0,1]))]
    rows=[{'expected':'a','vector':np.array([0,1]),'candidates':candidates,'latency_ms':1},{'expected':'a','vector':None,'candidates':candidates,'latency_ms':2},{'expected':None,'vector':np.array([1,0]),'candidates':candidates,'latency_ms':3}]
    result=summarize(rows,.5);assert result['known_wrong_identity_rate']==.5 and result['known_false_reject_rate']==.5 and result['unknown_false_accept_rate']==1
