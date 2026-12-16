"""Real-model smoke test using one public-domain NASA image, not a benchmark."""
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
import json
import os
import cv2
import numpy as np
from fastapi.testclient import TestClient
from app.vision import FaceEngine
from app.main import create_app

SOURCE='https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/astronaut.png'

def main():
    engine=FaceEngine('models')
    previous=os.environ.get('ATTENDANCE_TOKEN')
    os.environ['ATTENDANCE_TOKEN']='temporary-smoke-token'
    try:
        with TemporaryDirectory() as temp:
            with urlopen(SOURCE,timeout=40) as response:raw=response.read()
            feature,quality=engine.extract(raw)
            headers={'X-API-Key':'temporary-smoke-token'}
            with TestClient(create_app(Path(temp)/'smoke.db',engine)) as client:
                enrolled=client.post('/api/enroll',headers=headers,data={'person_id':'nasa-demo','name':'NASA public-domain sample','consent':'true'},files={'file':('sample.png',raw)})
                assert enrolled.status_code==200,enrolled.text
                image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                statuses=[];scores=[]
                for i in range(3):
                    changed=cv2.convertScaleAbs(image,alpha=1,beta=i+1)
                    _,encoded=cv2.imencode('.jpg',changed,[cv2.IMWRITE_JPEG_QUALITY,95-i])
                    response=client.post('/api/check-in',headers=headers,data={'session_id':'smoke-session'},files={'file':('frame.jpg',encoded.tobytes())})
                    assert response.status_code==200,response.text
                    statuses.append(response.json()['status']);scores.append(response.json()['score'])
                assert statuses==['pending','pending','checked_in'],statuses
                blank=cv2.imencode('.png',np.zeros((512,512,3),np.uint8))[1].tobytes()
                rejected=client.post('/api/check-in',headers=headers,data={'session_id':'blank-session'},files={'file':('blank.png',blank)})
                assert rejected.status_code==422
                print(json.dumps({'dimension':len(feature),'quality':quality,'statuses':statuses,'scores':scores,'blank_image_http_status':rejected.status_code,'scope':'One public-domain image and transformed variants; not accuracy or liveness evaluation.'},indent=2))
    finally:
        if previous is None:os.environ.pop('ATTENDANCE_TOKEN',None)
        else:os.environ['ATTENDANCE_TOKEN']=previous

if __name__=='__main__':main()
