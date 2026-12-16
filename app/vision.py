from hashlib import sha256
from pathlib import Path
from threading import Lock
import cv2
import numpy as np

class FaceError(ValueError): pass

def landmark_pose(face):
    points=np.asarray(face[4:14],dtype=float).reshape(5,2)
    eyes=points[:2][np.argsort(points[:2,0])]
    delta=eyes[1]-eyes[0];distance=float(np.linalg.norm(delta))
    if distance<1:raise FaceError('Invalid eye landmarks')
    roll=abs(float(np.degrees(np.arctan2(delta[1],delta[0]))))
    # A 2-D symmetry proxy, deliberately not advertised as 3-D yaw estimation.
    horizontal=np.array([delta[0],delta[1]])/distance
    nose_offset=abs(float(np.dot(points[2]-eyes.mean(axis=0),horizontal)))/distance
    if roll>20:raise FaceError('Head roll exceeds 20 degrees; keep your head upright')
    if nose_offset>.35:raise FaceError('Face is too far from frontal; look toward the camera')
    return {'roll_degrees':round(roll,2),'nose_symmetry_offset':round(nose_offset,3)}

def enrollment_template(features,min_similarity=.5):
    if not 1<=len(features)<=5:raise FaceError('Use between 1 and 5 enrollment images')
    matrix=np.vstack([unit(f) for f in features])
    if len(matrix)>1:
        scores=matrix@matrix.T
        minimum=float(scores[np.triu_indices(len(matrix),1)].min())
        if minimum<min_similarity:raise FaceError('Enrollment images are inconsistent; use the same person')
    return unit(matrix.mean(axis=0))

def unit(vector):
    vector=np.asarray(vector,dtype=np.float32).reshape(-1)
    norm=np.linalg.norm(vector)
    if not np.isfinite(vector).all() or norm<1e-8: raise FaceError('Invalid face embedding')
    return vector/norm

def choose_match(query, candidates, threshold=.5, margin=.05):
    scores=sorted([(person,float(np.dot(unit(query),unit(vector)))) for person,vector in candidates],key=lambda x:x[1],reverse=True)
    if not scores:return None,0.
    person,score=scores[0]
    if score<threshold or (len(scores)>1 and score-scores[1][1]<margin):return None,score
    return person,score

class FaceEngine:
    def __init__(self, model_dir='models'):
        base=Path(model_dir)
        detector=base/'face_detection_yunet_2023mar.onnx'
        recognizer=base/'face_recognition_sface_2021dec.onnx'
        if not detector.exists() or not recognizer.exists():raise FileNotFoundError('Run python download_models.py first')
        self.version='sface-2021dec:'+sha256(recognizer.read_bytes()).hexdigest()
        self.detector=cv2.FaceDetectorYN.create(str(detector),'',(320,320),.9,.3,5000)
        self.recognizer=cv2.FaceRecognizerSF.create(str(recognizer),'')
        self.lock=Lock()

    def extract(self, raw):
        image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if image is None:raise FaceError('Cannot decode image; upload JPEG or PNG')
        h,w=image.shape[:2]
        if h*w>12_000_000:raise FaceError('Image exceeds 12 megapixels')
        if max(h,w)>1280:
            image=cv2.resize(image,(round(w*1280/max(h,w)),round(h*1280/max(h,w))))
            h,w=image.shape[:2]
        with self.lock:
            self.detector.setInputSize((w,h))
            _,faces=self.detector.detect(image)
            if faces is None or len(faces)!=1:raise FaceError('Exactly one visible face is required')
            face=faces[0]
            pose=landmark_pose(face)
            x,y,fw,fh=face[:4]
            if min(fw,fh)<70:raise FaceError('Face is too small; move closer')
            crop=image[max(0,int(y)):min(h,int(y+fh)),max(0,int(x)):min(w,int(x+fw))]
            if not crop.size:raise FaceError('Face crop is empty')
            gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
            brightness=float(gray.mean());sharpness=float(cv2.Laplacian(gray,cv2.CV_64F).var())
            if not 35<=brightness<=225:raise FaceError('Face lighting is outside the accepted range')
            if sharpness<45:raise FaceError('Face is too blurry')
            aligned=self.recognizer.alignCrop(image,face)
            feature=unit(self.recognizer.feature(aligned))
        return feature,{'brightness':round(brightness,1),'sharpness':round(sharpness,1),'face_size':round(float(min(fw,fh)),1),**pose}
