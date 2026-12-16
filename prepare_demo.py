"""Prepare a tiny public-domain, same-photo augmentation smoke benchmark."""
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen
import cv2
import numpy as np

PUBLIC={
 'collins':{'direct':'https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/astronaut.png','source':'https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut'},
 'armstrong':{'commons':'Portrait of Neil Armstrong.jpg','source':'https://commons.wikimedia.org/wiki/File:Portrait_of_Neil_Armstrong.jpg'},
 'ride':{'commons':'Sally Ride in 1984.jpg','source':'https://commons.wikimedia.org/wiki/File:Sally_Ride_in_1984.jpg'},
 'aldrin':{'commons':'Saturn Apollo Program (6749737).jpg','source':'https://commons.wikimedia.org/wiki/File:Saturn_Apollo_Program_(6749737).jpg'},
}
def fetch(url):
    request=Request(url,headers={'User-Agent':'AttendanceVisionLab/2.0 (educational demo; https://github.com/TuongNT2005/attendance-vision-lab)'})
    with urlopen(request,timeout=60) as response:return response.read()

def main():
    base=Path('data/public-demo');base.mkdir(parents=True,exist_ok=True)
    manifest={'scope':'Controlled same-photo augmentation experiment: four public-domain NASA portraits, three enrolled identities and one held-out identity. Not a population/field accuracy benchmark; test variations share a source photograph with enrollment.','enrollment':[],'probes':[],'sources':[]}
    for person,info in PUBLIC.items():
        raw_file=base/(person+'-original.bin')
        if not raw_file.exists():
            url=info.get('direct')
            if not url:
                params=urlencode({'action':'query','format':'json','prop':'imageinfo','iiprop':'url','titles':'File:'+info['commons']})
                meta=json.loads(fetch('https://commons.wikimedia.org/w/api.php?'+params))
                page=next(iter(meta['query']['pages'].values()));url=page['imageinfo'][0]['url']
            raw_file.write_bytes(fetch(url))
        raw=raw_file.read_bytes();image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if image is None:raise ValueError('Cannot decode '+person)
        h,w=image.shape[:2]
        if max(h,w)>1100:image=cv2.resize(image,(round(w*1100/max(h,w)),round(h*1100/max(h,w))))
        h,w=image.shape[:2]
        enrollment=[]
        for i,beta in enumerate((0,4,-4)):
            file=person+f'-enroll-{i}.jpg';cv2.imwrite(str(base/file),cv2.convertScaleAbs(image,beta=beta));enrollment.append(file)
        if person!='aldrin':manifest['enrollment'].append({'person_id':person,'images':enrollment})
        transforms=[cv2.convertScaleAbs(image,beta=-10),cv2.convertScaleAbs(image,beta=10),cv2.convertScaleAbs(image,beta=-25),cv2.convertScaleAbs(image,beta=25),cv2.GaussianBlur(image,(3,3),0),cv2.resize(cv2.resize(image,(w//2,h//2)),(w,h)),cv2.warpAffine(image,cv2.getRotationMatrix2D((w/2,h/2),8,1),(w,h)),image]
        for i,changed in enumerate(transforms):
            file=person+f'-probe-{i}.jpg';cv2.imwrite(str(base/file),changed,[cv2.IMWRITE_JPEG_QUALITY,45 if i==7 else 90])
            manifest['probes'].append({'person_id':person if person!='aldrin' else None,'image':file,'split':'calibration' if i<2 else 'test'})
        manifest['sources'].append({'person_id':person,'source':info['source'],'sha256':sha256(raw).hexdigest(),'license':'NASA public-domain source; see source page'})
        print('Prepared',person,flush=True)
    target=base/'manifest.json';target.write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(target)
if __name__=='__main__':main()
