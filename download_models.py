"""Download official OpenCV Zoo weights at a fixed revision; no private images."""
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

REV='48b10fa505aeb51fbd127fc60a5c660040e823b7'
MODELS=[('face_detection_yunet','face_detection_yunet_2023mar.onnx'),('face_recognition_sface','face_recognition_sface_2021dec.onnx')]
HASHES={'face_detection_yunet_2023mar.onnx':'8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4','face_recognition_sface_2021dec.onnx':'0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79'}
def main():
    base=Path('models');base.mkdir(exist_ok=True);manifest={}
    for folder,name in MODELS:
        url=f'https://media.githubusercontent.com/media/opencv/opencv_zoo/{REV}/models/{folder}/{name}'
        dest=base/name
        if not dest.exists():
            with urlopen(url,timeout=120) as response:raw=response.read()
            if sha256(raw).hexdigest()!=HASHES[name]:raise RuntimeError('Model checksum mismatch')
            temp=dest.with_suffix('.partial');temp.write_bytes(raw);temp.replace(dest)
        if sha256(dest.read_bytes()).hexdigest()!=HASHES[name]:raise RuntimeError('Cached model checksum mismatch; remove the model file and download again')
        with urlopen(f'https://raw.githubusercontent.com/opencv/opencv_zoo/{REV}/models/{folder}/LICENSE',timeout=30) as response:
            (base/(folder+'-LICENSE')).write_bytes(response.read())
        manifest[name]={'source':url,'revision':REV,'sha256':sha256(dest.read_bytes()).hexdigest(),'bytes':dest.stat().st_size}
        print(name,manifest[name]['sha256'])
    (base/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
if __name__=='__main__':main()
