import cv2
import numpy as np
import face_recognition 
import os
from fer import FER

path = 'face_imgs'
imgs=[]
names=[]
myList=os.listdir(path)


for clss in myList:
    curr=cv2.imread(f'{path}/{clss}')
    imgs.append(curr)
    names.append(os.path.splitext(clss)[0])


def findEncodings(imgs):
    encodings=[]
    for img in imgs:
        img= cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode=face_recognition.face_encodings(img)[0]
        encodings.append(encode)
    return encodings

encodedListKnown=findEncodings(imgs)



cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
if not cap.isOpened():
        print("Camera failed to open. Make sure terminal/VS Code has camera permission.")
        exit()



while True:
    success, img = cap.read()
    if not success or img is None:
        print("Failed to read frame from camera")
        break
    imgWeb=cv2.resize(img, (0,0), None, 0.25, 0.25)
    imgWeb= cv2.cvtColor(imgWeb, cv2.COLOR_BGR2RGB)
    currFaces=face_recognition.face_locations(imgWeb)
    currEncoding=face_recognition.face_encodings(imgWeb, currFaces)
    for en, loc in zip(currEncoding, currFaces):
        matches = face_recognition.compare_faces(encodedListKnown, en)
        faceDist=face_recognition.face_distance(encodedListKnown, en)
        matchIndex=np.argmin(faceDist)
        if matches[matchIndex] and faceDist[matchIndex]<0.5:
            name=names[matchIndex].upper()
        else:
            name="UNKNOWN"
        confidence=(1-faceDist[matchIndex])*100
        label=f'{name}, ({confidence:.1f}%)'
        y1,x2,y2,x1=loc
        y1,x2,y2,x1=y1*4,x2*4,y2*4,x1*4
        cv2.rectangle(img,(x1,y1),(x2,y2), (0,255,0),2)
        cv2.rectangle(img, (x1,y2-35), (x2,y2), (0,255,0), cv2.FILLED)
        cv2.putText(img,label,  (x1+6, y2-6), cv2.FONT_HERSHEY_COMPLEX, 1, (255,255,255), 2)
    cv2.imshow('WebCam', img)
    cv2.waitKey(1)
cap.release()
cv2.destroyAllWindows()
