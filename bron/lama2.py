from lama import *
P=cv2.imread('plate.png')
hull=(R['man']|fore).astype(np.uint8);hull[1000:]=0
hull=cv2.dilate(cv2.morphologyEx(hull,cv2.MORPH_CLOSE,k(41)),k(25))
BG=lama(P,hull,1)
arm=np.zeros((H,W),np.uint8)
cv2.fillPoly(arm,[np.array([[645,556],[641,614],[638,671],[634,705],[630,738],[634,752],[641,772],[644,792],[690,792],[690,556]])],1)
a=cv2.GaussianBlur(arm.astype(np.float32),(0,0),.9)[...,None]
N=(P*(1-a)+BG*a).astype(np.uint8);cv2.imwrite('noarm.png',N);cv2.imwrite('bg.png',BG)
cv2.imwrite('z3.png',np.hstack([N[200:1060,240:1010],BG[200:1060,240:1010]]))
