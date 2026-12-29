import onnxruntime as ort,numpy as np,cv2
im=cv2.imread('src.png');H,W=im.shape[:2]
e=ort.InferenceSession('mdl/encoder.onnx');d=ort.InferenceSession('mdl/decoder.onnx')
print([(i.name,i.shape) for i in e.get_inputs()])
TS=684;TL=1024 # rembg sizes
sc=min(TL/W,TS/H)
M=np.array([[sc,0,0],[0,sc,0]],np.float32)
def enc(x0,y0,x1,y1):
    s=min(TL/(x1-x0),TS/(y1-y0));A=np.float32([[s,0,-x0*s],[0,s,-y0*s]])
    x=cv2.warpAffine(im[...,::-1],A,(TL,TS),flags=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC).astype(np.float32)
    return e.run(None,{e.get_inputs()[0].name:x})[0],A
def dec(E,P,L):
    emb,A=E;p=np.float32([[A[0,0]*x+A[0,2],A[1,1]*y+A[1,2]] for x,y in P]+[[0,0]]);l=np.float32(L+[-1])
    r=d.run(None,dict(image_embeddings=emb,point_coords=p[None],point_labels=l[None],mask_input=np.zeros((1,1,256,256),np.float32),has_mask_input=np.zeros(1,np.float32),orig_im_size=np.float32([TS,TL])))
    m=r[0][0,0];iA=cv2.invertAffineTransform(A)
    return cv2.warpAffine(m,iA,(W,H),flags=cv2.INTER_LINEAR,borderValue=-20)>0
def box(E,b,P=[],L=[]): return dec(E,[(b[0],b[1]),(b[2],b[3])]+P,[2,3]+L)
A_=enc(250,360,700,700);B_=enc(560,400,960,1000);C_=enc(280,230,860,1020)
R={}
R['glass']=box(A_,(303,383,464,627),[(383,470),(350,408),(385,605),(383,560)],[1,1,1,1])
R['hand']=box(A_,(301,505,420,602),[(325,540),(340,580),(405,545)],[1,1,1])
R['bottle']=box(B_,(664,422,835,985),[(748,440),(750,520),(750,800)],[1,1,1])
R['cap']=box(B_,(702,422,792,460),[(748,442)],[1])
R['man']=box(C_,(303,250,667,985),[(560,330),(500,650),(600,630),(590,850)],[1,1,1,1])
R['jacket']=box(C_,(370,498,668,808),[(440,600),(490,650),(640,650)],[1,1,1])
np.savez_compressed('masks.npz',**R)
o=[]
for k,m in R.items():
    v=im.copy();v[~m]=v[~m]//4;print(k,m.sum());o.append(cv2.resize(v[230:1000,280:860],None,fx=.8,fy=.8))
cv2.imwrite('masks.png',np.vstack([np.hstack(o[:3]),np.hstack(o[3:])]))
