import torch,numpy as np,cv2,sys
torch.set_num_threads(4)
im=cv2.imread('src.png');R=dict(np.load('masks.npz'));H,W=im.shape[:2]
k=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
seam=np.zeros((H,W),np.uint8)
cv2.fillPoly(seam,[np.array([[290,495],[425,520],[437,530],[455,545],[463,565],[466,585],[462,605],[452,625],[437,645],[290,650]])],1)
fore=(R['jacket']|R['hand'])&(seam>0);fore|=R['hand']|R['glass']
m=torch.jit.load('mdl/lama.pt',map_location='cpu').eval()
def lama(img,ms,dil=11,b=None):
    ms=cv2.dilate(ms.astype(np.uint8),k(dil))
    x0,y0,x1,y1=b or (240,200,1010,1064)
    c=img[y0:y1,x0:x1,::-1];q=ms[y0:y1,x0:x1];h,w=q.shape;ph,pw=(-h)%8,(-w)%8
    c=np.pad(c,((0,ph),(0,pw),(0,0)),'symmetric');q=np.pad(q,((0,ph),(0,pw)),'symmetric')
    with torch.no_grad(): r=m(torch.from_numpy(c.copy()).permute(2,0,1)[None].float()/255,torch.from_numpy(q)[None,None].float())
    r=(r[0].permute(1,2,0).numpy()[:h,:w,::-1]*255).clip(0,255)
    a=cv2.GaussianBlur(q[:h,:w].astype(np.float32),(0,0),1.2)[...,None];a=np.maximum(a,q[:h,:w,None])
    o=img.copy();o[y0:y1,x0:x1]=(img[y0:y1,x0:x1]*(1-a)+r*a).astype(np.uint8);return o
if __name__=='__main__':
    hair=(R['man'])&~fore
    ms=cv2.dilate((fore).astype(np.uint8),k(9))|cv2.dilate(R['bottle'].astype(np.uint8),k(11))
    ms[980:1000,690:800]|=1
    # keep body pixels right next to the arm
    P=lama(im,ms,1);cv2.imwrite('plate.png',P)
    BG=lama(P,R['man']&(np.arange(H)[:,None]<1100),11);cv2.imwrite('bg.png',BG)
    cv2.imwrite('z3.png',np.hstack([P[200:1060,240:1010],BG[200:1060,240:1010]]))
    cv2.imwrite('z4.png',cv2.resize(P[500:820,430:720],None,fx=3.5,fy=3.5,interpolation=cv2.INTER_CUBIC))
    np.savez_compressed('fore.npz',f=fore)
