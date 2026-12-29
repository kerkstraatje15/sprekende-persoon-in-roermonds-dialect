import cv2,json,numpy as np,subprocess,sys,wave
from scipy.interpolate import PchipInterpolator as P
from scipy.ndimage import gaussian_filter1d as gf
from PIL import Image,ImageDraw,ImageFont
S=2;FPS=30;src=cv2.imread('src.png');H0,W0=src.shape[:2]
big=cv2.resize(src,None,fx=S,fy=S,interpolation=cv2.INTER_LANCZOS4)
big=cv2.addWeighted(big,1.35,cv2.GaussianBlur(big,(0,0),2),-.35,0)
E=json.load(open('ev.json'));N=int(E['dur']*FPS)
w=wave.open('speech.wav');sr=w.getframerate();a=np.frombuffer(w.readframes(1<<30),'<i2')/32768
OP=dict(zip('aɑɔʌɛəeiɪuyʊoø',[1,1,.8,.9,.75,.45,.5,.3,.42,.28,.28,.42,.55,.5]))
RD=dict(zip('ɔʌuyʊoøʋʃ',[.35,.15,1,1,.6,.9,.9,.5,.4]))
OP.update({c:-.5 for c in 'mbp'});OP.update({c:-.1 for c in 'fvʋ'});OP.update({c:.18 for c in 'sztdnlrɣxkŋɲʃjhɾ'})
fine=1000;op=np.zeros(int(E['dur']*fine)+1);rd=op.copy()
for e in E['ev']:
    lo=lr=0
    for c,s,t in e['ph']:
        if c in OP: lo=OP[c];lr=RD.get(c,0)
        elif c in '_^$' or c in '.,!?' : 
            if t-s>.09: lo=0;lr=0
        elif c==' ': lo*=.8
        op[int(s*fine):int(t*fine)]=lo;rd[int(s*fine):int(t*fine)]=lr
op=gf(op,28);rd=gf(rd,45)
env=gf(np.interp(np.arange(len(op))/fine,np.arange(len(a))/sr,np.abs(a)),60);env/=env.max();sl=gf(env,250)
# head crop
x0,y0,x1,y1=420,235,720,600
ys,xs=np.mgrid[y0*S:y1*S,x0*S:x1*S].astype(np.float32)/S
crop=big[y0*S:y1*S,x0*S:x1*S].astype(np.float32)
sm=lambda t:(lambda t:t*t*(3-2*t))(np.clip(t,0,1))
px=[538,545,550,560,570,580,590,597,603,608,614];py=[461,464,467.5,471,473,474,474,473.2,470.5,467,464.5]
col=xs[0];seam=P(px,py)(np.clip(col,538,614)).astype(np.float32)[None]
prof=(sm((col-537)/20)*sm((615-col)/20))[None].astype(np.float32)
inm=((col>537)&(col<615))[None]
def F(x,y):
    i=lambda A:np.interp(x,col,A[0]).astype(np.float32)
    s,p=i(seam),i(prof)
    lat=sm((x-478)/55)*sm((672-x)/45);v=1-sm((y-522)/42)
    return lat*v*(p*(y>s-12)+(1-p)*sm((y-s)/26))
def rm(im,mx,my,b=cv2.BORDER_REPLICATE): return cv2.remap(im,((mx-x0)*S).astype(np.float32),((my-y0)*S).astype(np.float32),cv2.INTER_CUBIC,borderMode=b)
# mouth cavity
cav=np.zeros_like(crop)
def cavity(d):
    c=np.empty_like(crop);k=np.clip((ys-seam)/max(d,1),0,1)[...,None]
    c[:]=np.array([14,12,38],np.float32)*(1-k)+np.array([32,28,78],np.float32)*k
    t=np.exp(-(((xs-579)/20)**2+((ys-(seam+d*1.02))/(max(d,1)*.42))**2)**2)[...,None]
    return c*(1-t)+np.array([88,84,178],np.float32)*t
eyes=[(P([531,538,546,552,560,567],[393,388,385,386.5,392,396]),P([531,540,550,567],[394,396.8,397.3,396]),531,567),
(P([606,612,619,626,632,636],[399,393.5,392,393,397,402]),P([606,615,622,629,636],[400,403.2,404.3,403,402]),606,636)]
def blink(im,b):
    for u,l,a0,a1 in eyes:
        xx=np.clip(col,a0,a1);U=u(xx)[None];Lo=l(xx)[None];ed=U+(Lo-U)*b
        k=(ys-U)/np.maximum(ed-U,.3)
        lid=rm(im,xs,(U-3.2+2*np.clip(k,0,1)).astype(np.float32))
        lid=cv2.GaussianBlur(lid,(0,0),5)*.93;lid*=(1-.55*np.clip(1-np.abs(ys-ed)/1.1,0,1))[...,None]
        m=np.clip((ys-U+.6)*1.5,0,1)*np.clip((ed-ys+.7)*1.5,0,1)*sm((xs-a0+.5)/2)*sm((a1+.5-xs)/2)
        im=im*(1-m[...,None])+lid*m[...,None]
    return im
blk=[.35,2.9,5.1,7.4,9.9,12.4,14.9]
hw=(1-sm((ys-490)/65))*sm((ys-238)/22)*sm((xs-428)/20)*sm((706-xs)/30)
hw=hw*np.where((xs<462)&(ys>385),sm((xs-440)/22),1)
def head(i):
    t=i/FPS;j=min(int(t*fine),len(op)-1);o=op[j];r=rd[j]
    d=15*o if o>0 else 13*o
    X,Y=xs,ys;sy=Y-d*F(X,Y)
    for _ in range(4): sy=Y-d*F(X,sy)
    low=rm(crop,X,sy);im=crop
    gap=np.clip((Y-seam)*S+.5,0,1)*inm
    lm=np.clip((sy-seam)*S+.5,0,1)
    base=crop*(1-gap[...,None])+cavity(max(d,0))*gap[...,None]
    inside=np.where(inm,lm,1.)
    im=base*(1-inside[...,None])+low*inside[...,None]
    b=max([np.clip(1-abs(t-q)/.1,0,1)*1.3 for q in blk]);
    if b>.05: im=blink(im,min(b,1))
    # rounding, brows and head motion in one warp
    ang=np.radians(1.5*np.sin(t*1.9)*(.4+sl[j])+.9*np.sin(t*4.3+1)*sl[j]);dy=-2.6*env[j]+1.0*np.sin(t*2.3);dx=1.6*np.sin(t*1.3)
    cx,cy=575,515
    rx=(np.cos(ang)*(X-cx)+np.sin(ang)*(Y-cy)+cx-dx);ry=(-np.sin(ang)*(X-cx)+np.cos(ang)*(Y-cy)+cy-dy)
    mx=X+(rx-X)*hw;my=Y+(ry-Y)*hw
    g=np.exp(-((mx-577)/36)**4-((my-470)/22)**4)
    mx=mx+(mx-577)*.24*r*g
    br=np.exp(-((mx-583)/70)**4-((my-352)/16)**2);my=my+2.2*sl[j]*br
    return rm(im,mx,my)
# arm + glass toast
ax0,ay0,ax1,ay1=250,340,560,690
AY,AX=np.mgrid[ay0*S:ay1*S,ax0*S:ax1*S].astype(np.float32)/S
aw=sm((AX-258)/40)*sm((AY-345)/32)*(1-sm((AY-630)/50))*(1-sm((AX-425)/85))
aw=aw*np.where((AX>425)&(AY<510),1-sm((AX-440)/20),1)
def arm(im,t):
    c=im[ay0*S:ay1*S,ax0*S:ax1*S];q=0
    for z in (E['ev'][0]['s']+.2,E['ev'][6]['s']+.45): q+=np.exp(-((t-z)/.32)**2)
    d=2*np.sin(t*2.1)+9*q
    im[ay0*S:ay1*S,ax0*S:ax1*S]=cv2.remap(c,((AX-ax0)*S).astype(np.float32),((AY+d*aw-ay0)*S).astype(np.float32),cv2.INTER_CUBIC)
rng=np.random.default_rng(3);C=[(rng.uniform(0,W0),rng.uniform(0,1050),rng.uniform(25,60),rng.uniform(0,6),rng.uniform(4,8)) for _ in range(34)]
def confetti(im,t):
    for x,y,v,p,z in C:
        yy=(y+v*t)%1060;xx=x+14*np.sin(t*1.4+p)
        if 285<xx<680 and 240<yy<640 or yy<285: continue
        r=cv2.boxPoints(((xx*S,yy*S),(z*2*S,abs(np.sin(t*3+p))*z*S+2),np.degrees(p+t)))
        cv2.fillConvexPoly(im,r.astype(np.int32),(60,int(150+60*np.sin(t*3+p)),245),cv2.LINE_AA)
# camera
OW,OH=1080,1350
s=[e['s'] for e in E['ev']]
K=[(0,1,561,701),(.5,1.0,561,701),(1.3,1.7,535,560),(s[2]-.35,2.0,545,520),(s[4]-.5,2.05,545,520),(s[6]-.6,1.9,520,520),(s[6]+.9,1.5,535,520),(E['dur']-.5,1,561,701),(E['dur'],1,561,701)]
KT=[k[0] for k in K];cam=[P(KT,[k[n] for k in K]) for n in (1,2,3)]
import glob
fp=[f for f in glob.glob('/usr/share/fonts/**/*.ttf',recursive=True) if 'Serif' in f and 'Bold' in f and 'Ital' not in f];fp=sorted(fp)[0]
font=ImageFont.truetype(fp,42)
def cap(im,t):
    for n,e in enumerate(E['ev']):
        nx=E['ev'][n+1]['s'] if n<6 else E['dur']
        if e['s']-.1<=t<min(e['e']+.3,nx-.1):
            p=Image.fromarray(im[...,::-1]);d=ImageDraw.Draw(p,'RGBA');tw=d.textlength(e['text'],font=font)
            d.rounded_rectangle([OW/2-tw/2-34,1190,OW/2+tw/2+34,1282],22,fill=(30,14,5,215),outline=(240,190,70,255),width=3)
            d.text((OW/2,1236),e['text'],font=font,fill=(255,240,205),anchor='mm');return np.asarray(p)[...,::-1].copy()
    return im
def frame(i):
    t=i/FPS;im=big.copy();im[y0*S:y1*S,x0*S:x1*S]=np.clip(head(i),0,255).astype(np.uint8)
    arm(im,t);confetti(im,t)
    z,cx,cy=[float(c(t)) for c in cam];w=1121.6/z;h=w*OH/OW
    cx=np.clip(cx,w/2,W0-w/2);cy=np.clip(cy,h/2,H0-h/2);q=OW/(w*S)
    M=np.float32([[q,0,-(cx-w/2)*S*q],[0,q,-(cy-h/2)*S*q]])
    return cap(cv2.warpAffine(im,M,(OW,OH),flags=cv2.INTER_AREA if q<.7 else cv2.INTER_CUBIC),t)
if __name__=='__main__':
    if sys.argv[1]=='t':
        T=[float(v) for v in sys.argv[2:]];fs=[cv2.resize(frame(int(t*FPS)),(540,675)) for t in T]
        cv2.imwrite('sheet.png',np.vstack([np.hstack(fs[k:k+4]) for k in range(0,len(fs),4)]))
    else:
        import multiprocessing as mp;cv2.setNumThreads(1)
        p=subprocess.Popen('ffmpeg -y -loglevel error -f rawvideo -pix_fmt bgr24 -s 1080x1350 -r 30 -i - -i speech.wav -af loudnorm=I=-15:TP=-1.5,aresample=48000 -c:v libx264 -crf 18 -preset medium -pix_fmt yuv420p -c:a aac -b:a 160k -movflags +faststart -shortest ../luc-verjaordaag.mp4'.split(),stdin=subprocess.PIPE)
        with mp.Pool(4) as P_:
            for f in P_.imap(frame,range(N)): p.stdin.write(f.tobytes())
        p.stdin.close();print(p.wait())
