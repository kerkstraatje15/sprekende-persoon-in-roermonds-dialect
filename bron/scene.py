exec(open('an.py').read().split("# camera")[0])
SH=9.2 # speech shift
R=dict(np.load('masks.npz'));FO=np.load('fore.npz')['f']
up=lambda im:cv2.resize(im,None,fx=S,fy=S,interpolation=cv2.INTER_LANCZOS4)
def sharp(b): return cv2.addWeighted(b,1.35,cv2.GaussianBlur(b,(0,0),2),-.35,0)
pl=[cv2.imread('plate.png'),cv2.imread('noarm.png')];bgp=cv2.imread('bg.png')
pm_=np.zeros((H0,W0),np.float32);cv2.fillPoly(pm_,[np.array([[350,475],[430,475],[436,516],[441,540],[443,600],[446,652],[440,690],[350,690]])],1);pm_=cv2.GaussianBlur(pm_,(0,0),1)[...,None]*1.;_X=np.arange(W0,dtype=np.float32)[None,:,None];_Y=np.arange(H0,dtype=np.float32)[:,None,None];pm_=(pm_*sm((_X-352)/40)*sm((_Y-478)/28)*(1-sm((_Y-655)/30))).astype(np.float32)
dk=np.zeros((H0,W0),np.float32);cv2.fillPoly(dk,[np.array([[436,530],[462,545],[466,625],[440,640]])],1);dk=cv2.GaussianBlur(dk,(0,0),4)[...,None]*(1-pm_)
patch=np.zeros((H0,W0,3),np.float32)+cv2.imread('src.png')[600:700,460:525].mean((0,1))*.8
gw=np.exp(-(((np.arange(W0)[None]-321)/20)**2+((np.arange(H0)[:,None]-402)/17)**2)**2)[...,None].astype(np.float32)
pl=[q*(1-gw)+np.roll(cv2.GaussianBlur(q,(0,0),2),-52,0)*gw for q in pl]
PA,NA=[sharp(up(np.clip((q*(1-pm_)+bgp*pm_)*(1-dk)+patch*dk,0,255).astype(np.uint8))) for q in pl]
UM=lambda m,e=0:cv2.GaussianBlur(cv2.resize(m.astype(np.float32),None,fx=S,fy=S,interpolation=cv2.INTER_LINEAR),(0,0),1.6)
def edge(m): return np.clip((UM(m)-.42)*3.2,0,1)
HH,WW=big.shape[:2];Bf=big.astype(np.float32)
# ---- sprites: premultiplied float RGBA with origin
def spr(img,al,b):
    x0,y0,x1,y1=[v*S for v in b];c=img[y0:y1,x0:x1].astype(np.float32);q=al[y0:y1,x0:x1,None].astype(np.float32);return np.dstack([c*q,q]),b
def over(cv,sp,M,b=None):
    """M: 2x3 mapping source coords->canvas coords (1x units)"""
    s,(x0,y0,x1,y1)=sp
    c=np.array([[x0,y0,1],[x1,y0,1],[x0,y1,1],[x1,y1,1]],float)@M.T
    X0,Y0=np.floor(c.min(0)).astype(int)-1;X1,Y1=np.ceil(c.max(0)).astype(int)+1
    X0,Y0=max(X0,0),max(Y0,0);X1,Y1=min(X1,W0),min(Y1,H0)
    if X1<=X0 or Y1<=Y0:return
    A=M.copy();t=A[:,:2]@np.array([x0,y0])+A[:,2]-np.array([X0,Y0]);A=np.float32([[A[0,0],A[0,1],t[0]*S],[A[1,0],A[1,1],t[1]*S]])
    w=cv2.warpAffine(s,A,((X1-X0)*S,(Y1-Y0)*S),flags=cv2.INTER_LINEAR)
    r=cv[Y0*S:Y1*S,X0*S:X1*S];r[:]=np.clip(r*(1-w[...,3:])+w[...,:3],0,255)
def pose(p,q,deg=0,s=1,flip=False):
    """source point p goes to q, rotated clockwise by deg (screen)"""
    a=np.radians(deg);c,n=np.cos(a)*s,np.sin(a)*s;L=np.array([[c,-n],[n,c]])
    if flip: L=L@np.diag([-1,1])
    return np.column_stack([L,np.array(q)-L@np.array(p)])
yy,xx=np.mgrid[0:H0*S,0:W0*S].astype(np.float32)/S
# bottle with bare mouth
capm=cv2.dilate(R['cap'].astype(np.uint8),np.ones((3,3)))>0
full=spr(big,edge(R['bottle']),(655,412,845,995));cap=spr(big,edge(R['cap']),(695,415,800,468))
bt=Bf.copy();ba=edge(R['bottle']&~(np.arange(H0)[:,None]<458))
# neck slice stretched upward + glass lip
for Y in range(432*S,462*S):
    y=Y/S;hw_=33+(y-432)*.12+(2.5*np.exp(-((y-437)/5)**4));cxn=748
    sx=(xx[Y]-cxn)/hw_*38+cxn;sy=np.full_like(sx,466+(y-432)*.15)
    r=cv2.remap(Bf[455*S:480*S],(sx*S)[None].astype(np.float32),((sy-455)*S)[None].astype(np.float32),cv2.INTER_LINEAR)[0]
    r=r*(1.25 if 440<y<443 else 1)+22*np.exp(-((y-438)/3)**2);al=np.clip((hw_-np.abs(xx[Y]-cxn))*2+.5,0,1)[:,None]
    ba[Y]=np.maximum(ba[Y],al[:,0]);bt[Y]=bt[Y]*(1-al)+r*al
base=np.clip((np.minimum(82.5-np.abs(xx-749),1e9))*S+.5,0,1)*np.clip((984-14*np.clip((np.abs(xx-749)-62)/20,0,1)**2-5*(1-((xx-749)/83).clip(-1,1)**2)*0-yy)*S+.5,0,1)*(yy>925)
row=cv2.GaussianBlur(Bf,(0,0),2)[926*S][None]*np.clip(1-(yy-926)/110,.4,1)[...,None]
miss=(base*(1-ba))[...,None];bt=bt*(1-miss)+row*miss;ba=np.maximum(ba,base)
rl=np.exp(-((yy-(972-6*(((xx-749)/83).clip(-1,1))**2))/1.6)**2)*(miss[...,0])*.5;bt+=rl[...,None]*np.float32([40,90,150])
btu=np.clip(bt,0,255).astype(np.uint8).copy()
cv2.ellipse(btu,(748*S,433*S),(32*S,5*S),0,0,360,(28,62,125),-1,cv2.LINE_AA);cv2.ellipse(btu,(748*S,433*S),(26*S,3*S+1),0,0,360,(6,10,22),-1,cv2.LINE_AA)
tm=np.zeros((HH,WW),np.uint8);cv2.ellipse(tm,(748*S,433*S),(32*S,5*S),0,0,360,255,-1,cv2.LINE_AA);ba=np.maximum(ba,tm/255.)
openb=spr(btu,ba,(655,412,845,995))
occ=spr(big,(1-edge(R['bottle']))*(yy>932)*(yy<996)*(1-UM(cv2.dilate(R['bottle'].astype(np.uint8),np.ones((3,3))))).clip(0,1),(655,930,845,998))
seamS=spr(big,edge(R['jacket'])*sm((xx-425)/8)*(1-sm((xx-478)/12))*(yy<655),(420,500,495,660))
# hand sprites 
hm=edge(R['hand']);fing=spr(big,hm*(xx<382),(295,498,385,608));thumb=spr(big,hm*(xx>390),(388,522,425,592))
palm=np.zeros((HH,WW),np.float32)
cv2.ellipse(palm,(376*S,553*S),(44*S,38*S),0,0,360,1,-1,cv2.LINE_AA)
pimg=cv2.GaussianBlur(np.dstack([np.full((HH//4,WW//4),v,np.float32) for v in (92,142,226)]),(0,0),3);pimg=cv2.resize(pimg,(WW,HH));pimg*=(1-.35*np.clip((yy-530)/60,0,1))[...,None]
palmS=spr(pimg,palm,(325,505,425,600))
# sleeve texture
tx=Bf[590*S:700*S,458*S:528*S].copy();lo=cv2.GaussianBlur(tx,(0,0),24);tx=tx/lo*np.float32([104,137,180])
def tube(cv,pts,r0,r1,alpha=1,cuff=0,fade=12,cut=True):
    p=np.array(pts,float);B=np.linspace(0,1,40)[:,None]
    if len(p)==3:
        # rounded elbow: polyline smoothed
        q=np.vstack([p[0]+(p[1]-p[0])*np.linspace(0,1,20)[:,None],p[1]+(p[2]-p[1])*np.linspace(0,1,20)[1:,None]]);q=np.column_stack([gf(q[:,0],3,mode='nearest'),gf(q[:,1],3,mode='nearest')]);q[0]=p[0];q[-1]=p[-1]
    else: q=p[0]+(p[1]-p[0])*B
    m=max(r0,r1)+4;X0,Y0=np.maximum(np.floor(q.min(0)-m).astype(int),0);X1,Y1=np.ceil(q.max(0)+m).astype(int)
    gx=xx[Y0*S:Y1*S,X0*S:X1*S];gy=yy[Y0*S:Y1*S,X0*S:X1*S];best=np.full(gx.shape,1e9,np.float32);ss=np.zeros_like(best);off=np.zeros_like(best);L=0
    for a_,b_ in zip(q[:-1],q[1:]):
        v=b_-a_;l=np.hypot(*v)+1e-6;v=v/l;h0=(gx-a_[0])*v[0]+(gy-a_[1])*v[1];h=np.clip(h0,0,l);pp=(gx-a_[0])*v[1]-(gy-a_[1])*v[0];dx=gx-a_[0]-h*v[0];dy=gy-a_[1]-h*v[1];d=dx*dx+dy*dy
        k=d<best;best=np.where(k,d,best);ss=np.where(k,L+(np.minimum(h0,l) if L==0 else h),ss);off=np.where(k,pp,off);L+=l
    # flat cut at the wrist
    ve=(q[-1]-q[-3]);ve/=np.hypot(*ve)+1e-6;past=(gx-q[-1][0])*ve[0]+(gy-q[-1][1])*ve[1]
    u=ss/L;r=r0+(r1-r0)*u;al=np.clip((r-np.sqrt(best))*S+.5,0,1)*(np.clip(-past*S+3,0,1) if cut else 1)*alpha*(sm((ss+4)/fade) if fade else 1)
    mir=lambda c,n:n-1-np.abs((np.abs(c)%(2*n))-(n-1)).clip(0,n-1)
    t=cv2.remap(tx,mir((off+35)*S,tx.shape[1]).astype(np.float32),mir(ss*S,tx.shape[0]).astype(np.float32),cv2.INTER_LINEAR)
    n=np.clip(off/r,-1,1);sh=.42+.72*np.sqrt(np.clip(1-n*n,0,1))
    nx=np.clip((gx-(q[:,0].mean()))/60,-1,1);sh*=1-.10*nx
    fold=np.exp(-((u-.5)/.2)**2)*.16*np.sin(ss*.42+off*.09)*(.5+.5*np.abs(n));sh*=1+fold
    if cuff:
        c=np.clip((ss-(L-cuff))*S,0,1);t=t*(1-c[...,None])+np.float32([26,24,30])*c[...,None]
    r_=cv[Y0*S:Y1*S,X0*S:X1*S];A=al[...,None];r_[:]=np.clip(r_*(1-A)+t*sh[...,None]*A,0,255)
def ik(s_,w_,a_=98,b_=92):
    s_,w_=np.array(s_,float),np.array(w_,float);v=w_-s_;d=np.clip(np.hypot(*v),25,a_+b_-2);v=v/(np.hypot(*v)+1e-6)
    x=(a_*a_-b_*b_+d*d)/(2*d);h=np.sqrt(max(a_*a_-x*x,0))*.8;n=np.array([-v[1],v[0]])
    e1,e2=s_+v*x+n*h,s_+v*x-n*h
    return e1 if e1[1]+.2*e1[0]>e2[1]+.2*e2[0] else e2
# ---- glass
g0=(285,378,472,655);gs=np.s_[g0[1]*S:g0[3]*S,g0[0]*S:g0[2]*S]
GX,GY=xx[gs],yy[gs];Go=Bf[gs];GM=edge(R['glass']|R['hand']|FO)[gs]
gl=R['glass'].copy();gl[523:]=False
gl=cv2.morphologyEx(gl.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((25,25)))>0
GL=edge(gl&(np.arange(H0)[:,None]<522)&~R['hand'])[gs]
rim=404-7*np.sqrt(np.clip(1-((GX-383)/78)**2,0,1))
body=GL*np.clip((GY-rim)*S,0,1)
dist=cv2.distanceTransform((UM(gl)[gs]>.5).astype(np.uint8),cv2.DIST_L2,5)/S
logo=((Go.min(2)>95)&(GY>432)&(GY<463)&(GX>328)&(GX<444)).astype(np.uint8)
sh_=np.zeros(GX.shape,np.uint8);cv2.fillPoly(sh_,[((np.array([[373,464],[400,464],[399,482],[396,491],[387,497],[377,491],[373,482]])-g0[:2])*S).astype(np.int32)],1)
logo=cv2.GaussianBlur(np.maximum(logo,sh_).astype(np.float32),(0,0),1)
AX_=GM.copy() # opaque part: hand, sleeve, foot
AX_=AX_*(1-GL)*np.clip((GY-404)*S,0,1)*np.where((GX>300)&(GY<500)&(GL<.5),0,1)
hanA=np.maximum(edge(R['hand'])[gs],AX_)
def glass(level,foam,tilt,mix):
    """returns premultiplied sprite. level: y of beer surface; tilt deg cw of the glass"""
    k=np.tan(np.radians(tilt));surf=level-(GX-383)*k
    beer=body*np.clip((GY-surf)*S+.5,0,1)*(level<521)
    e=np.exp(-(dist/2.6)**2)*body
    A=np.clip(.10+.55*e,0,1)*body;C=np.float32([170,205,235])*A[...,None]
    hl=.5*np.exp(-((GX-329-.0016*(GY-450)**2)/3.2)**2)*np.exp(-((GY-450)/28)**4)*body;C+=np.float32([225,240,250])*hl[...,None];A=A+hl*(1-A)
    # rim ellipse back+front
    q=np.hypot((GX-383)/74,(GY-404)/7.5);gq=np.hypot((GX-383)/74**2,(GY-404)/7.5**2)/np.maximum(q,.05);rr=np.exp(-((q-1)/gq/1.1)**2)*.75;C=C*(1-rr[...,None])+np.float32([205,228,245])*rr[...,None];A=A+rr*(1-A)
    C=C*(1-logo[...,None])+Go*logo[...,None];A=np.maximum(A,logo)
    bc=Go.copy();C=C*(1-beer[...,None])+bc*beer[...,None];A=A*(1-beer)+beer
    if foam>.5:
        top=surf-foam+9*((GX-383)/78)**2
        f=np.clip((surf+.5*np.sin(GX*.5)-GY)*S+.5,0,1)*np.clip((GY-top)*S+.5,0,1)*GL
        v=np.clip((surf-GY)/foam,0,1);xs_=383+(GX-383)*np.clip(1.0/np.maximum(.25,np.sqrt(np.clip(1-((np.clip(GY,404,521)-440)/85)**2,.06,1))),1,3)
        fx=cv2.remap(Go,((np.clip(xs_,312,454)-g0[0])*S).astype(np.float32),((425-22*v-g0[1])*S).astype(np.float32),cv2.INTER_LINEAR)
        lg=(logo*(GY>430))[...,None]*1.0
        fx=fx*(1-lg)+(fx*.45+np.float32([40,60,80]))*lg
        C=C*(1-f[...,None])+fx*f[...,None];A=A*(1-f)+f
    if mix>0: g=GL*mix;C=C*(1-g[...,None])+Go*g[...,None];A=A*(1-g)+g
    C=C*(1-hanA[...,None])+Go*hanA[...,None];A=A*(1-hanA)+hanA
    return np.dstack([C,A]).astype(np.float32),g0
# ---- choreography
def kf(t,*k):
    k=np.array(k,float);T=k[:,0]
    i=np.clip(np.searchsorted(T,t)-1,0,len(T)-2);u=np.clip((t-T[i])/(T[i+1]-T[i]),0,1);u=u*u*(3-2*u);r=k[i,1:]*(1-u)+k[i+1,1:]*u
    return r if len(r)>1 else float(r[0])
POP=2.45;P0,P1=5.0,8.05
SHO=(645,579)
C2=[]
def opener(cv,fc,ang):
    lay=np.zeros((260,120,4),np.float32);col_=[(70,140,190,1),(120,205,250,1)]
    for c_,w in ((col_[0],11),(col_[1],5)): cv2.line(lay,(60,240),(60,75),c_,w*2,cv2.LINE_AA)
    cv2.ellipse(lay,(60,46),(34,36),0,0,360,col_[0],20,cv2.LINE_AA);cv2.ellipse(lay,(58,44),(34,36),0,0,360,col_[1],8,cv2.LINE_AA)
    over(cv,(lay,(0,0,60,130)),pose((30,85),fc,ang))
def render(i):
    t=i/FPS;ts=t-SH
    armout=kf(t,(.75,0),(.95,1),(9.75,1),(9.95,0))
    base=PA if armout==0 else NA if armout==1 else cv2.addWeighted(PA,1-armout,NA,armout,0)
    im=base.astype(np.float32).copy() if False else base.copy()
    global crop;crop=im[y0*S:y1*S,x0*S:x1*S].astype(np.float32)
    im=im.astype(np.float32);im[y0*S:y1*S,x0*S:x1*S]=np.clip(headT(ts),0,255)
    # bottle pose
    gx,gy,th,sc=kf(t,(3.45,748,555,0,1),(3.8,752,535,-6,.97),(4.3,712,578,-48,.92),(4.85,560,592,-92,.86),(5.3,548,590,-99,.86),(7.6,542,586,-110,.86),(P1,541,584,-108,.86),(8.3,566,585,-86,.86),(8.8,718,570,-40,.92),(9.05,752,538,-6,.98),(9.3,748,555,0,1))
    BM=pose((748,555),(gx,gy),th,sc)
    # left hand
    opening=t<2.95
    if armout>0:
        if opening:
            a=kf(t,(1.75,40),(2.15,40),(POP,17),(2.6,22),(2.95,60))
            tip=kf(t,(.8,690,690),(1.75,738,446),(2.15,738,446),(POP,742,436),(2.6,735,440),(2.95,752,665))
            r=np.radians(a);fc=np.array(tip)+np.array([-np.sin(r),np.cos(r)])*82
            if t<1.2: pass
            wr=fc+np.array([np.cos(r),np.sin(r)])*30
            if t>2.75: tube(im,[SHO,ik(SHO,wr),wr],19,20,armout,5,0)
        else:
            ho=kf(t,(2.95,752,700),(3.35,gx,gy),(9.3,gx,gy),(9.6,757,690)) if not 3.35<t<9.3 else np.array([gx,gy])
            r=np.radians(th);wr=np.array(ho)+np.array([-np.cos(r),-np.sin(r)])*46*sc+np.array([0,0])
            tube(im,[SHO,ik(SHO,wr),wr],19,20,armout,5,0);
            H_=pose((365,553),ho,th,1,True);(over(im,palmS,H_) if 3.3<t<9.32 else None)
    ox,oy,tl=kf(t,(3.5,0,0,0),(4.7,-2,262,14),(6.2,-2,262,12),(7.4,-4,262,0),(8.5,-4,262,0),(9.5,0,0,0))
    piv=np.array([452,585.]);M=pose(piv,piv+[ox,oy],tl)
    k=min(1,np.hypot(ox,oy)/40)
    if k>0:
        el=piv+[ox-4,oy+0];tube(im,[(461,563),(464,563+oy*.5),el],23,27,k,0,0,False)
    if k<1: over(im,(seamS[0]*(1-k),seamS[1]),np.float64([[1,0,0],[0,1,0]]))
    popped=t>=POP
    over(im,openb if popped else full,BM)
    if t<3.5 or t>9.2: over(im,occ,np.float64([[1,0,0],[0,1,0]]))
    if popped and t<POP+1.3:
        u=t-POP;over(im,cap,pose((747,441),(747+150*u,441-520*u+620*u*u),u*620))
        for m in range(26):
            rg=np.random.default_rng(m);vx,vy=rg.normal(0,60),-rg.uniform(60,260);px_,py_=748+vx*u+rg.normal(0,8),430+vy*u+330*u*u;q=max(0,1-u/.8)
            if q>0: cv2.circle(im,(int(px_*S),int(py_*S)),int(rg.uniform(2,6)*q+1),(205,228,245),-1,cv2.LINE_AA)
    if popped and t<3.6:
        # wisp of cold vapour
        u=t-POP;l=np.zeros((160,120),np.float32)
        for m in range(5): cv2.circle(l,(int(60+14*np.sin(m*2+u*4)),int(130-m*20*min(1,u*2.2))),12+m*3,.22,-1)
        l=cv2.GaussianBlur(l,(0,0),12)*max(0,1-u/1.1);r_=im[350*S:430*S,718*S:778*S];r_+=(245-r_)*l[...,None]
    if armout>0:
        if opening:
            if t<=2.75: tube(im,[SHO,ik(SHO,wr),wr],19,20,armout,5,0)
            if t<=2.8:
                HM=pose((374,553),fc,a);over(im,palmS,HM);opener(im,fc,a);over(im,fing,HM);over(im,thumb,HM)
        elif 3.2<t<9.4:
            q=np.array(kf(t,(3.2,22),(3.38,0),(9.3,0),(9.4,22)))  # fingers wrap round
            r=np.radians(th);d=np.array([np.cos(r),np.sin(r)])
            # finger bend sits on the neck's far edge
            over(im,fing,pose((301,553),np.array([gx,gy])+d*(50*sc+4-q),th,1,True))
            over(im,thumb,pose((399,553),np.array([gx,gy])-d*(44*sc),th,1,True))
    # glass arm
    pr=np.clip((t-P0-.12)/(P1-P0-.12),0,1)
    level=521-(521-428)*pr**.72 if pr>0 else 530
    foam=0 if pr<=0 else float(np.interp(pr,[0,.12,.45,.8,1],[2,15,22,32,44]))
    if t>P1: foam=44+3*np.exp(-(t-P1)*3)*np.sin((t-P1)*9)*0
    mix=np.clip((t-P1)/.5,0,1)
    # stream
    if P0-.12<t<P1+.12:
        mo=BM@np.array([748-20,431,1]);tg=M@np.array([383+(12 if tl>5 else 0),min(level,519)-foam+4,1])
        s0=np.clip((t-P0+.12)/.16,0,1);s1=np.clip((t-P1+.0)/.12,0,1);n=np.linspace(s1,s0,26)
        mo=BM@np.array([748-24,432,1]);tg[0]=mo[0]-20
        px_=mo[0]+(tg[0]-mo[0])*(1-(1-n)**1.7);py_=mo[1]+(tg[1]-mo[1])*n**1.35
        w=(9-3.2*n)*(1+.10*np.sin(n*17-t*34))
        for c_,f_,o_ in (((14,50,120),1,0),((30,105,205),.62,-.6),((120,200,250),.2,-1.6)):
            pl=np.vstack([np.column_stack([px_-w*f_+o_,py_]),np.column_stack([px_+w*f_+o_,py_])[::-1]]);cv2.fillPoly(im,[(pl*S*16).astype(np.int32)],c_,cv2.LINE_AA,4)
    G=glass(level,foam,tl,mix)
    # idle sway + toast, fading to nothing at the shoulder seam
    q=sum(np.exp(-((t-z)/.33)**2) for z in (SH+E['ev'][0]['s']+.2,SH+E['ev'][6]['s']+.45))
    dv=(1.6*np.sin(t*2.1)*(1-k)+12*q);zm=1+.10*q
    if dv or q:
        w=1-sm((GX-415)/45)*sm((GY-500)/22);mx=GX+((GX-383)/zm+383-GX)*w;my=GY+((GY-545)/zm+545+dv-GY)*w
        pad=G[0];G=(cv2.remap(pad,((mx-g0[0])*S).astype(np.float32),((my-g0[1])*S).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT),g0)
    # room above for the raised glass
    s_=np.zeros((G[0].shape[0]+30*S,G[0].shape[1],4),np.float32);s_[30*S:]=G[0]
    if q>.02:
        X_,Y_=np.meshgrid(np.arange(s_.shape[1])/S+g0[0],np.arange(s_.shape[0])/S+g0[1]-30);w=1-sm((X_-415)/45)*sm((Y_-500)/22)
        mx=X_+((X_-383)/zm+383-X_)*w;my=Y_+((Y_-545)/zm+545+dv-Y_)*w
        s_=cv2.remap(glass(level,foam,tl,mix)[0],((mx-g0[0])*S).astype(np.float32),((my-g0[1])*S).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    over(im,(s_,(g0[0],g0[1]-30,g0[2],g0[3])),M)
    if q>.3:
        x_,y_=int(333*S),int((396-dv*1.5)*S);z=q*40;r_=im[y_-40:y_+41,x_-40:x_+41];r_+=(np.float32([190,230,255])-r_)*(q*.8*np.exp(-((np.mgrid[-40:41,-40:41]**2).sum(0))/160.))[...,None]
        for a_ in (0,90,45,135):
            l=z*(1 if a_%90==0 else .5);c_,n_=np.cos(np.radians(a_))*l*S/2,np.sin(np.radians(a_))*l*S/2;cv2.line(im,(int(x_-c_),int(y_-n_)),(int(x_+c_),int(y_+n_)),(215,240,255),2,cv2.LINE_AA)
    return np.clip(im,0,255).astype(np.uint8)
# head driver on shifted clock
_h=open('an.py').read().split('def head(i):')[1].split('# arm + glass')[0]
hw=(1-sm((ys-490)/65))*sm((ys-238)/22)*sm((xs-428)/20)*sm((706-xs)/30)
_h=_h.replace("t=i/FPS;j=min(int(t*fine),len(op)-1)","t=tt;j=int(np.clip(tt*fine,0,len(op)-1))").replace("b=max([np.clip(1-abs(t-q)/.1,0,1)*1.3 for q in blk]);","b=max([np.clip(1-abs(t-q)/.1,0,1)*1.3 for q in blk+[-8.6,-6.2,-3.4,-1.3]]);")
# look down slightly while pouring
_h=_h.replace("dx=1.6*np.sin(t*1.3)","dx=1.6*np.sin(t*1.3);lk=kf(t+SH,(1,0),(1.6,1),(2.5,1),(3.2,.2),(4.6,-1),(8,-1),(9.2,0));ang+=np.radians(2.6*lk);dy+=2.2*abs(lk)")
exec('def headT(tt):'+_h)
OW,OH=1080,1350
DUR=E['dur']+SH;N=int(DUR*FPS)
s=[e['s']+SH for e in E['ev']]
CK=[(0,1,561,701),(.4,1.02,561,701),(1.4,1.55,590,570),(3.3,1.55,590,570),(4.7,1.5,560,600),(8.2,1.5,560,600),(9.5,1.6,535,540),(s[2]-.35,2.0,545,520),(s[4]-.5,2.05,545,520),(s[6]-.6,1.9,520,520),(s[6]+.9,1.5,535,520),(DUR-.5,1,561,701),(DUR,1,561,701)]
import glob
fp=sorted(f for f in glob.glob('/usr/share/fonts/**/*.ttf',recursive=True) if 'Serif' in f and 'Bold' in f and 'Ital' not in f)[0];font=ImageFont.truetype(fp,42)
_a=open('an.py').read();exec('def cap_(im,t):'+_a.split('def cap(im,t):')[1].split('def frame')[0])
def frame(i):
    t=i/FPS;im=render(i);confetti2(im,t)
    z,cx,cy=kf(t,*CK);w=1121.6/z;h=w*OH/OW;cx=np.clip(cx,w/2,W0-w/2);cy=np.clip(cy,h/2,H0-h/2);q=OW/(w*S)
    return cap_(cv2.warpAffine(im,np.float32([[q,0,-(cx-w/2)*S*q],[0,q,-(cy-h/2)*S*q]]),(OW,OH),flags=cv2.INTER_AREA if q<.7 else cv2.INTER_CUBIC),t-SH)
def confetti2(im,t):
    a=t-SH-.6
    if a<0: return
    for n,(x,y,v,p,z) in enumerate(C):
        y=-20-y*.5+ (v+70)*a*1.1; 
        if y>1050 or y<285: continue
        xx_=x+14*np.sin(t*1.4+p)
        if 285<xx_<680 and 240<y<640: continue
        r=cv2.boxPoints(((xx_*S,y*S),(z*2*S,abs(np.sin(t*3+p))*z*S+2),np.degrees(p+t)));cv2.fillConvexPoly(im,r.astype(np.int32),(60,int(170+40*np.sin(p)),245),cv2.LINE_AA)
if __name__=='__main__':
    import multiprocessing as mp;cv2.setNumThreads(1)
    if sys.argv[1]=='t':
        T=[float(v) for v in sys.argv[2:]]
        with mp.Pool(4) as P_: fs=[cv2.resize(f,(540,675),interpolation=cv2.INTER_AREA) for f in P_.map(frame,[int(t*FPS) for t in T])]
        cv2.imwrite('sheet.png',np.vstack([np.hstack(fs[k:k+4]) for k in range(0,len(fs),4)]))
    else:
        p=subprocess.Popen('ffmpeg -y -loglevel error -f rawvideo -pix_fmt bgr24 -s 1080x1350 -r 30 -i - -i mix.wav -c:v libx264 -crf 19 -preset veryfast -pix_fmt yuv420p -c:a aac -b:a 160k -movflags +faststart -shortest ../luc-verjaordaag-proost.mp4'.split(),stdin=subprocess.PIPE)
        with mp.Pool(4) as P_:
            for f in P_.imap(frame,range(N),chunksize=4): p.stdin.write(f.tobytes())
        p.stdin.close();print(p.wait())
