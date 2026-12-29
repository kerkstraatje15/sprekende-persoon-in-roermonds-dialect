import numpy as np,wave
from scipy.signal import butter,sosfilt,sosfiltfilt
sr=48000;w=wave.open('speech.wav');sp=np.frombuffer(w.readframes(1<<30),'<i2')/32768
from scipy.signal import resample_poly
sp=resample_poly(sp,320,147);SH=9.2;n=int((len(sp)/sr+SH)*sr);x=np.zeros(n+sr);x[int(SH*sr):int(SH*sr)+len(sp)]+=sp*.95
g=np.random.default_rng(1);bp=lambda s,a,b:sosfilt(butter(2,[a,b],'band',fs=sr,output='sos'),s)
def add(t,s,v): i=int(t*sr);x[i:i+len(s)]+=s[:len(x)-i]*v
T=lambda d:np.arange(int(d*sr))/sr
t=T(.08);add(1.8,bp(g.normal(size=len(t)),2500,7000)*np.exp(-t*90),.25)       # opener touches cap
t=T(.12);add(2.45,np.sin(2*np.pi*(260*t+900*np.exp(-t*60)/60*-1))*np.exp(-t*45),.7);add(2.45,bp(g.normal(size=len(t)),1500,9000)*np.exp(-t*70),.8)
t=T(.8);add(2.46,bp(g.normal(size=len(t)),3500,12000)*np.exp(-t*6)*(1-np.exp(-t*80)),.38)  # psssh
for q,f in((3.45,4200),(3.53,3900),(3.6,4300)): t=T(.12);add(q,(np.sin(2*np.pi*f*t)+.6*np.sin(2*np.pi*f*1.47*t))*np.exp(-t*45),.06) # cap lands
d=3.0;t=T(d);u=t/d;env=np.clip(t/.12,0,1)*np.clip((d-t)/.15,0,1)
pour=bp(g.normal(size=len(t)),500,3500)*.5;s=np.zeros(len(t))
for _ in range(420):
    a=g.uniform(0,d-.09);f=(420+900*(a/d)**1.3)*g.uniform(.75,1.5);b=T(.07);i=int(a*sr);s[i:i+len(b)]+=np.sin(2*np.pi*(f*b+f*2.2*b*b))*np.exp(-b*55)*g.uniform(.1,.45)
gl=.65+.35*np.sin(2*np.pi*5.2*t+np.sin(t*7));add(5.1,(pour*.35+s*.6)*env*gl,.55)
t=T(4);add(6,bp(g.normal(size=len(t))*(g.random(len(t))>.985),5000,14000)*np.clip(t,0,1)*np.exp(-np.clip(t-2,0,9)*1.6),.5) # foam fizz
def clink(at,v):
    t=T(1.1);c=sum(a*np.sin(2*np.pi*f*t)*np.exp(-t*k) for f,a,k in((2130,1,5),(3420,.6,7),(5180,.45,9),(7350,.25,14)));add(at,c*np.clip(t*2000,0,1),v)
clink(9.2+.42,.10);clink(9.2+13.9,.09)
t=T(.1);add(9.28,np.sin(2*np.pi*110*t)*np.exp(-t*50),.5)
x=x[:n];x=np.tanh(x*1.15);x*=.93/np.abs(x).max()
o=wave.open('mix.wav','wb');o.setparams((1,2,sr,0,'NONE',''));o.writeframes((x*32767).astype('<i2').tobytes());o.close()
