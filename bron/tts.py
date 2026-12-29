import sys,wave,json,numpy as np
from piper import PiperVoice,SynthesisConfig
m='voices/nl-rdh-medium/nl-rdh-medium.onnx'
v=PiperVoice.load(sys.argv[1] if len(sys.argv)>1 else m)
for t in ["Proost op mijn verjaardag! Kom je ook gezellig borrelen?","Vanaf half zeven, voor een hapje en een drankje, twintig, oud, groetjes Luc"]:
    print([''.join(p) for p in v.phonemize(t)])
L=[("Proost op miene verjaordaag!","prˈoːst ɔp miːnə vərjˈɔːrdˌaːx!"),
("Kóms se ouch gezellig borrele?","kˈʊms sə ˈʌʊx ɣəzˈɛləx bˈɔrələ?"),
("Donderdig achtentwintjig jannewarie","dˈɔndərdəx ˈɑxtəntʋˌɪɲtʲəx jˌɑnəwˈaːri,"),
("twieëdoezendj zevenentwintjig","tʋˈiədˌuzəɲtʲ zˈeːvənəntʋˌɪɲtʲəx."),
("Vanaaf half zeve","vɑnˈaːf hˈɑləf zˈeːvə."),
("Veur 'n hepke en 'n drenkske","vˈøːr ən hˈɛpkə ɛn ən drˈɛŋkskə."),
("Groetjes, Luc!","ɣrˈutjəs, lˈyk!")]
pm=v.config.phoneme_id_map
sr=v.config.sample_rate;out=[];ev=[];t=.6
out.append(np.zeros(int(.6*sr)))
gap=[.45,.6,.12,.5,.35,.6,0]
for (txt,ph),g in zip(L,gap):
    miss=[c for c in ph if c not in pm]
    if miss: print('MISSING',txt,miss)
    ids=v.phonemes_to_ids(list(ph))
    r=v.phoneme_ids_to_audio(ids,SynthesisConfig(length_scale=1.12,noise_scale=.5,noise_w_scale=.6),include_alignments=True)
    a,al=r if isinstance(r,tuple) else (r,None)
    a=np.asarray(a,float).ravel(); pk=np.abs(a).max(); a=a/pk*.85
    print(txt,round(len(a)/sr,2),None if al is None else (len(al),len(ids),int(np.sum(al))-len(a)))
    inv={tuple(i)[0]:k for k,i in pm.items()}
    tt=t;p=[]
    if al is not None:
        for i,n in zip(ids,al): p.append([inv.get(i,'_'),round(tt,3),round(tt+n/sr,3)]);tt+=n/sr
    ev.append(dict(text=txt,s=t,e=t+len(a)/sr,ph=p))
    out+=[a,np.zeros(int(g*sr))];t+=len(a)/sr+int(g*sr)/sr
out.append(np.zeros(int(1.6*sr)))
x=np.concatenate(out);w=wave.open('speech.wav','wb');w.setparams((1,2,sr,0,'NONE',''));w.writeframes((x*32767).astype('<i2').tobytes());w.close()
json.dump(dict(dur=len(x)/sr,ev=ev),open('ev.json','w'),ensure_ascii=False);print(len(x)/sr)
