# sprekende-persoon-in-roermonds-dialect

Geanimeerde verjaardagsuitnodiging: een getekend figuurtje dat de uitnodiging in het Remunjs (Roermonds) uitspreekt.

- `luc-verjaordaag-proost.mp4`: hij opent een biertje, schenkt het in, proost en spreekt de tekst uit (25 s)
- `luc-verjaordaag.mp4`: eerste versie, alleen de gesproken tekst (16 s)

## Opnieuw maken

Alle scripts draaien vanuit de map `bron/`.

| Script | Doet | Maakt |
|---|---|---|
| `tts.py pm.onnx` | tekst (fonetisch uitgeschreven) naar spraak met timing per klank | `speech.wav`, `ev.json` |
| `sam.py` | glas, hand, fles en figuur uitsnijden | `masks.npz` |
| `lama.py`, daarna `lama2.py` | achtergrond achter de losse delen invullen | `plate.png`, `noarm.png`, `bg.png`, `fore.npz` |
| `snd.py` | geluidseffecten en stem mengen | `mix.wav` |
| `an.py r` | eerste video | `../luc-verjaordaag.mp4` |
| `scene.py r` | video met inschenken en proosten | `../luc-verjaordaag-proost.mp4` |

`scene.py t 2.1 6.6` maakt proefbeelden op die seconden (`sheet.png`). `scene.py` leest code uit `an.py`.
De resultaten van de eerste stappen staan al in `bron/`; voor een aanpassing aan het beeld is `scene.py` genoeg.

Nodig: `ffmpeg` en Python met `piper-tts onnx opencv-python-headless numpy scipy pillow onnxruntime`; voor `lama*.py` ook `torch`.

Modellen (niet in deze repository):

- stem: `voice-nl-rdh-medium.tar.gz` uit release v0.0.2 van rhasspy/piper, uitpakken in `bron/voices/nl-rdh-medium/`. Kopieer het model en de json naar `bron/pm.onnx` en `bron/pm.onnx.json` en draai `python -m piper.patch_voice_with_alignment pm.onnx`.
- uitsnijden: `sam_vit_b_01ec64.encoder.onnx` en `.decoder.onnx` uit release v0.0.0 van danielgatis/rembg, als `bron/mdl/encoder.onnx` en `decoder.onnx`
- invullen: `big-lama.pt` uit release v0.1.0 van enesmsahin/simple-lama-inpainting, als `bron/mdl/lama.pt`

De dialecttekst is nog niet nagekeken door iemand die Remunjs spreekt.
