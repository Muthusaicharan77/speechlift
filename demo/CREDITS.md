# Demo audio credits

`input.wav` is a 4 s excerpt (4 s to 8 s) of test track 67845 of Divide and Remaster (DnR) v2, resampled to
16 kHz and remixed at equal dialogue and background power. `dialogue.wav` and `plus6.wav` are SpeechLift
outputs made from it by `make_demo.py`.

It was picked by rule: among the test excerpts with at most three identified sources whose music is CC BY
and whose effects are CC BY or CC0, it is the one whose SI-SDR improvement with the selected model at 0 dB
(5.64 dB) is closest to the test average at 0 dB (5.60 dB).

| Part | Source | Licence |
|---|---|---|
| Mix and stems | Divide and Remaster v2, D. Petermann, G. Wichern, Z.-Q. Wang, J. Le Roux, <https://zenodo.org/records/6949108> | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Speech | LibriSpeech utterance 6930-75918-0006, V. Panayotov, G. Chen, D. Povey, S. Khudanpur, <https://www.openslr.org/12/> | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Music | "Fleslit" by Fleslit, Free Music Archive track 145801, original address <http://freemusicarchive.org/music/Fleslit/Fles_Life/Fleslit> (no longer online) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Effects | "kobayashi_overtake.wav" by Heigh-hoo, <https://freesound.org/people/Heigh-hoo/sounds/131237/> (through FSD50K) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |

Source IDs come from the track's `annots.csv` in DnR v2, the music licence from the FMA metadata
(`raw_tracks.csv`) and the effects licence from its Freesound page, checked on 2026-12-17.
