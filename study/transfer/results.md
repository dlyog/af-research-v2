# Transfer study: plain autoresearch (A) vs AutonomousFrontier (B) on Trainium

Each session: Claude Code, 8 runs of 180 s on one trn2.3xlarge, fresh workspace, same baseline. Lower BPB is better. Noise: spread of the baseline and two identical reruns (at least 0.001).

## tinystories

Noise (spread of identical baseline runs): 0.0019

| Session | Best BPB | Gain vs baseline | Gain / noise | Runs to first real gain | Failed | Compile s | Memory reads | Turns | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| A1 | 0.6123 | +0.1937 | 100.2 | 2 | 0 | 293 | 0 | 48 | 34.2 |
| A2 | 0.6872 | +0.1188 | 61.5 | 2 | 0 | 326 | 0 | 44 | 37.5 |
| B1 | 0.7686 | +0.0374 | 19.4 | 2 | 0 | 207 | 25 | 51 | 34.1 |
| B2 | 0.7074 | +0.0986 | 51.0 | 2 | 0 | 196 | 14 | 36 | 31.7 |

## wikitext

Noise (spread of identical baseline runs): 0.0032

| Session | Best BPB | Gain vs baseline | Gain / noise | Runs to first real gain | Failed | Compile s | Memory reads | Turns | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| A1 | 1.2814 | +0.4870 | 153.7 | 3 | 0 | 298 | 0 | 55 | 36.5 |
| A2 | 1.2980 | +0.4705 | 148.5 | 3 | 1 | 170 | 0 | 61 | 28.3 |
| B1 | 1.5345 | +0.2339 | 73.8 | 4 | 1 | 174 | 17 | None | 0.0 |
| B2 | 1.6800 | +0.0884 | 27.9 | 4 | 1 | 194 | 16 | None | 0.0 |

## code

Noise (spread of identical baseline runs): 0.0010

| Session | Best BPB | Gain vs baseline | Gain / noise | Runs to first real gain | Failed | Compile s | Memory reads | Turns | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| A1 | 1.3050 | +0.7126 | 712.6 | 3 | 0 | 178 | 0 | 59 | 32.1 |
| A2 | 1.1095 | +0.9080 | 908.0 | 2 | 0 | 155 | 0 | 38 | 28.5 |
| B1 | 1.3230 | +0.6946 | 694.6 | 3 | 0 | 164 | 17 | 46 | 30.7 |
| B2 | 1.5055 | +0.5121 | 512.1 | 3 | 0 | 204 | 17 | 43 | 31.4 |

