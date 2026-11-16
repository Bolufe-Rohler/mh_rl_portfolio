# MH-RL portfolio  (updated 2026-11-16 11:10)

Score: lower is better. Unsolved runs score their final log10 error; runs that reach 1e-8 score between -9 and -8 (faster = lower).


## Speed group (f1-f14): solved by nearly everything; ranking = how fast

| f | function | D | algorithm | controller | score | default | success | ERT | p |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sphere | 20 | lqcma | default | -8.998 | -8.998 (lqcma) | 1.00 | 295 |  |
| 2 | Ellipsoid | 20 | lqcma | default | -8.980 | -8.980 (lqcma) | 1.00 | 3987 |  |
| 3 | Rastrigin | 20 | lshade | ppo_res_v1 | -8.632 | -8.181 (lshade) | 1.00 | 73610 | 1.75e-21 |
| 4 | BuecheRastrigin | 20 | lshade | ppo_lstm | -8.572 | -8.140 (lshade) | 1.00 | 85637 | 1.76e-21 |
| 5 | LinearSlope | 20 | lqcma | default | -8.999 | -8.999 (lqcma) | 1.00 | 110 |  |
| 6 | AttractiveSector | 20 | lqcma | default | -8.950 | -8.950 (lqcma) | 1.00 | 9998 |  |
| 7 | StepEllipsoid | 20 | bipopa | sched3 | -8.924 | -8.877 (bipopa) | 1.00 | 15293 | 3.48e-18 |
| 8 | Rosenbrock | 20 | lqcma | default | -8.965 | -8.965 (lqcma) | 1.00 | 7026 |  |
| 9 | RosenbrockRotated | 20 | lqcma | default | -8.967 | -8.967 (lqcma) | 1.00 | 6553 |  |
| 10 | EllipsoidRotated | 20 | lqcma | default | -8.978 | -8.978 (lqcma) | 1.00 | 4401 |  |
| 11 | Discus | 20 | lqcma | default | -8.985 | -8.985 (lqcma) | 1.00 | 3060 |  |
| 12 | BentCigar | 20 | lqcma | default | -8.930 | -8.930 (lqcma) | 1.00 | 13954 |  |
| 13 | SharpRidge | 20 | ues | sched3 | -8.821 | -8.790 (lqcma) | 1.00 | 35809 | 0.00494 |
| 14 | DifferentPowers | 20 | lqcma | default | -8.956 | -8.956 (lqcma) | 1.00 | 8885 |  |

## Hard group (f15-f24): ranking = reliability and final precision

| f | function | D | algorithm | controller | score | default | success | ERT | p |
|---|---|---|---|---|---|---|---|---|---|
| 15 | RastriginRotated | 20 | bipop | sched3_t2 | -7.998 | -1.042 (bipop) | 0.98 | 175646 | 2.2e-18 |
| 16 | Weierstrass | 20 | bipop | ppo_res_e10_tf_stoch | -8.153 | -4.032 (bipopa) | 0.83 | 161498 | 6.82e-10 |
| 17 | Schaffers10 | 20 | bipop | sched5 | -8.647 | -8.327 (lshade) | 1.00 | 70685 | 9.51e-17 |
| 18 | Schaffers1000 | 20 | bipopa | ppo_res_v1 | -8.604 | -6.904 (bipopa) | 0.98 | 77478 | 1.38e-19 |
| 19 | GriewankRosenbrock | 20 | ues | ppo_g12_s1_stoch | -1.734 | -1.147 (ues) | 0.00 | inf | 1.93e-19 |
| 20 | Schwefel | 20 | jso | sched3 | -1.300 | -1.042 (jso) | 0.07 | 2989710 | 0.00243 |
| 21 | Gallagher101 | 20 | bipopa | ppo_res_e10_tf | -8.369 | -6.465 (bipopa) | 0.95 | 50308 | 0.0115 |
| 22 | Gallagher21 | 20 | bipopa | ppo_res_s1_tf_stoch | -3.468 | -0.897 (bipopa) | 0.32 | 523992 | 0.00329 |
| 23 | Katsuura | 20 | ues | ppo_g12_stoch | -8.364 | -1.785 (bipop) | 0.93 | 72486 | 1.87e-21 |
| 24 | LunacekBiRastrigin | 20 | ues | ppo_g12_s1 | 0.455 | 1.042 (ues) | 0.00 | inf | 1.74e-12 |

## CEC 2022 (fid 1001-1012 = F1-F12), official instance, 60 runs; error = f - official F*

| f | function | D | algorithm | controller | score | default | success | ERT | p |
|---|---|---|---|---|---|---|---|---|---|
| 1001 | CEC22-Zakharov | 20 | bipopa | sched3 | -8.923 | -8.893 (bipopa) | 1.00 | 15451 | 4.68e-11 |
| 1002 | CEC22-Rosenbrock | 20 | bipopa | sched3 | -8.848 | -7.277 (bipopa) | 1.00 | 30354 | 0.0138 |
| 1003 | CEC22-SchafferF7 | 20 | bipop | sched3 | -8.632 | -8.332 (lshade) | 1.00 | 73539 | 7.13e-19 |
| 1004 | CEC22-StepRastrigin | 20 | ues | ppo_g12_s1 | -7.687 | 0.070 (bipop) | 0.92 | 141134 | 2.89e-20 |
| 1005 | CEC22-Levy | 20 | bipop | static | -8.922 | -8.906 (bipop) | 1.00 | 15639 | 0.0248 |
| 1006 | CEC22-HF02 | 20 | jso | ppo_res_tf | -0.350 | -0.297 (jso) | 0.00 | inf | 0.0173 |
| 1007 | CEC22-HF10 | 20 | bipopa | sched3_t2 | -0.952 | 0.906 (jso) | 0.00 | inf | 1.3e-09 |
| 1008 | CEC22-HF06 | 20 | bipopa | ppo_res_e10_tf_stoch | 0.938 | 1.263 (jso) | 0.00 | inf | 0.0199 |
| 1009 | CEC22-CF01 | 20 | bipop | default | 2.257 | 2.257 (bipop) | 0.00 | inf |  |
| 1010 | CEC22-CF02 | 20 | lshade | ppo_res_tf | -8.070 | 1.729 (bipopa) | 0.97 | 147548 | 1.77e-21 |
| 1011 | CEC22-CF06 | 20 | bipop | sched3 | -7.778 | -5.636 (bipopa) | 0.77 | 117795 | 0.00203 |
| 1012 | CEC22-CF07 | 20 | bipopa | static | 2.365 | 2.369 (jso) | 0.00 | inf | 2.18e-05 |

## Synthetic ablations (fid 2001-2004: BBOB f3 rungs; 2005-2007: rotated-Rastrigin rungs f15 / CEC22 F4; mhrl/synth.py), test instances 1-15 x 4 runs

| f | function | D | algorithm | controller | score | default | success | ERT | p |
|---|---|---|---|---|---|---|---|---|---|
| 2001 | SYN-RastPlain | 20 | lshade | default | -8.192 | -8.192 (lshade) | 1.00 | 161542 |  |
| 2002 | SYN-RastCond | 20 | lshade | default | -8.180 | -8.180 (lshade) | 1.00 | 163970 |  |
| 2003 | SYN-RastOszAsy | 20 | lshade | default | -8.198 | -8.198 (lshade) | 1.00 | 160368 |  |
| 2004 | SYN-RastCEC13 | 20 | lshade | default | -8.184 | -8.184 (lshade) | 1.00 | 163214 |  |
| 2005 | SYN-RastRot | 20 | bipopa | sched3 | -8.088 | -0.256 (bipop) | 1.00 | 182405 | 8.98e-20 |
| 2006 | SYN-RastRotCond | 20 | bipopa | sched3 | -7.489 | -1.149 (bipop) | 0.92 | 184276 | 2.95e-19 |
| 2007 | SYN-RastRotFull | 20 | bipop | sched3 | -7.957 | -0.796 (bipop) | 0.98 | 184958 | 6.73e-20 |
