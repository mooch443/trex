# RF-DETR Small 1.14.0 on Apple M4 Max

**Use fixed, uncompiled FP16 for repeated rectangular frames.** It beat dynamic FP16 autocast on 15 of 16 frames at 3008 × 1696 and 11 of 16 at 3840 × 2176. New shapes cost about half a second extra on first use. At these mean timings, the fixed path recovers that cost after roughly 25 and 19 frames respectively. TRex retains the two most recent shapes. Frequently alternating among three or more shapes can erase the benefit.

## Paired Metal inference

Each row compares the indicated baseline with fixed, uncompiled FP16 on the same images. Throughput is images per second after warmup. Compare within each row because system load and timing varied between runs. Differences below 1% are inconclusive.

| Width × height | Baseline | Baseline FPS | Fixed FPS | Fixed change | Fixed wins | First baseline / fixed (s) |
|---|---|---:|---:|---:|---:|---:|
| 3008 × 1696 | Dynamic | 1.853 | 1.932 | +4.3% | 15/16 | 0.59 / 1.12 |
| 3840 × 2176 | Dynamic | 0.709 | 0.726 | +2.4% | 11/16 | 1.34 / 1.92 |
| 3008 × 3008 | Dynamic | 0.566 | 0.562 | -0.7% | 3/8 | 1.91 / 2.04 |
| 3008 × 1696 | Inductor | 1.689 | 1.700 | +0.6% | 5/8 | 12.15 / 1.17 |
| 3840 × 2176 | Inductor | 0.689 | 0.689 | -0.1% | 6/8 | 14.01 / 2.21 |
| 3008 × 3008 | Inductor | 0.629 | 0.668 | +6.3% | 8/8 | 13.15 / 1.55 |

## Measurement conditions

Apple M4 Max, 36 GiB unified memory, Torch 2.16.0, batch 1. These measurements supplement the M1 Max results on real images. They use random two-class RF-DETR Small weights (Torch seed 7) and synthetic RGB bytes (NumPy seed 42). The original checkpoints and images were unavailable. Results describe adapter throughput and do not establish prediction quality or performance on another Mac.

- Each pair used the same frame and alternated which method ran first. Two warmup pairs preceded timed predictions. First-call times include lazy snapshot creation or compilation where applicable and exclude initial model loading. Square uncompiled predictors are prepared at load time.
- Timed TRex `_predict_tile_results` with MPS synchronization, confidence 0.1 and IoU 0.5. Inputs were already sized. Decoding, C++ resizing, tracking and display were excluded.
- Dynamic used FP32 weights under FP16 autocast. Fixed used FP16 weights and inputs. Inductor used a fixed FP16 snapshot compiled for batch 1. Square comparisons used TRex's standard square predictor in the fixed column.
- Throughput equals frame count divided by total elapsed time. The table uses the paired timings below rounded to 0.1 ms.

## Warm per-frame timings (ms)


**3008 × 1696**

- Dynamic — 514.4, 486.6, 488.9, 518.3, 526.3, 527.5, 523.7, 550.3, 546.4, 568.6, 547.6, 561.9, 576.1, 565.1, 562.2, 569.8
- Fixed — 469.6, 474, 469.5, 476.7, 499.9, 496.6, 529.9, 543.4, 527.7, 527.6, 536.2, 527.3, 554.9, 533.4, 550.9, 562.5

**3840 × 2176**

- Dynamic — 1342.9, 1305.3, 1310.8, 1386, 1520.6, 1357.6, 1428.6, 1576.4, 1446.6, 1373.6, 1333.1, 1469.9, 1378.6, 1453, 1469.9, 1404.2
- Fixed — 1379.8, 1271, 1309.7, 1329.6, 1463.9, 1387.3, 1346.3, 1344.5, 1388.9, 1298.5, 1365.4, 1461.2, 1346.3, 1344.3, 1507.7, 1491.1

**3008 × 3008**

- Dynamic — 1746.3, 1757.1, 1650.2, 1702, 1718.3, 1857.3, 1851.9, 1847.2
- Fixed — 1871.9, 1962.5, 1654.5, 1599.5, 1742.1, 1749.1, 1904.7, 1743.9

**3008 × 1696**

- Inductor — 606.3, 545.2, 526.7, 562, 578.5, 644.3, 642.4, 630.5
- Fixed — 601.2, 568, 557.2, 564, 577.8, 581.5, 637.5, 618.2

**3840 × 2176**

- Inductor — 1362, 1364.9, 1620.8, 1524.4, 1532.1, 1438.2, 1383.9, 1377.8
- Fixed — 1328.9, 1331.3, 1560.9, 1651.3, 1523.6, 1527.1, 1370.4, 1320.9

**3008 × 3008**

- Inductor — 1757.7, 1541.3, 1515.9, 1580.6, 1549.7, 1599.7, 1553.6, 1621.5
- Fixed — 1591.9, 1463.4, 1482, 1438.2, 1515.5, 1471.7, 1537, 1469.5
