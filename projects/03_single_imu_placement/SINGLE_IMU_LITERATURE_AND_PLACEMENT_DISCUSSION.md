# Single-IMU Literature and Sensor Placement Discussion

## Core answer

A single strategically placed IMU can provide sufficient information for selected knee or lower-limb rehabilitation tasks, but sufficiency is conditional rather than universal. A shin/tibia sensor captures local segment dynamics; adding a thigh sensor can add inter-segment coordination. The relevant design question is therefore **sensor count × placement × information type**, not sensor count alone.

## Literature table

| Study | Year | Exercise | No. of IMUs | Placement | Task | Segmentation | Features | AI Model | Evaluation | Accuracy/F1 | Main finding | Relevance to KneE-PAD |
|---|---:|---|---:|---|---|---|---|---|---|---|---|---|
| Giggins et al. | 2013 | Seven lower-limb rehabilitation exercises | 1 | Exercised-leg shin | Poor-technique detection | Exercise-condition windows | Acc/gyro max, min, range | Statistical analysis | 9 healthy participants; paired t-tests | 5/7 exercises showed differences; no accuracy reported | Single shin carries task-relevant signal | Supports a single strategically placed sensor |
| Giggins et al. | 2014 | Seven hip/knee/lower-limb exercises | 1/2/3 | Exercised-leg thigh, shin, foot | Correct/incorrect and error classification | Study-specific repetition/exercise data | Inertial features | 58 clinical participants; 10 repetitions/exercise | High correct/incorrect efficacy; consult paper tables for exact values | Sensor reduction had limited effect | Closest sensor-reduction precedent |
| Whelan et al. | 2017 | Single-leg squat | 1/3 | Left shank; lumbar/thigh/shank comparison | Acceptable vs aberrant technique | Repetition-labelled data | Acc/gyro/magnetometer features | Random forest | 83 healthy volunteers | Shank 76% accuracy, 75% sensitivity, 76% specificity | Single shank close to 3-IMU | Direct external shank evidence |
| Whelan et al. | 2017 | Barbell squat | 1/5 | Single left thigh; 5-IMU lumbar/bilateral thigh/bilateral shank | Global/personalized technique | Repetition-labelled squat | IMU technique features | Random forest | 55 healthy volunteers | Global 5-IMU binary 64%; personalized single thigh 81% | Personalization strongly affected results | Shows placement and subject variability interact |
| Bonnet et al. | 2016 | Five hip/knee rehabilitation exercises | 1 | Shank | Joint-angle estimation | Fourier trial representation | Acc/gyro and Fourier coefficients | Serial-chain + least squares | 10 healthy volunteers vs stereophotogrammetry | RMSE <3.2°, r>0.85 | Single shank estimates kinematics under controlled conditions | Supports angle/ROM features |
| Bevilacqua et al. | 2018 | Heel slide, seated knee extension, IRQ, SLR | 1 | Shin midpoint, anterior midline sleeve | Exercise/repetition correctness | Pause/zero-velocity template segmentation | 9 signals, statistics, Fourier coefficients | Hoeffding tree | 44 clinical + 10 healthy | Promising; quote exact paper tables only | Closest single-shin knee-rehab classifier |
| Argent et al. | 2019 | Eight hip/knee exercises | 1 | Shin for knee, thigh for hip | Joint-angle regression | 60-s continuous sets | Raw IMU/orientation/person variables | Four ML regressors | 14 healthy vs motion capture | RMSE 4.81° ± 1.89° | Orientation preprocessing mattered | Supports orientation-aware representation |
| Mitternacht et al. | 2022 | Ten lower-limb tests incl. one-leg squat | 1 | Tibia edge | Physiotherapy motion parameters | Test-specific | ROM, displacement, timing, stability/speed | Embedded analytical algorithms | 5 healthy vs marker video | Mostly 1–3° differences | Tibia edge is mechanically stable | Useful external placement evidence |

External values are literature evidence, not direct statistical benchmarks against KneE-PAD.

## KneE-PAD comparison

The Notebook computes all internal rows from raw KneE-PAD: all 8 IMUs, a 4-IMU reference, fixed pair 3+6, and a configurable single sensor. The exact anatomical name of the single sensor must follow the official mapping; it must not be inferred from the numeric ID alone.

## Discussion

The KneE-PAD experiment tests whether placement influences performance independently of sensor count. A single shin/tibia placement can be sufficient when the target is encoded in local segment dynamics. However, two sensors may provide additional information through relative motion, phase lag, and coordination. Consequently, a single sensor should not be described as universally equivalent to a two-sensor system. The scientifically defensible claim is task-specific sufficiency under a fixed protocol.
