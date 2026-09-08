# PHYTMO source audit — verified 2026-08-29

## Sources

1. Scientific Data paper: https://www.nature.com/articles/s41597-022-01387-2
2. arXiv version: https://arxiv.org/abs/2401.12868
3. Official Zenodo dataset record: https://zenodo.org/records/6319979

## Verified facts

PHYTMO contains 30 volunteers, 6 physical-therapy exercises and 3 gait variations. Each volunteer performed two series with at least 8 repetitions. Four NGIMU magneto-inertial sensors were placed on upper or lower limbs depending on the exercise. Gyroscope and accelerometer sampling is 100 Hz; magnetometer sampling is 20 Hz. The dataset includes linear acceleration, turn rate, magnetic field, optical positions and orientations, and CSV files. The Zenodo record provides PHYTMO.zip (~3.7 GB), sensor/camera datasheets, and states CC BY 4.0.

The paper says exercise data are separated into correctly and wrongly performed series and that the authors provide a MATLAB `features_extraction` function that splits signals with a sliding window and extracts time/frequency features. Sensor placement is exercise-dependent; no valid KneE-PAD-to-PHYTMO sensor mapping may be assumed before inspecting the datasheet and CSV nomenclature.

## Consequence for cross-dataset work

PHYTMO does not obviously share KneE-PAD's four Level-2 labels. The cross-dataset experiment is only valid for exercise/correctness categories that can be explicitly mapped from both datasets. PHYTMO must be downloaded and inspected before defining E1/E2/E3, and the full 3.7 GB archive should not be downloaded blindly until the user confirms that this data transfer is intended and storage is available.
