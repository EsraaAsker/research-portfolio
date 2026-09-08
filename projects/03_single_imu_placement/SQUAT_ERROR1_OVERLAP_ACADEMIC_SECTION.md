#  Squat Error-1 Overlap: Academic and Presentation-Ready Section

## Scientific problem

The original KneE-PAD squat label space contains Correct, Error-1, and Error-2 states. Under the selected two-IMU observation, Error-1 shares part of its measured acceleration, angular-velocity, energy, and inter-sensor coordination patterns with neighboring states. The resulting class-conditional distributions overlap in feature space. A discriminative model can therefore identify useful structure while still producing systematic boundary errors.

The most important operational symptom is asymmetric confusion: Correct squat trials are assigned to an error state more frequently than error trials are assigned back to Correct. This pattern means that the model is conservative with respect to the error label; it does not establish that the signal contains no information. It indicates that the available observation does not make every clinically defined state reliably distinguishable.

## Rescue attempts and why they were insufficient

The project evaluated progressively stronger interventions: multi-domain time/frequency/kinematic features; class-balancing and training-only augmentation; overlapping segmentation and probability aggregation; sensor-pair screening; bilateral and relative coordination features; phase-normalized trajectories; specialist routing; and raw temporal/deep architectures. The consistent finding was that coordination and dynamics contained real information, but the tested alternatives did not remove the asymmetric overlap or outperform the established tree representation under the fixed file-held-out protocol.

| Stage | Intervention | Scientific purpose | Interpretation |
| --- | --- | --- | --- |
| Baseline | Multi-class ExtraTrees | Establish the original boundary | Revealed Correct–Error overlap |
| Representation | Time, frequency, jerk, energy, relative features | Capture amplitude and coordination | Added signal but did not eliminate overlap |
| Sampling | Augmentation and window/probability aggregation | Reduce variance and stabilize trial decisions | Did not remove systematic boundary bias |
| Placement | Pair screening and bilateral representations | Test observability of sensor location | Placement affected performance, but no universal exercise-dependent rescue emerged |
| Model | Specialist, deep temporal, and fusion variants | Test whether model capacity was limiting | Tree model remained stronger under the fixed protocol |
| Final formulation | Correct vs Error-2 observable task | Restrict inference to a defensible distinction | Produces a clinically interpretable deployable target |

## Observability-based task redefinition

Error-1 was not deleted from the original dataset. The raw `imu.npy` files, original class identifiers, and audit records remain unchanged. Error-1 was excluded only from the final target definition because the selected two-IMU observation did not support a stable, reproducible separation of that state from neighboring states. The final task is therefore not a relabeling exercise; it is an observability-based redefinition of the deployable question.

The final binary task evaluates Correct versus Error-2 using sensor pair 3+6, the fixed ExtraTrees configuration, deterministic file-held-out folds, original segmentation, and file-level probability averaging. The verified reference result is Accuracy **98.492%**, Balanced Accuracy **97.932%**, and Macro-F1 **97.710%**, with confusion matrix `[[528, 2], [10, 256]]`. Correct recall is **99.623%** and Error-2 recall is **96.241%**.

## Three-class audit versus final binary task

The three-class audit asks whether Correct, Error-1, and Error-2 are separable under the available sensors. The final binary task asks a different question: whether Correct and Error-2 can be distinguished reliably when Error-1 is retained in the source data but excluded from the observable target. Because the class definitions, support, and decision problem differ, the binary metrics must not be described as an “improvement” over the audit. They are results for a different task formulation.

## Rescue experiments recorded in the audit

The Error-1 rescue analysis included Majority Relabeling, Overlap-only Removal, splitting Error-1 into Core and Ambiguous subsets, Core Weighting, Selective Relabeling, and Error-1-only Removal. None produced a stable and trustworthy rescue on untouched test files. These were diagnostic interventions, not grounds for changing the raw labels.

| Analysis | Target definition | Role in the study |
| --- | --- | --- |
| Three-class audit | Correct / Error-1 / Error-2 | Tests the original fine-grained observability |
| Final observable task | Correct / Error-2 | Defines the deployable distinction supported by the selected observation |

The final binary reference contains 796 files: 530 Correct and 266 Error-2. Its confusion matrix is `[[528, 2], [10, 256]]`, with Accuracy 98.4925%, Balanced Accuracy 97.9316%, Macro-F1 97.7099%, Correct recall 99.6226%, and Error-2 recall 96.2406%. The approximately 62% three-class audit result must remain a separate diagnostic result; it is not an accuracy improvement comparison because the tasks differ.

## Discussion-ready conclusion

The evidence supports a nuanced conclusion. KneE-PAD contains genuine discriminative information for squat quality, especially in dynamic and inter-sensor coordination features. However, the original Error-1 distinction is only partially observable with the selected two-IMU configuration. The defensible engineering response is to preserve the source labels, document the overlap, and deploy the narrower Correct-versus-Error-2 task rather than claim that a larger model has solved an unobservable boundary.

## Presentation points

1. Error-1 remains in the raw dataset and is not relabeled.

1. Overlap means partial observability, not useless data.

1. The dominant error is asymmetric Correct-to-Error assignment.

1. Coordination and dynamics are informative, but no tested rescue removed the overlap under strict file-held-out evaluation.

1. The final task is defined around the distinction supported by the sensors.

1. The 3-class audit and binary task are reported separately because they answer different scientific questions.

