# TrustLens DR: problem, requirements and success criteria

**Fixed on 18 December 2026, before any model was trained.** The commit date of
this file is the proof that the thresholds below were chosen before the
experiments (CCP Criterion 1). They are not changed after results come in; any
target we miss is reported as missed.

## Problem

Grade diabetic retinopathy (DR) from one colour fundus photo into the five
International Clinical DR Scale grades (0 No DR, 1 Mild NPDR, 2 Moderate NPDR,
3 Severe NPDR, 4 Proliferative DR), and decide whether the patient is
**referable** (grade ≥ 2) and should see an eye specialist. The system must
refuse to grade photos of poor quality, abstain when it is uncertain, and show
where it looked.

## Stakeholders and whose needs come first

| Stakeholder | Wants |
|---|---|
| **Patients** (affected people) | No missed referable disease; no unnecessary anxiety from false alarms |
| Screening staff (operators) | Fast answers on ordinary hardware; clear "retake photo" messages |
| Eye specialists (users of the output) | Few false referrals; an explanation they can check |
| Clinics / health systems | Low cost, small models that run without a GPU |

**Priority: patients first.** Missing a referable case can lead to preventable
blindness, so referable-DR sensitivity has priority over specificity, speed and
model size. When the model is unsure, the case goes to a specialist instead of
receiving a guess.

## Requirements and constraints

| ID | Requirement / constraint |
|---|---|
| R1 | High grading agreement with clinicians (ordered grades, so distant mistakes are worse) |
| R2 | High sensitivity for referable DR (grade ≥ 2) |
| R3 | Reasonable specificity, so specialists are not flooded with false referrals |
| R4 | Small and fast enough for a laptop CPU or phone (low-resource clinics) |
| R5 | Only 3,662 labelled, heavily imbalanced training images (≈ 49 % grade 0) |
| R6 | Must work on photos from another hospital and camera (IDRiD) |
| R7 | Must say when it does not know, and must reject unusable photos |

### Conflicts

| Conflict | Why the requirements pull apart |
|---|---|
| **R1 vs R4** (accuracy vs size/speed) | Larger, deeper backbones grade better but are bigger and slower; compressing a model (TFLite) can cost accuracy |
| **R2 vs R3** (sensitivity vs specificity) | Lowering the referral threshold catches more disease but sends more healthy patients to specialists |
| **R1 vs R5** (capacity vs small data) | A model with enough capacity to learn subtle lesions overfits 3,662 images unless it reuses pretrained features and is regularised |
| **R7 vs coverage** (reliability vs automation) | Abstaining on uncertain images raises accuracy on the rest, but every abstained image costs a specialist's time |
| **R1 vs R6** (in-domain vs other hospitals) | Tuning hard to APTOS cameras can hurt on a different camera and clinic |

## Success measures and thresholds

All measured on the held-out APTOS test split (15 %, stratified, seed 42),
which is used once, at the end. All tuning uses the validation split.

| ID | Measure | Threshold | Requirement |
|---|---|---|---|
| S1 | Quadratic weighted kappa (QWK) of the best model | **≥ 0.85** | R1 |
| S2 | Referable-DR sensitivity, at a specificity of | **≥ 0.90**, specificity **≥ 0.80** | R2, R3 |
| S3 | QWK gain of transfer learning over the from-scratch baseline CNN | **≥ 0.05** | R5 |
| S4 | Lightweight model (MobileNetV2 → TFLite): file size, CPU time, QWK loss vs its Keras model | **≤ 5 MB**, **≤ 100 ms/image** on the MacBook CPU, **≤ 0.02** QWK loss | R4 |
| S5 | QWK on the images kept after abstaining on the 15 % most uncertain (MC Dropout) | **higher** than QWK on all images | R7 |
| S6 | QWK drop from APTOS test to IDRiD test (no retraining) | **reported**, no target (measures domain shift) | R6 |

Also reported for every model: accuracy, macro-F1, per-grade precision and
recall, confusion matrix, referable ROC-AUC, number of parameters, training
time, inference time, and training/validation curves.

## Candidate solutions

| ID | Candidate | Why it is a candidate |
|---|---|---|
| M1 | CNN trained from scratch (4 conv blocks) | Lower bound; shows what the data alone supports |
| M2 | MobileNetV2, ImageNet transfer learning | Lightweight; built for mobile devices (R4) |
| M3 | EfficientNetB0, ImageNet transfer learning | Strong accuracy per parameter (R1) |
| M3-R | EfficientNetB0 with a regression head | Treats grades as ordered numbers (R1) |
| M4 | Ensemble of M2 + M3 | Combines both; tests whether averaging helps |

All candidates use the same split, preprocessing, augmentation, seed and
evaluation code, so the comparison is fair.
