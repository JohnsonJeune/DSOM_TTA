# DSOM: Dual-Space Optimization via Test-Time Adaptation for Open-Set Activity Recognition

**Xiaohui Ye, Lei Zhang, Guangjie Chen, Chaoda Song, Shuoyuan Wang, Hao Wu, Aiguo Song, Senior Member, IEEE**

---

## Overview

DSOM (Dual-Space Optimization Model) is a test-time adaptation (TTA) framework for sensor-based human activity recognition (HAR) in ubiquitous computing and healthcare-related monitoring. Existing TTA methods largely assume independently and identically distributed (i.i.d.) data with balanced class distributions, an assumption that rarely holds for real-world HAR streams. Sensor data are typically non-stationary, temporally correlated, and person-dependent, causing severe degradation under cross-person and cross-category out-of-distribution (OOD) conditions.

DSOM performs a two-stage adaptation process: it first aligns the feature space via backbone normalization, then refines prototype embeddings through energy-space optimization. Progressive pseudo-labeling adapts the normalization parameters online, while energy regularization with prior-anchored prototypes improves class-wise discrimination under distribution shift. The resulting energy scores are also used for open-set rejection. Evaluation on UCI-HAR, OPPORTUNITY, and PAMAP2, together with edge-device deployments, shows robust adaptation under non-i.i.d., small-batch, and real-time conditions.

## Key Challenges

- **Cross-person OOD.** Inter-individual variability in body composition, gait, and habitual movement patterns induces domain-level distribution shifts between subjects.
- **Cross-category OOD.** Activity categories absent from source training still appear in the target stream, shifting the activity-level distribution and requiring unknown-class rejection.
- **Non-i.i.d. small batches.** Sliding-window sensor streams exhibit temporal correlation and activity-level class imbalance within a batch. Class prototypes then overlook intra-class variability, while nearest-neighbor methods ignore global class structure and become sensitive to boundary noise.
- **Edge deployment cost.** Energy-based adaptation that relies on Stochastic Gradient Langevin Dynamics (SGLD) sampling adds computational overhead unsuitable for delay-sensitive edge devices.

## Method

**Stage 1 — Feature-space alignment.** The Batch Normalization (BN) layers of the pre-trained model are updated online. Inspired by PASLE, traditional pseudo-labels are replaced with progressive selective labels: test samples are divided into high-confidence and uncertain subsets according to prediction confidence, and the model is updated with two complementary losses, `L_CE` and `L_CC`.

**Stage 2 — Energy-space refinement.** After the first stage, the backbone and feature-extraction path are frozen and only the residual correction parameters at the output layer are optimized. Class prototypes are anchored with prior knowledge and refined with learnable residual shifts, while a dynamic prototype cache queue keeps the prototypes invariant to small-batch statistics and preserves global embedding consistency. Optimization is formulated as energy minimization between the predicted and posterior distributions, with Laplacian regularization (`L_lap`) enforcing KNN-based neighborhood constraints for local clustering. In the open-set setting, unknown samples are rejected only after adaptation; they may still influence BN adaptation and prototype-cache updates.

## Experimental Setup

### Datasets

| Dataset | Classes | Domains | Sensors | Sampling rate |
| --- | --- | --- | --- | --- |
| UCI-HAR | 6 daily activities | 5 subjects (IDs 0–4) | Smartphone accelerometer + gyroscope, waist-mounted | 50 Hz |
| OPPORTUNITY | 17 mid-level activities/gestures | 4 subjects (S1–S4) | Body-worn motion sensors | — |
| PAMAP2 | 12 activities | 5 subjects (IDs 1–5) | 3 IMUs (wrist, chest, ankle) + heart-rate monitor | 100 Hz IMU; ~9 Hz heart rate |

UCI-HAR was collected from 30 volunteers aged 19–48. OPPORTUNITY uses the 17-class mid-level activity/gesture track, with each subject forming a subdomain. PAMAP2 contains about 3.85 million samples; the five selected subjects average 918 valid validation samples each.

### Protocol

Subject-level partitions are fixed before window generation to prevent leakage. Following leave-one-subject-out (LOSO), one subject is used for validation and hyperparameter selection, one for testing, and the remaining subjects for source training. Target labels are unavailable during both adaptation and hyperparameter selection. Each partition is independently segmented with a 50%-overlapping sliding window and z-score normalized.

### Implementation details

The primary backbone is a shallow CNN: three stacked Conv–BN–ReLU modules followed by a single fully connected classifier. The method is architecture-agnostic, but shallow CNNs are the standard efficient choice for sensor-based HAR. Source models are pre-trained with empirical risk minimization (ERM) using an initial learning rate of 1e-4, decayed by 50% every 20 epochs for 100 epochs, and the checkpoint with the best validation accuracy initializes adaptation. A unified batch size of 64 is used across datasets. All main experiments and ablations are repeated with five random seeds: **10, 42, 64, 100, 256**.

## Repository Structure

| Path | Contents |
| --- | --- |
| [`code/adapt.py`](code/adapt.py) | Evaluation entry point |
| [`code/cfg/dataset/`](code/cfg/dataset/) | Dataset configuration (UCI-HAR / OPPORTUNITY / PAMAP2) |
| [`code/cfg/algorithm/`](code/cfg/algorithm/) | Per-method hyperparameter configuration |
| [`code/TTA/adapt_algorithm/`](code/TTA/adapt_algorithm/) | TTA method implementations, including DSOM |
| [`code/models/`](code/models/) | Backbone architectures (CNN variants, ADNN) |
| [`code/scripts/`](code/scripts/) | Batch run scripts per dataset and method |
| [`figures/`](figures/) | Figures from the paper |

## Baselines

Methods compared against DSOM. The `--adaption` column gives the flag used to select each method in [`code/`](code/).

| Method | `--adaption` | Description |
| --- | --- | --- |
| ERM | `source` | Keeps model parameters fixed at test time as the canonical baseline for transfer learning. |
| T3A | `t3a` | Adapts the classifier by computing class prototypes from low-entropy samples. |
| OFTTA | `offta` | Refines predictions using Exponential Decay Batch Normalization and pseudo-prototypes without relying on gradient-based optimization. |
| PL | `pl` | Iteratively generates high-confidence pseudo-labels for online self-training and progressive adaptation. |
| TENT | `tent` | Minimizes prediction entropy by updating only BN affine parameters during inference. |
| LAME | `lame` | Enhances generalization via neighborhood consistency without parameter updates. |
| SHOT | `shot` | Adapts the model with entropy minimization, class balance, and structured pseudo-labeling. |
| TSD | `tsd` | Employs memory clustering mechanism, incorporating entropy and consistency filtering to mitigate noise from pseudo-label interference. |
| TAST | `tast` | Aligns prediction distributions using a trainable Batch Ensemble module and prototype classifiers. |
| TEA | `tea` | Transforms the classifier into an energy-based model and aligns via contrastive energy minimization. |
| NOTE | `note` | Combines Instance Aware-BN and Prediction-Balanced Reservoir Sampling for stable memory adaptation. |
| SoTTA | `sotta` | Adapts dynamically to non-stationary data streams by enforcing temporal consistency and minimizing prediction entropy. |
| SAR | `sar` | Introduces sharpness-aware entropy minimization with reliable-sample selection to improve adaptation stability and prevent model collapse during TTA. |
| EATA | `eata` | Extends entropy minimization with an anti-forgetting and sample-selective mechanism, filtering out non-informative samples to stabilize continual TTA. |
| RoTTA | `rotta` | Adopts a class-balanced memory sampling strategy and robust pseudo-labels for reliable continual test-time adaptation under non-stationary shifts. |
| CoTTA | `cotta` | Uses a mean-teacher framework with stochastic augmentation and restore operations to prevent error accumulation in long-running test-time adaptation. |
| **DSOM** | `dsom` | **Ours.** Two-stage adaptation: feature-space alignment via backbone normalization, followed by energy-space refinement of prototype embeddings. |

## Code

The implementation is in [`code/`](code/). It supports all three benchmarks through per-dataset configurations and batch scripts: UCI-HAR (target domains 0–4), OPPORTUNITY (S1–S4), and PAMAP2 (1–5). See [`code/readme.md`](code/readme.md) for installation, execution, and the full method list.

## Citation

If you use this work, please cite:

```bibtex
@article{ye2026dsom,
  title  = {DSOM: Dual-Space Optimization via Test-Time Adaptation for Open-Set Activity Recognition},
  author = {Ye, Xiaohui and Zhang, Lei and Chen, Guangjie and Song, Chaoda and Wang, Shuoyuan and Wu, Hao and Song, Aiguo},
  year   = {2026}
}
```

A [`CITATION.cff`](CITATION.cff) file is provided for citation managers.

## License

Text and figures in this repository are excerpted from the DSOM paper for documentation and reference purposes. All rights belong to the original authors. See [`LICENSE`](LICENSE).
