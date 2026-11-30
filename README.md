---
title: Cross-Accelerator Computational Pathology Benchmark (Graphcore IPU vs. Rebellions NPU)
license: cc-by-nc-4.0
task: image-classification
dataset: Camelyon17-WILDS
model_architecture: vit_small_patch16_224
accelerators:
  - Graphcore IPU (Bow/Mk2, up to 8 chips)
  - Rebellions NPU (ATOM/REBEL, 1 chip, .rbln)
  - NVIDIA GPU (L4 / A100 - Upcoming)
metrics:
  - roc_auc
  - throughput_images_per_sec
  - energy_efficiency_images_per_joule
date: 2026-11-29
---
# Return_of_ATOM_NPU_based_Inference_Service_Platform
The 2nd year grinding of continuating the work originally introduced in the prev. repo.  This 2nd version presents mostly interesting results such as the performance comparison of IPUs, NPUs, (and GPUs-Coming soon).  Most of methods related scripts are managed in the prev. repo.

# Cross-Accelerator Performance Report: Graphcore IPU vs. Rebellions NPU (`ViT-Small` on Camelyon17)

This repository documents an end-to-end systems and ML benchmark evaluating **Vision Transformer (`vit_small_patch16_224`)** on binary breast-cancer metastasis classification (**Camelyon17-WILDS**). We investigate how multi-chip spatial partitioning on **Graphcore IPUs** impacts training convergence, and how those trained checkpoints transfer to single-chip **Rebellions NPU (`.rbln`)** inference in terms of **accuracy (`ROC-AUC`)**, **image throughput (`images/sec`)**, and **energy consumption (`images/joule`)**.

---

## 1. Benchmark Results (`vit_small_patch16_224`, `224×224`)

All six checkpoints were trained on Graphcore IPUs across distinct pipeline/data-parallel topologies, exported cleanly via `model.backbone.state_dict()`, and compiled into static `.rbln` execution graphs via the Rebellions SDK.

| Parallel Mode | IPU Topology (`Stages × RF`) | Active IPUs | `device_itr` | `grad_accum` | Effective Batch | IPU `ROC-AUC` | NPU `ROC-AUC` | IPU Throughput (`img/s`) | NPU Throughput (`img/s`) | IPU Efficiency (`img/J`) | NPU Efficiency (`img/J`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`model0`** | `4 × 1` | **4** | 4 | 8 | 8 | 0.9883 | 0.9886 | 590.4 | 671.3 | **2.41** | **14.1** |
| **`model1`** | `8 × 1` | **8** | 8 | 32 | 32 | 0.9814 | 0.9858 | 596.1 | 681.4 | 1.39 | 14.0 |
| **`hybrid0`** | `4 × 2` | **8** | 4 | 16 | 32 | 0.9593 | 0.9649 | 595.9 | **688.7** | 1.34 | **14.1** |
| **`hybrid1`** | `4 × 2` | **8** | 4 | 32 | 64 | 0.9651 | 0.9718 | 575.6 | 680.1 | 1.35 | 14.0 |
| **`hybrid2`** | `2 × 4` | **8** | 4 | 8 | 32 | **0.9909** | **0.9931** | 669.8 | 673.9 | 1.48 | 13.9 |
| **`data`** | `1 × 8` | **8** | 4 | 4 | 32 | 0.9638 | 0.9722 | **749.6** | 675.2 | 1.66 | 13.9 |

---

## 2. Methodological Fairness: Is Comparing 8 IPUs vs. 1 NPU Fair?

Comparing a multi-chip **8-IPU pod** against a **single Rebellions NPU** is **not** a raw iso-chip silicon comparison; instead, it reflects a realistic **hybrid accelerator lifecycle** and highlights architectural trade-offs:

1. **Architectural Purpose (Distributed Training vs. Dedicated Inference):**
   * **Graphcore IPUs** rely on distributed on-chip SRAM rather than large off-chip HBM. Evaluating 4-IPU and 8-IPU topologies (`model0` through `data`) is essential to understand how pipeline depth (`stages`) and data-parallel replication (`RF`) govern SRAM locality, communication overhead, and gradient update frequency during training.
   * **Rebellions NPU** is purpose-built for high-efficiency static graph inference. Compiling each trained `.pt` model into a `.rbln` binary tests how well multi-chip trained weights translate onto single-chip NPU hardware.
2. **Power-Normalized Metrics (`images/joule`):**
   * Because active chip counts differ (`4` or `8` IPUs drawing `~245W–478W` vs. `1` NPU drawing `~48W`), raw throughput alone does not tell the full story. Measuring **energy efficiency (`images/joule` = `throughput ÷ board power`)** normalizes performance per unit of energy consumed, providing an apples-to-apples efficiency comparison across hardware scales.
3. **Strict Preprocessing & Precision Parity:**
   * Both platforms evaluate identical test splits using deterministic preprocessing (`224×224` RGB resize, `/255.0` scaling, and ImageNet `mean/std` normalization) with `micro_batch_size = 1`.

---

## 3. Performance Analysis

### A. Classification Accuracy (`ROC-AUC`)
* **`hybrid2` (`2 stages × RF=4`) Leads All Configurations:** Partitioning `vit_small`'s 12 transformer blocks across 2 pipeline stages (`[6, 6]`) with 4 data-parallel replicas achieved the peak score on both platforms (**`0.9909` on IPU**, **`0.9931` on NPU**). At a matched effective batch size of `32`, shallow 2-stage pipelining outperformed deeper 8-stage pipelining (`model1`: `0.9814`), 4-stage hybrids (`hybrid0`: `0.9593`), and pure data parallelism (`data`: `0.9638`).
* **Lossless `.rbln` Compilation:** Every checkpoint compiled via the Rebellions SDK preserved—and slightly improved (`+0.0003` to `+0.0084`)—its native PopTorch `ROC-AUC`, confirming that static graph compilation and mixed-precision execution on the NPU introduce zero accuracy degradation.

### B. Image Throughput (`images/sec`)
* **Single-Chip NPU vs. Multi-Chip IPU:** A single Rebellions NPU sustained a consistent **`671.3 – 688.7 img/s`** across all six `.rbln` binaries, outperforming 4-IPU (`590.4 img/s`) and 8-IPU pipelined/4-stage hybrid setups (`575.6 – 669.8 img/s`).
* **IPU Inter-Chip Communication Scaling:** On the IPU cluster, reducing pipeline boundaries yielded substantial speedups—jumping from `595.9 img/s` (`4 stages`, `hybrid0`) to `669.8 img/s` (`2 stages`, `hybrid2`), and peaking at **`749.6 img/s`** in pure data-parallel mode (`1 stage × 8 replicas`, `data`), where eliminating inter-stage hops allowed 8 independent IPUs to surpass the single NPU's raw throughput.

### C. Energy Consumption & Efficiency (`images/joule`)
* **~6× to 10× Higher Energy Efficiency on Rebellions NPU:** The single-chip Rebellions NPU achieved **`13.9 – 14.1 images/joule`**, compared to **`1.34 – 1.66 images/joule`** across the 8-IPU runs.
* **4-IPU Efficiency Sweet Spot (`model0`):** Within the IPU family, `model0` (using 4 active IPUs instead of 8) delivered **`2.41 images/joule`**—nearly **1.8× more energy-efficient** than `hybrid0/1` (`1.34–1.35 img/J`) while maintaining `0.9883 ROC-AUC`. For medium-sized models like `vit_small` (~22M parameters), spanning all 8 IPUs introduces inter-chip communication and idle power overhead that reduces energy efficiency.

---

## 4. Upcoming Extension: NVIDIA GPU Baseline (`A100` / `L4`)

To complete this cross-architecture study across **Spatial SRAM Accelerators (Graphcore IPU)**, **Dedicated Inference NPUs (Rebellions)**, and **HBM-Based GPUs (NVIDIA)**, the next phase will benchmark the exact same Hugging Face checkpoints on **NVIDIA A100** (and **NVIDIA L4** as a comparable TDP peer) using `torch.compile()` (FP16/BF16) and `pynvml` board-power telemetry.

| Accelerator | Hardware Class | Precision / Runtime | `ROC-AUC` (`hybrid2`) | Throughput (`img/s`) | Efficiency (`img/J`) | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Graphcore IPU (8 chips)** | Spatial On-Chip SRAM | PopTorch (`FP16`) | 0.9909 | 669.8 | 1.48 | Completed |
| **Rebellions NPU (1 chip)** | Dedicated Inference NPU | Rebellions SDK (`.rbln`) | **0.9931** | **673.9** | **13.9** | Completed |
| **NVIDIA L4 (1 chip, 24GB)** | Ada Lovelace GPU (Low-TDP) | `torch.compile` (`FP16`) | *Pending* | *Pending* | *Pending* | Planned |
| **NVIDIA A100 (1 chip, 40/80GB)** | Ampere Data-Center GPU (HBM2e) | `torch.compile` (`FP16/BF16`) | *Pending* | *Pending* | *Pending* | Planned |

---
## 5. Rebellions ATOM NPU Inference Platform & Compiler Fidelity Analysis

Beyond offline benchmark scripts, this repository includes a full-stack **Streamlit & FastAPI Inference Platform** designed for interactive model validation, `.rbln` compilation management, and Human-in-the-Loop (HITL) pathology patch inspection.

### A. Platform Architecture & Interactive Workflow

1. **Dual-Backend Execution & Dataset Registry (`Execution & Dataset`)**
   * Supports both **Local RBLN Runtime** execution and remote **FastAPI Server** dispatch (`POST /predict`), displaying real-time dataset metadata (`split`, patch dimensions, `NHWC` layout, and normalization rules).
   * Includes dedicated workflows for **Inference**, **Batch-compile (to `.rbln`)**, and an **HITL Dashboard**.

   ![Execution and Dataset Setup](assets/ui_01_execution_dataset.png)

2. **Automated `.rbln` Tensor & Compatibility Verification (`Model Selection`)**
   * Scans compiled `.rbln` binaries, inspects model rank, input shape, and `dtype`, and runs pre-flight compatibility checks (spatial dimensions, `NHWC → NCHW` layout conversion, and `float16 → float32` interface alignment) before execution.

   ![Model Selection and Compatibility](assets/ui_02_model_compatibility.png)

3. **Configurable Evaluation, Visual Patch Inspection & Telemetry Logging**
   * Provides selectable evaluation batch sizes (`Quick 20` up to `Full`), dynamic decision-threshold tuning, and a visual **Patch Prediction Gallery** highlighting True/False Positives and Negatives for qualitative pathology error analysis.
   * Logs every run (`accuracy`, `precision`, `recall`, `F1`, `ROC-AUC`, confusion matrix counts, `ms/image`, `img/s`, and board power telemetry) into a persistent **Performance History** table.

   | Run Configuration & History | Visual Patch Inspection Gallery |
   | :---: | :---: |
   | ![Run Config and History](assets/ui_03_run_config_history.png) | ![Patch Prediction Gallery](assets/ui_04_patch_gallery_hitl.png) |

---

### B. Cross-Accelerator Logit Fidelity (`PyTorch FP32` vs. `Rebellions RBLN`)

To verify numerical equivalence beyond aggregate `ROC-AUC` metrics, we compared raw class logits produced by native **PyTorch** against compiled **Rebellions `.rbln`** binaries across upstream training topologies (`1`, `2`, `4`, and `8` IPU stages):

| High-Confidence Separation Across Stages (`1, 2, 4, 8`) | Precision & Domain-Shift Sensitivity Across Stages (`1, 2, 4, 8`) |
| :---: | :---: |
| ![Logit Correlation Clean](assets/plot_01_logit_fidelity_clean.png) | ![Logit Correlation Shift](assets/plot_02_logit_fidelity_shift.png) |

* **Linear Logit Preservation:** Across single-stage (`1`) and multi-stage (`2`, `4`, `8`) partitions, `.rbln` compiled outputs maintain strong linear correlation with PyTorch reference logits, cleanly separating **True Negative** (blue, bottom-left quadrant) and **True Positive** (orange, top-right quadrant) predictions across the `0.0` decision boundary.
* **Diagnostic Value of Logit Scatter Plots:** Plotting raw logits immediately exposes subtle quantization dispersion or preprocessing shifts (right panel) before they degrade downstream thresholded metrics (`F1` / `Recall`), validating the deterministic preprocessing and compilation pipeline used in Section 1.


## 5. Artifacts & Acknowledgments

* **Pretrained Checkpoints & `.rbln` Binaries:** Hosted on Hugging Face (`vit_small` across `model0`, `model1`, `hybrid0`, `hybrid1`, `hybrid2`, `data`).
* **Acknowledgments:** Supported by the **National HPC Supporting Program by NIPA, Jincheon and partly by AICA, Gwangju**, providing Graphcore IPU compute resources.  **Elice Group Inc, Seoul** kindly has been providing Rebellions NPU infrastructure that includes ATOM and ATOM-Plus NPUs for inference evaluation.

