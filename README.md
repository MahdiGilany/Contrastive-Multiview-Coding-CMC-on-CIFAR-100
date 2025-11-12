# Contrastive Multiview Coding on CIFAR-100

## 1. Project Overview
This project reproduces a simplified version of the **Contrastive Multiview Coding (CMC)** hypothesis — that adding more sensory views during pretraining improves the learned representations, making them more powerful and view-invariant.  

In this setup, we simulate different “sensors” by applying **fixed random augmentations** to CIFAR-100 images, representing four distinct synthetic views.  
We then show that **adding more views** during CMC pretraining leads to improved **linear-probe classification accuracy** on the anchor view.

---

## 2. Experiment Summary

We used four fixed **SimCLR augmentations** as synthetic sensory views:

- Each view has **100 labeled samples** (1 per class, balanced).  
- All share a common **1000-sample unlabeled subset** for CMC pretraining.  
- Each view applies its own augmentation to both labeled and unlabeled data.

### Procedure
1. **Baseline (Lower Bound):**  
   Fine-tune a **ViT-Tiny** encoder pretrained on ImageNet (`WinKawaks/vit-tiny-patch16-224`) using only 100 labeled samples per view.  
   These form supervised baselines.

2. **CMC Pretraining:**  
   Use the fine-tuned encoders as initialization and perform **CMC pretraining** with a **core-view** strategy:  
   - View 1 is the anchor (`v₁`), and InfoNCE loss is computed against other views (`v₂`, `v₃`, `v₄`).  
   - Each view only sees its own augmented unlabeled data.  
   - We train for three setups:  
     `(v₁,v₂)`, `(v₁,v₂,v₃)`, `(v₁,v₂,v₃,v₄)`.

3. **Linear Probing:**  
   After pretraining, freeze the encoder for `v₁` and train a **linear classifier** on its 100 labeled samples.  
   Evaluate accuracy on a 5000-sample test set (or 500 for speed).

4. **Result:**  
   Accuracy increases as more sensory views are added during pretraining, confirming the CMC hypothesis.

---

## 3. Implementation Notes

- **Balanced labeled set:** one example per class.  
- **Few-shot:** only 100 samples → small absolute accuracy, but trends are consistent.  
- **Epochs:** all pretraining runs trained for **5 epochs** due to time/resource limits.  
- **LoRA adapters:** used for efficient fine-tuning of ViT encoders.  
- **Reduced test set:** inference often done on 500 samples for speed.  
- **Loss:** used **InfoNCE** instead of full NCE with memory bank — a valid approximation also noted in the paper.  
  A symmetric variant of InfoNCE was added but showed negligible change.  
- **Implementation:** core logic written manually, with code comments assisted by Copilot for speed.  
- **Notebook format:** the code is organized in a single Jupyter Notebook (`CMC_classification.ipynb`) as a quick proof-of-concept.  
  For production use, modular Python scripts and configuration files are strongly recommended.

---

## 4. Results

| Setup | Number of Views | Accuracy (Linear Probe on v₁) |
|:------|:----------------:|:-----------------------------:|
| Supervised Baseline | 1 | 1 % |
| CMC Pretrained (v₁,v₂) | 2 | 3 % |
| CMC Pretrained (v₁,v₂,v₃) | 3 | 4 % |
| CMC Pretrained (v₁,v₂,v₃,v₄) | 4 | 5 % |

Even though each encoder only sees one sample per class and is trained briefly, adding additional views consistently improves downstream accuracy.

---

## 5. Visualization

Below is the resulting plot showing the increasing accuracy trend with additional pretraining views:

![Accuracy vs Number of Views](./output.png)

The figure replicates the qualitative trend shown in the original CMC paper — as the number of pretraining views increases, both IoU (in segmentation tasks) and classification accuracy (in this experiment) improve.

---

## 6. References

- Tian, Y., Krishnan, D., & Isola, P. (2020). **Contrastive Multiview Coding.** *ECCV 2020.*  
- SimCLR augmentations: [Lightly.ai](https://github.com/lightly-ai/lightly).  
- ViT model weights: [Hugging Face – WinKawaks/vit-tiny-patch16-224](https://huggingface.co/WinKawaks/vit-tiny-patch16-224).  
- LoRA fine-tuning: [PEFT (Hugging Face)](https://github.com/huggingface/peft).

---

## 7. Quick Guide to the Notebook (`CMC_classification.ipynb`)

> The notebook is intentionally linear to rapidly test the idea. Below is a fast map so reviewers can jump to what they care about.

- **Cell: Imports & Configs**
  - Imports PyTorch, torchvision, transformers, lightly (SimCLR transforms), tqdm.
  - `@dataclass` configs: `DataConfig`, trainer configs, paths, device.

- **Cell: CIFAR-100 Sampling**
  - Downloads CIFAR-100, creates:
    - four labeled index sets (100 balanced each),
    - one shared unlabeled set (1000 indices),
    - one test set (5k indices; optional 500 subset for speed).

- **Cell: Frozen SimCLR Views**
  - Samples 4 SimCLR transforms **once**, freezes them (`FrozenSimCLRTransform`).
  - `views_by_id = {1: view_1, ..., 4: view_4}`.
  - Smoke test: visualize an image under the 4 fixed views.

- **Cell: Datasets & Loaders per View**
  - Labeled datasets for each view’s 100 samples.
  - Unlabeled dataset aligned across views for the shared 1000 samples.
  - Balanced test loader; optional flag to apply the anchor view to test.

- **Cell: ViT-Tiny Encoder**
  - `ViTTinyEncoder` with:
    - HF ViT backbone,
    - 128-D projection head (for contrastive),
    - linear classifier (for supervised/linear probe).
  - Note: uses `pixel_values=` in forward (compatibility with PEFT/LoRA).

- **Cell: Supervised Baseline Trainer**
  - `BaselineTrainer` trains/evaluates per-view baselines.
  - Options to freeze encoder, load/save checkpoints, and log results.
  - tqdm progress bars for epochs/batches.

- **Cell: Baseline Training**
  - Trains the 4 per-view baselines (each on its 100 labeled samples).
  - Saves checkpoints: `baseline_view{v}_full_view{v}.pt`.
  - Folder structure:
    ```
    checkpoints/
      baseline_view1_full_view1.pt
      baseline_view2_full_view2.pt
      ...
    ```

- **Cell: CMC Loss (Core-View InfoNCE)**
  - `CoreViewInfoNCE(temperature, symmetric=...)`:
    - Computes InfoNCE between anchor (v₁) and each other view.
    - Optional symmetric term via transpose re-use (no extra matmul).

- **Cell: CMC Pretrainer**
  - `CMCPretrainer`:
    - Loads baselines, optionally adds **LoRA** to encoder for efficiency.
    - Builds unlabeled multi-view loader (aligned indices).
    - Trains with InfoNCE; per-batch and per-epoch tqdm bars.
    - Saves checkpoints: `cmc_{name}_view{v}_k{K}.pt`.
    - (Utility cell provided to **merge LoRA** → plain weights for easy loading.)

- **Cell: CMC Runs**
  - Runs for (v₁,v₂), (v₁,v₂,v₃), (v₁,v₂,v₃,v₄).
  - Stores checkpoints per view.

- **Cell: Linear Probe**
  - Loads **view-1** encoder from each CMC run (merging LoRA if used).
  - Freezes encoder, trains a linear head on the 100 labeled samples of view-1.
  - Evaluates on test (5k or 500). Reports accuracy.
  - Folder structure:
    ```
    checkpoints/
      linearprob_post_cmc_v1v2_sym_view1.pt
      linearprob_post_cmc_v1v2v3_sym_view1.pt
      linearprob_post_cmc_v1v2v3v4_sym_view1.pt
    ```

- **Cell: Plot**
  - Builds the “accuracy vs. number of views” plot (saved as `output.png`).

---

### Notes on Organization
This notebook is a **proof-of-concept** to validate the trend quickly. **None of accuracy numbers are SOTA or optimized, rather the code ran once to get them using a laptop with GPU as available personal resource**. 
If expanded, we recommend:
- Moving trainers, datasets, and models into modules,
- YAML configs per experiment,
- A small CLI to run (baseline / pretrain / probe) pipelines and export results/plots.

---
