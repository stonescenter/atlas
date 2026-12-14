# Atlas: Auxiliary Temporal Learning of Adaptive Walk Policies for Link Prediction in Dynamic Graphs

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)
![PyTorch Geometric](https://img.shields.io/badge/PyTorch_Geometric-latest-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)



</div>

<p align="center">
  <img src="./proposal-atlas.png" width="85%" alt="ATLAS Architecture">
  <br>
  <em>Figure 1. Overview of the ATLAS framework.</em>
</p>

---

# Overview

ATLAS is a multi-task framework for temporal link prediction in dynamic graphs. The main idea is to replace fixed temporal-walk transition rules with a learnable stochastic transition policy. For each trajectory \(u \rightarrow v \rightarrow x_i\), ATLAS builds a shared latent representation from structural, temporal, and trajectory information. We optimized two objectives: temporal link prediction as the primary task and the transition policy as an auxiliary task.

---

# Methodology

Atlas jointly optimizes two complementary objectives through multi-task learning.

```
L = λ_walk L_walk + λ_link L_link
```

where

- Walk Policy Loss learns a probability distribution
- Link Prediction Loss learns future interactions

## 1. The Auxiliary Walk Policy 

The first objective learns the probability distribution over candidate future nodes using a policy: 

```
π(x_i | u,v,t)
```

This auxiliary task encourages the model to understand temporal graph evolution and policy acts as an  supervision signal that regularizes the temporal encoder.

We use a target supervision signal based in exponential decay function

---

## 2. Link Prediction

The second objective predicts whether an edge will appear in the future.



---

# Installation

Clone the repository

```bash
git clone https://github.com/stonescenter/atlas.git

cd atlas
```

---

# Requirements

Create a conda env and install all dependencies from file ``env.yml``

---

# Datasets

## Download our preprocessed datasets

- Click [here](https://drive.google.com/file/d/1MNIAoA3eI5C7ysfCvmtJt1-_xz-Ggmym/view?usp=sharing) to download our preprocessed datasets.
- Or you can use `gdow 1MNIAoA3eI5C7ysfCvmtJt1-_xz-Ggmym` 
- Unzip the downloaded file
- Place all dataset files under the ./data directory

---

# Training

The aim is learn two objetives at same time.

```math
\mathcal{L}_{\mathrm{total}} = 
\lambda_{\mathrm{link}}\mathcal{L}_{\mathrm{link}}
+
\lambda_{\mathrm{walk}}\mathcal{L}_{\mathrm{walk}}.

```
1. We learn the walk policy through a supervised exponential signal q and a policy $`\pi_\theta `$: 

```math
\begin{equation}
q(x_i \mid v,t)=
\frac{
\exp(-\beta \Delta t_i)
}{
\sum_{x_j \in \mathcal{N}(v,t)}
\exp(-\beta \Delta t_j)
}
\end{equation}
```

```math
\begin{equation}
\mathcal{L}_{walk}=
-\sum_{x_i \in \mathcal{N}(v,t)}
q(x_i\mid v,t)
\log
\pi_\theta(x_i\mid u,v,t).
\end{equation}
```

```math
\begin{equation}
p_{uv} = P_\theta\left((u,v,t+\Delta t)\in E\right) = \sigma\left(g_\theta(h_{uv})\right).
\end{equation}
```

```math
\begin{equation}
\mathcal{L}_{link}=
-\left[
y\log P_\theta
+
(1-y)\log(1-P_\theta)
\right],
\end{equation}
```

Clean version :

```bash
python train_policy_supervised_multi-task.py \
    --dataset wikipedia \
    --epochs 20 \
    --runs 5 \
    --batch-size 64 \
```
or (in develop mode):

```bash
python train_policy_distribution_supervised.py
```

---

# Evaluation

Evaluate a trained model

```bash
python test_link_prediction.py --dataset wikipedia --model "bin/temporal_walk_policy_model.pt"
```

Metrics

- ROC-AUC
- Average Precision (AP)

# Citation

If you use Atlas in your research, please cite the corresponding publication (to be released).

```bibtex
@misc{atlas2026,
  title={ATLAS: Auxiliary Temporal Learning of Adaptive Walk Policies for Link Prediction in Dynamic Graphs},
  author={L. F. Steve Ataucuri Cruz, Andrade Lopes Alneu},
  year={2026},
  note={PhD Research Project},
}
```

# License

MIT License and creative commons

---

## Acknowledgements

This repository contains the implementation developed during my PhD research on Temporal Graph Representation Learning. The project investigates how learning temporal transition policies can improve representation learning and temporal link prediction in evolving networks.
