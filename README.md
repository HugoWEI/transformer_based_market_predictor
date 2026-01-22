# DeepLOB++: Transformer models for FI-2010 Limit Order Book mid-price movement prediction

This repository implements a clean, reproducible pipeline for **3-class mid-price movement forecasting** from **limit order book (LOB)** data on the **FI-2010** benchmark dataset:
- strong baselines (logreg, MLP)
- deep baselines (DeepLOB-style CNN/sequence)
- Transformer encoder models
- rigorous evaluation (no leakage, time splits)
- (optional) calibration / uncertainty analysis

Goal: build an end-to-end ML project that is **finance-relevant**, **experiment-driven**, and **interview-ready**.

---

## Dataset (FI-2010)

We use the benchmark dataset introduced for mid-price forecasting from LOB data with ML methods.

**Important format detail (this repo supports the official normalized `.txt` format):**
- Each fold file is a **149 × N** matrix stored as text.
- **Rows 1–144**: features (LOB representation).
- **Rows 145–149**: labels for **5 classification horizons**.
- Labels are encoded as:
  - **1 = up-movement**
  - **2 = stationary**
  - **3 = down-movement**

The dataset is provided with:
- **Auction** vs **NoAuction**
- normalization: **z-score**, min-max, decimal precision
- anchored cross-validation folds **CF_1 .. CF_9**
  - CF_1: 1 day train / 1 day test
  - CF_2: 2 days train / 1 day test
  - ...
  - CF_9: 9 days train / 1 day test

This repo currently focuses on:
- `NoAuction` + `ZScore` (default)
- fold `CF_1` (default) and can be extended to more folds

---

## Task

For a chosen horizon `h ∈ {1..5}`:
- input: a rolling **window** of LOB features of length `T` (default `T=100`)
- output: one of 3 classes: `{up, stationary, down}`

We convert labels from `{1,2,3}` to `{0,1,2}` for PyTorch training.

---

## Repo structure

