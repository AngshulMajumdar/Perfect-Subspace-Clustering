# Subspace Clustering Benchmark Pack

Includes:
- **Ours**: Grassmannian projected-energy alternating clustering
- **SSC-kNN proxy**
- **SSC-Lasso** (small datasets)
- **LRR-ridge proxy** (practical LRR-style baseline)

Demo datasets (scikit-learn, mostly UCI-origin):
- Iris
- Wine
- Breast Cancer
- Digits (optional subset)

## Quick start
```bash
pip install -r requirements.txt
python demo_run.py --datasets iris wine breast_cancer --methods ssc_knn lrr_ridge ours
```

For SSC-Lasso (small only):
```bash
python demo_with_ssc_lasso.py
```
