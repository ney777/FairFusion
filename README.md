# FairFusion

FairFusion aligns two neural networks by optimal transport and applies adaptive Gaussian noise before alignment and after fusion. NSGA-II selects the fusion ratio and two privacy budgets by balancing parameter overlap, AUC loss and subgroup fairness.

We are currently extending FairFusion and preparing the full implementation.

## Example

Train two MLPs on synthetic data and evaluate the five models selected from the final population. Requires Python 3.10+.

```bash
python -m pip install -r requirements.txt
python demo.py
```

Qian Chen et al., [ICDE 2024](https://doi.org/10.1109/ICDE60146.2024.00177), pp. 2231–2244.
