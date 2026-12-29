---
tags:
- mnist
- numpy
- map-elites
- genetic-programming
---
# Fooling Images

Evolving images that a digit classifier is 99% sure are digits, even though they don't look like any.
The network and the evolution code are written from scratch in NumPy.

Write-up: https://lebelo-portfolio.static.hf.space/projects/genetic-programming/

## Run it
```
pip install -r requirements.txt
python e1.py
python e2.py
python e2_analysis.py
python e3.py
```
- `e1.py`: direct pixels vs CPPN
- `e2.py`, `e2_analysis.py`: MAP-Elites vs single-target search
- `e3.py`: do the images fool a second network? (needs `e2_results.npz`)

The trained networks are in `models/`. To retrain one, run `python classifier.py --seed 1`, which downloads MNIST.