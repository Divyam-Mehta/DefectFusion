# MVTec AD setup

1. Download the MVTec AD dataset from the official source.
2. Extract it into:

```text
data/mvtec/
```

3. Train one category at a time.

Example:

```bash
python train_ad.py --data-root data/mvtec --category metal_nut --epochs 20
```
