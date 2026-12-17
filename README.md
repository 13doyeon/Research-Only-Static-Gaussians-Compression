<h2 align="center">4D Gaussian Splatting Compression Only Static Gaussians</h2>

## Training

Run command:
```shell
python train.py --configpath configs/<some config name>.json --model_path <some output folder>  --source_path <path to dataset>
```

## Evaluation

Run command:
```shell
python render.py --model_path <path to trained model>  --source_path <path to dataset> --save_img
```

## Acknowledgements

This codebase builds upon several excellent open-source projects. We thank the authors of [EGGS](https://github.com/Ingyu-Jeong/EGGS) and [Ex4DGS](https://github.com/juno181/Ex4DGS) for releasing their codebases, upon which our implementation is built and adapted.
