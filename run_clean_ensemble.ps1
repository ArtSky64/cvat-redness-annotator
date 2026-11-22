$ErrorActionPreference = 'Stop'
$env:TEMP = 'D:\cvat\.tmp'
$env:TMP = 'D:\cvat\.tmp'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$py = 'D:\cvat\.venv\Scripts\python.exe'

Write-Output '=== TRAIN UNet++ ResNet34 on clean split ==='
& $py 'D:\cvat\train_pores.py' `
  --data-dir 'D:\cvat\dataset_pores_547_clean' `
  --arch UnetPlusPlus `
  --encoder resnet34 `
  --run-name clean_unetpp_r34_640 `
  --img-size 640 `
  --val-size 768 `
  --epochs 25 `
  --batch-size 2 `
  --accum 4 `
  --lr 3e-4 `
  --out-dir 'D:\cvat\weights_clean' `
  --no-amp `
  --seed 42
if ($LASTEXITCODE -ne 0) { throw "UNet++ failed: $LASTEXITCODE" }

Write-Output '=== TRAIN SegFormer MiT-B1 on clean split ==='
& $py 'D:\cvat\train_pores.py' `
  --data-dir 'D:\cvat\dataset_pores_547_clean' `
  --arch Segformer `
  --encoder mit_b1 `
  --run-name clean_segformer_b1_640 `
  --img-size 640 `
  --val-size 768 `
  --epochs 25 `
  --batch-size 2 `
  --accum 4 `
  --lr 3e-4 `
  --out-dir 'D:\cvat\weights_clean' `
  --no-amp `
  --seed 42
if ($LASTEXITCODE -ne 0) { throw "SegFormer failed: $LASTEXITCODE" }

Write-Output '=== EVAL HONEST ENSEMBLE ==='
& $py 'D:\cvat\eval_pores.py' `
  --data-dir 'D:\cvat\dataset_pores_547_test' `
  --checkpoints 'D:\cvat\weights_clean\pores_clean_baseline_resnet34_640.pt' 'D:\cvat\weights_clean\pores_clean_unetpp_r34_640.pt' 'D:\cvat\weights_clean\pores_clean_segformer_b1_640.pt' `
  --infer-size 768 `
  --out-json 'D:\cvat\weights_clean\eval_test_clean_ensemble.json'

Write-Output 'CLEAN ENSEMBLE PIPELINE DONE'
