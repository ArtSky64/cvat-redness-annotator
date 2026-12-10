$ErrorActionPreference = 'Stop'
$env:TEMP = 'D:\cvat\.tmp'
$env:TMP = 'D:\cvat\.tmp'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$py = 'D:\cvat\.venv\Scripts\python.exe'

Write-Output '=== STAGE 1: pretrain on external pore zones (CC0) ==='
& $py 'D:\cvat\train_pores.py' `
  --data-dir 'D:\cvat\external_pore_zones' `
  --arch Unet `
  --encoder resnet34 `
  --run-name pretrain_pore_zones_r34_640 `
  --img-size 640 `
  --val-size 640 `
  --epochs 20 `
  --batch-size 2 `
  --accum 4 `
  --lr 3e-4 `
  --out-dir 'D:\cvat\weights_external' `
  --no-amp `
  --seed 42
if ($LASTEXITCODE -ne 0) { throw "Stage 1 failed: $LASTEXITCODE" }

Write-Output '=== STAGE 2: fine-tune on dataset_pores_547_clean ==='
& $py 'D:\cvat\train_pores.py' `
  --data-dir 'D:\cvat\dataset_pores_547_clean' `
  --arch Unet `
  --encoder resnet34 `
  --run-name clean_ft_porepretrain_r34_640 `
  --init-weights 'D:\cvat\weights_external\pores_pretrain_pore_zones_r34_640.pt' `
  --img-size 640 `
  --val-size 768 `
  --epochs 25 `
  --batch-size 2 `
  --accum 4 `
  --lr 2e-4 `
  --out-dir 'D:\cvat\weights_clean' `
  --no-amp `
  --seed 42
if ($LASTEXITCODE -ne 0) { throw "Stage 2 failed: $LASTEXITCODE" }

Write-Output '=== STAGE 3: eval on held-out test ==='
& $py 'D:\cvat\eval_pores.py' `
  --data-dir 'D:\cvat\dataset_pores_547_test' `
  --checkpoints 'D:\cvat\weights_clean\pores_clean_ft_porepretrain_r34_640.pt' `
  --infer-size 768 `
  --out-json 'D:\cvat\weights_clean\eval_test_ft_porepretrain.json'

Write-Output 'PORE-PRETRAIN PIPELINE DONE'
