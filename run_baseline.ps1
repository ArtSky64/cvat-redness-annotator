$env:TEMP = 'D:\cvat\.tmp'
$env:TMP = 'D:\cvat\.tmp'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
& 'D:\cvat\.venv\Scripts\python.exe' 'D:\cvat\train_pores.py' `
  --data-dir 'D:\cvat\dataset_pores_547_clean' `
  --arch Unet `
  --encoder resnet34 `
  --run-name clean_baseline_resnet34_640 `
  --img-size 640 `
  --val-size 768 `
  --epochs 25 `
  --batch-size 2 `
  --accum 4 `
  --lr 3e-4 `
  --out-dir 'D:\cvat\weights_clean' `
  --no-amp `
  --seed 42
