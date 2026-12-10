$ErrorActionPreference = 'Stop'
$env:TEMP = 'D:\cvat\.tmp'
$env:TMP = 'D:\cvat\.tmp'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$py = 'D:\cvat\.venv\Scripts\python.exe'
$data = 'D:\cvat\dataset_pores_combined'
$out = 'D:\cvat\weights_combined'

Write-Output '=== FINE-TUNE ResNet34 on combined (547 clean + 546 additional) ==='
& $py 'D:\cvat\train_pores.py' --data-dir $data --arch Unet --encoder resnet34 --run-name combined_ft_resnet34_640 --init-weights 'D:\cvat\weights_clean\pores_clean_baseline_resnet34_640.pt' --img-size 640 --val-size 768 --epochs 15 --batch-size 2 --accum 4 --lr 1e-4 --out-dir $out --no-amp --seed 42
if ($LASTEXITCODE -ne 0) { throw "ResNet34 failed: $LASTEXITCODE" }

Write-Output '=== FINE-TUNE UNet++ on combined ==='
& $py 'D:\cvat\train_pores.py' --data-dir $data --arch UnetPlusPlus --encoder resnet34 --run-name combined_ft_unetpp_r34_640 --init-weights 'D:\cvat\weights_clean\pores_clean_unetpp_r34_640.pt' --img-size 640 --val-size 768 --epochs 15 --batch-size 2 --accum 4 --lr 1e-4 --out-dir $out --no-amp --seed 42
if ($LASTEXITCODE -ne 0) { throw "UNet++ failed: $LASTEXITCODE" }

Write-Output '=== FINE-TUNE SegFormer-B1 on combined ==='
& $py 'D:\cvat\train_pores.py' --data-dir $data --arch Segformer --encoder mit_b1 --run-name combined_ft_segformer_b1_640 --init-weights 'D:\cvat\weights_clean\pores_clean_segformer_b1_640.pt' --img-size 640 --val-size 768 --epochs 15 --batch-size 2 --accum 4 --lr 1e-4 --out-dir $out --no-amp --seed 42
if ($LASTEXITCODE -ne 0) { throw "SegFormer failed: $LASTEXITCODE" }

Write-Output '=== EVAL COMBINED ENSEMBLE ON FIXED TEST ==='
& $py 'D:\cvat\eval_pores.py' --data-dir 'D:\cvat\dataset_pores_547_test' --checkpoints "$out\pores_combined_ft_resnet34_640.pt" "$out\pores_combined_ft_unetpp_r34_640.pt" "$out\pores_combined_ft_segformer_b1_640.pt" --infer-size 768 --out-json "$out\eval_test_combined_ensemble.json"

Write-Output 'COMBINED FINE-TUNE PIPELINE DONE'
