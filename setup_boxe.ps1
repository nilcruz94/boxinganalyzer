$root = "C:\Users\Neto\Desktop\Projetos\Em uso\boxe"

$folders = @(
    "configs",
    "data\raw\videos",
    "data\raw\annotations",
    "data\interim\frames",
    "data\interim\tracked",
    "data\interim\poses",
    "data\processed\features",
    "data\processed\sequences",
    "data\processed\datasets",
    "data\outputs\annotated_videos",
    "data\outputs\reports",
    "data\outputs\csv",
    "data\outputs\debug",
    "models\detection",
    "models\pose",
    "models\action",
    "models\checkpoints",
    "notebooks",
    "scripts",
    "src",
    "src\core",
    "src\io",
    "src\detection",
    "src\pose",
    "src\features",
    "src\actions",
    "src\training",
    "src\inference",
    "src\evaluation",
    "src\api",
    "src\visualization",
    "tests",
    "docs"
)

$files = @(
    "README.md",
    ".gitignore",
    ".env.example",
    "requirements.txt",
    "pyproject.toml",

    "configs\base.yaml",
    "configs\dev.yaml",
    "configs\model_detection.yaml",
    "configs\model_pose.yaml",
    "configs\model_action.yaml",
    "configs\labels.yaml",

    "notebooks\01_exploracao.ipynb",
    "notebooks\02_pose_debug.ipynb",
    "notebooks\03_features.ipynb",
    "notebooks\04_avaliacao_modelo.ipynb",

    "scripts\extract_frames.py",
    "scripts\run_tracking.py",
    "scripts\run_pose.py",
    "scripts\build_features.py",
    "scripts\build_dataset.py",
    "scripts\train_action_model.py",
    "scripts\evaluate_action_model.py",
    "scripts\infer_video.py",
    "scripts\export_report.py",

    "src\__init__.py",

    "src\core\__init__.py",
    "src\core\config.py",
    "src\core\logger.py",
    "src\core\paths.py",
    "src\core\utils.py",

    "src\io\__init__.py",
    "src\io\video_reader.py",
    "src\io\video_writer.py",
    "src\io\annotation_loader.py",
    "src\io\serializers.py",

    "src\detection\__init__.py",
    "src\detection\detector.py",
    "src\detection\tracker.py",
    "src\detection\fighter_assignment.py",

    "src\pose\__init__.py",
    "src\pose\pose_estimator.py",
    "src\pose\pose_postprocess.py",
    "src\pose\landmarks.py",

    "src\features\__init__.py",
    "src\features\kinematics.py",
    "src\features\distances.py",
    "src\features\angles.py",
    "src\features\temporal_windows.py",
    "src\features\feature_builder.py",

    "src\actions\__init__.py",
    "src\actions\taxonomy.py",
    "src\actions\heuristics.py",
    "src\actions\label_encoder.py",
    "src\actions\event_postprocess.py",

    "src\training\__init__.py",
    "src\training\dataset.py",
    "src\training\datamodule.py",
    "src\training\model.py",
    "src\training\loss.py",
    "src\training\trainer.py",
    "src\training\metrics.py",

    "src\inference\__init__.py",
    "src\inference\pipeline.py",
    "src\inference\event_detector.py",
    "src\inference\summarizer.py",

    "src\evaluation\__init__.py",
    "src\evaluation\evaluate.py",
    "src\evaluation\confusion.py",
    "src\evaluation\error_analysis.py",

    "src\api\__init__.py",
    "src\api\main.py",
    "src\api\schemas.py",
    "src\api\routes_videos.py",
    "src\api\services.py",

    "src\visualization\__init__.py",
    "src\visualization\overlays.py",
    "src\visualization\timeline.py",
    "src\visualization\charts.py",

    "tests\test_features.py",
    "tests\test_taxonomy.py",
    "tests\test_pipeline.py",
    "tests\test_event_postprocess.py",

    "docs\arquitetura.md",
    "docs\dataset.md",
    "docs\rotulagem.md",
    "docs\roadmap.md"
)

foreach ($folder in $folders) {
    $fullPath = Join-Path $root $folder
    New-Item -ItemType Directory -Path $fullPath -Force | Out-Null
}

foreach ($file in $files) {
    $fullPath = Join-Path $root $file
    $parent = Split-Path $fullPath -Parent
    if (!(Test-Path $parent)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    if (!(Test-Path $fullPath)) {
        New-Item -ItemType File -Path $fullPath -Force | Out-Null
    }
}

Set-Content -Path (Join-Path $root "requirements.txt") -Value @"
opencv-python
ultralytics
mediapipe
torch
torchvision
numpy
pandas
scikit-learn
matplotlib
fastapi
uvicorn
python-dotenv
pyyaml
tqdm
"@

Set-Content -Path (Join-Path $root ".gitignore") -Value @"
__pycache__/
*.pyc
*.pyo
*.pyd
.venv/
venv/
env/
.env
.ipynb_checkpoints/
data/interim/
data/processed/
data/outputs/
models/checkpoints/
.idea/
.vscode/
"@

Set-Content -Path (Join-Path $root ".env.example") -Value @"
APP_ENV=dev
DEBUG=true
PROJECT_NAME=boxe-ai
DATA_DIR=data
MODELS_DIR=models
OUTPUT_DIR=data/outputs
"@

Set-Content -Path (Join-Path $root "README.md") -Value @"
# boxe-ai

Projeto para análise de vídeos de boxe com foco em:
- detecção e tracking de lutadores
- pose estimation
- extração de features
- classificação de ações como jab, cross, hook, slip e duck
- geração de relatórios e vídeos anotados
"@

Set-Content -Path (Join-Path $root "pyproject.toml") -Value @"
[tool.black]
line-length = 100

[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
"@

Set-Content -Path (Join-Path $root "configs\labels.yaml") -Value @"
actions:
  - jab
  - cross
  - hook
  - slip
  - duck
  - no_action
"@

Set-Content -Path (Join-Path $root "configs\base.yaml") -Value @"
project_name: boxe-ai
fps_target: 30
confidence_threshold: 0.5
output_dir: data/outputs
"@

Set-Content -Path (Join-Path $root "configs\dev.yaml") -Value @"
debug: true
save_debug_artifacts: true
"@

Set-Content -Path (Join-Path $root "configs\model_detection.yaml") -Value @"
model_name: yolo
weights_path: models/detection
confidence_threshold: 0.5
iou_threshold: 0.5
"@

Set-Content -Path (Join-Path $root "configs\model_pose.yaml") -Value @"
model_name: mediapipe_pose
min_detection_confidence: 0.5
min_tracking_confidence: 0.5
"@

Set-Content -Path (Join-Path $root "configs\model_action.yaml") -Value @"
model_name: baseline_action_model
window_size: 16
num_classes: 6
"@

Set-Content -Path (Join-Path $root "src\actions\taxonomy.py") -Value @"
ACTION_TO_ID = {
    'jab': 0,
    'cross': 1,
    'hook': 2,
    'slip': 3,
    'duck': 4,
    'no_action': 5,
}

ID_TO_ACTION = {v: k for k, v in ACTION_TO_ID.items()}
"@

Write-Host "Estrutura criada com sucesso em: $root"