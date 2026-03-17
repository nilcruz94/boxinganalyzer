from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse

from src.core.paths import ensure_project_dirs
from src.inference.pipeline import process_video


def main():
    parser = argparse.ArgumentParser(description="Processa um vídeo no pipeline inicial.")
    parser.add_argument("--input", required=True, help="Caminho do vídeo de entrada")
    parser.add_argument("--output", required=True, help="Caminho do vídeo de saída")
    args = parser.parse_args()

    ensure_project_dirs()

    input_path = Path(args.input)
    output_path = Path(args.output)

    result = process_video(input_path, output_path)

    print("\nProcessamento concluído:")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()