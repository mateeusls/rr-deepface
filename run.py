#!/usr/bin/env python3
"""
Identifica rostos de referência nas fotos: recebe pasta de rostos, pasta de fotos para buscar,
e salva na pasta de saída apenas as fotos onde algum rosto foi reconhecido.
"""

import argparse
import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.face_matcher import (
    DEFAULT_DETECTOR,
    DEFAULT_MODEL,
    load_reference_embeddings,
    runner_image_has_match,
)
from src.utils import copy_to_output, ensure_output_dir, list_image_paths

logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
logger = logging.getLogger(__name__)


def _process_one(
    runner_path: Path,
    reference_embeddings: list,
    threshold: float,
    model_name: str,
    detector_backend: str,
) -> tuple[Path, bool]:
    """Verifica se a foto do corredor contém algum rosto da referência. Retorna (path, is_match)."""
    is_match = runner_image_has_match(
        runner_path,
        reference_embeddings,
        threshold=threshold,
        model_name=model_name,
        detector_backend=detector_backend,
    )
    return (runner_path, is_match)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Recebe pasta de rostos e pasta de fotos para buscar; salva só as fotos com rosto reconhecido.",
    )
    parser.add_argument(
        "--rostos",
        required=True,
        metavar="DIR",
        help="Pasta com as fotos dos rostos de referência",
    )
    parser.add_argument(
        "--buscar",
        required=True,
        metavar="DIR",
        help="Pasta com as fotos onde buscar os rostos",
    )
    parser.add_argument(
        "--output",
        required=True,
        metavar="DIR",
        help="Pasta onde salvar as fotos que tiverem match",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        metavar="N",
        help="Número de fotos processadas em paralelo (padrão: 4)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        metavar="T",
        help="Limiar de distância: menor = mais rigoroso (padrão: 0.6)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=["VGG-Face", "Facenet", "Facenet512", "OpenFace", "DeepFace", "DeepID", "ArcFace", "Dlib", "SFace"],
        help="Modelo de reconhecimento (padrão: VGG-Face)",
    )
    parser.add_argument(
        "--detector",
        default=DEFAULT_DETECTOR,
        choices=["opencv", "ssd", "dlib", "retinaface", "mtcnn", "mediapipe"],
        help="Detector de faces (padrão: opencv)",
    )
    args = parser.parse_args()

    rostos_dir = Path(args.rostos)
    buscar_dir = Path(args.buscar)
    output_dir = Path(args.output)

    if not rostos_dir.is_dir():
        print(f"Erro: pasta de rostos não existe: {rostos_dir}", file=sys.stderr)
        return 1
    if not buscar_dir.is_dir():
        print(f"Erro: pasta para buscar não existe: {buscar_dir}", file=sys.stderr)
        return 1

    paths = list_image_paths(buscar_dir)
    n_total = len(paths)
    print(f"Total de fotos a buscar: {n_total}")
    if n_total == 0:
        print("Nenhuma foto na pasta para buscar. Saindo.")
        return 0

    try:
        reference_embeddings, n_face_images = load_reference_embeddings(
            rostos_dir,
            model_name=args.model,
            detector_backend=args.detector,
        )
    except (ValueError, NotADirectoryError) as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 1

    n_embeddings = len(reference_embeddings)
    print(f"Rostos de referência: {n_face_images} imagens ({n_embeddings} rostos)")

    ensure_output_dir(output_dir)
    match_count = 0
    processed_count = 0
    lock = threading.Lock()

    def on_done(future, index: int):
        nonlocal match_count, processed_count
        try:
            path, is_match = future.result()
        except Exception as e:
            with lock:
                processed_count += 1
                logger.warning("Erro na foto %s: %s", index, e)
                print(f"Processando {processed_count}/{n_total} ...")
            return
        with lock:
            processed_count += 1
            print(f"Processando {processed_count}/{n_total} ...")
            if is_match:
                match_count += 1
                dest = copy_to_output(path, output_dir)
                print(f"Match ({match_count}): {processed_count}/{n_total} -> salvo ({dest.name})")

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_index = {
            executor.submit(
                _process_one,
                path,
                reference_embeddings,
                args.threshold,
                args.model,
                args.detector,
            ): i
            for i, path in enumerate(paths, start=1)
        }
        for future in as_completed(future_to_index):
            idx = future_to_index[future]
            on_done(future, idx)

    print(f"Concluído. Matches: {match_count}. Fotos salvas em {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
