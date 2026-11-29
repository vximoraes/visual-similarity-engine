"""
Benchmark do worker: mede a inferência do CLIP nas thumbnails do conjunto real, variando o tamanho
do lote (`LOTE_MAX`) e as threads do torch (`TORCH_THREADS`). Não usa banco, fila nem rede: mede só
a parte de CPU do `processar_lote`.

As thumbnails saem do mesmo pipeline do simila-imagens (`importar.gerar_thumbnail`) e ficam em
memória antes de medir, como no worker depois do download. Cada combinação roda um lote de
aquecimento fora da medição. A memória é o maior RSS do processo lido depois de cada lote.

Rodar: `make benchmark PASTA=assets` (ou `uv run python -m app.jobs.benchmark <pasta>`).
Resultados em docs/desempenho.md.
"""

import argparse
import logging
import os
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import psutil
import torch
from PIL import Image, UnidentifiedImageError

from app import clip_model
from app.jobs.importar import gerar_thumbnail, listar_imagens

log = logging.getLogger(__name__)

LOTES = (1, 8, 16, 32, 64)
MB = 1024 * 1024


@dataclass(frozen=True)
class Medida:
    threads: int
    lote: int
    imagens_por_s: float
    ms_por_lote: float
    ms_por_imagem: float
    memoria_mb: float


def carregar_thumbnails(pasta: Path, quantidade: int) -> list[Image.Image]:
    """Amostra espalhada pelas categorias (passo fixo na lista ordenada), sem as que não abrem"""
    arquivos = listar_imagens(pasta)
    if not arquivos:
        raise SystemExit(f"Nenhuma imagem em {pasta}/<categoria>/")
    passo = max(1, len(arquivos) // quantidade)
    thumbnails: list[Image.Image] = []
    for arquivo, _ in arquivos[::passo]:
        if len(thumbnails) == quantidade:
            break
        try:
            thumbnails.append(gerar_thumbnail((pasta / arquivo).read_bytes()))
        except (UnidentifiedImageError, OSError) as erro:
            log.warning("Ignorada %s: %s", arquivo, erro)
    return thumbnails


def medir(
    modelo: clip_model.ModeloClip, thumbnails: list[Image.Image], threads: int, lote: int
) -> Medida:
    """Só lotes completos: com 256 imagens todo lote de LOTES divide o conjunto sem sobra"""
    torch.set_num_threads(threads)
    processo = psutil.Process()
    modelo.codificar_imagens(thumbnails[:lote])

    tempos: list[float] = []
    pico = processo.memory_info().rss
    for inicio in range(0, len(thumbnails) - lote + 1, lote):
        antes = time.perf_counter()
        modelo.codificar_imagens(thumbnails[inicio : inicio + lote])
        tempos.append(time.perf_counter() - antes)
        pico = max(pico, processo.memory_info().rss)

    total = sum(tempos)
    imagens = len(tempos) * lote
    return Medida(
        threads=threads,
        lote=lote,
        imagens_por_s=imagens / total,
        ms_por_lote=statistics.median(tempos) * 1000,
        ms_por_imagem=total / imagens * 1000,
        memoria_mb=pico / MB,
    )


def threads_a_testar() -> list[int]:
    """1, 2, 4, o padrão do torch (núcleos físicos) e os núcleos lógicos"""
    logicos = os.cpu_count() or 1
    return sorted({1, 2, 4, torch.get_num_threads(), logicos} - {n for n in (2, 4) if n > logicos})


def tabela_markdown(medidas: list[Medida]) -> str:
    linhas = [
        "| TORCH_THREADS | LOTE_MAX | imagens/s | ms por lote (mediana) | ms por imagem "
        "| RSS máx. (MB) |",
        "|---|---|---|---|---|---|",
    ]
    for m in medidas:
        linhas.append(
            f"| {m.threads} | {m.lote} | {m.imagens_por_s:.1f} | {m.ms_por_lote:.0f} | "
            f"{m.ms_por_imagem:.1f} | {m.memoria_mb:.0f} |"
        )
    return "\n".join(linhas)


def executar(pasta: Path, quantidade: int, threads: list[int], lotes: list[int]) -> list[Medida]:
    processo = psutil.Process()
    rss_inicial = processo.memory_info().rss / MB
    modelo = clip_model.carregar()
    rss_modelo = processo.memory_info().rss / MB
    thumbnails = carregar_thumbnails(pasta, quantidade)
    log.info(
        "%d thumbnails; RSS %.0f MB antes do CLIP, %.0f MB com ele; %d núcleos lógicos, "
        "%d físicos; torch %s",
        len(thumbnails),
        rss_inicial,
        rss_modelo,
        os.cpu_count() or 0,
        psutil.cpu_count(logical=False) or 0,
        torch.__version__,
    )
    medidas: list[Medida] = []
    for n_threads in threads:
        for lote in lotes:
            medida = medir(modelo, thumbnails, n_threads, lote)
            log.info(
                "threads=%d lote=%d: %.1f imagens/s, %.0f ms por lote, RSS %.0f MB",
                n_threads,
                lote,
                medida.imagens_por_s,
                medida.ms_por_lote,
                medida.memoria_mb,
            )
            medidas.append(medida)
    return medidas


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Imagens/s do CLIP por LOTE_MAX e TORCH_THREADS")
    parser.add_argument("pasta", type=Path, nargs="?", default=Path("assets"))
    parser.add_argument("--imagens", type=int, default=256)
    parser.add_argument("--threads", type=int, nargs="+", default=None)
    parser.add_argument("--lotes", type=int, nargs="+", default=list(LOTES))
    args = parser.parse_args()
    medidas = executar(args.pasta, args.imagens, args.threads or threads_a_testar(), args.lotes)
    print(tabela_markdown(medidas))


if __name__ == "__main__":
    main()
