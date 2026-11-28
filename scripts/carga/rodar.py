"""
Roda os cenários do locustfile um de cada vez e imprime a tabela de docs/desempenho.md.

Antes de cada cenário roda um aquecimento curto, fora da medição (consultas de texto traduzidas e
vetores no Redis, conexões do pool abertas). O cenário frio não tem aquecimento: o Redis é limpo
(FLUSHDB no REDIS_URL) e cada id é pedido uma vez. Use só com o Redis de desenvolvimento.

Rodar (com a API de pé, ver README desta pasta):
    uv run python scripts/carga/rodar.py --usuarios 20 --duracao 30
"""

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import redis

LOCUSTFILE = Path(__file__).with_name("locustfile.py")
CENARIOS = ("similares-frio", "similares-quente", "texto", "clusters", "clusters-imagens")
AQUECIMENTO_S = 5


def rodar_locust(
    host: str, cenario: str, usuarios: int, duracao: int, prefixo_csv: Path | None
) -> None:
    comando = [
        sys.executable,
        "-m",
        "locust",
        "-f",
        str(LOCUSTFILE),
        "--headless",
        "--only-summary",
        "--host",
        host,
        "--tags",
        cenario,
        "-u",
        str(usuarios),
        "-r",
        str(usuarios),
        "-t",
        f"{duracao}s",
    ]
    if prefixo_csv is not None:
        comando += ["--csv", str(prefixo_csv)]
    # Falhas aparecem na coluna "falhas" da tabela; o código de saída do Locust não interessa aqui
    subprocess.run(comando, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def ler_resultado(prefixo_csv: Path) -> dict[str, str]:
    with open(f"{prefixo_csv}_stats.csv", encoding="utf-8") as arquivo:
        linhas = [linha for linha in csv.DictReader(arquivo) if linha["Name"] != "Aggregated"]
    if len(linhas) != 1:
        raise SystemExit(f"Esperava uma rota no resultado de {prefixo_csv}, veio {len(linhas)}")
    return linhas[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Cenários de carga do visual-similarity-engine")
    parser.add_argument("--host", default="http://127.0.0.1:8000")
    parser.add_argument("--usuarios", type=int, default=20)
    parser.add_argument("--duracao", type=int, default=30, help="segundos por cenário")
    parser.add_argument("--cenarios", nargs="+", default=list(CENARIOS), choices=CENARIOS)
    args = parser.parse_args()

    redis_url = os.environ.get("REDIS_URL", "redis://127.0.0.1:6380/0")
    print(
        "| Cenário | usuários | requisições | falhas | req/s | p50 (ms) | p95 (ms) | p99 (ms) |\n"
        "|---|---|---|---|---|---|---|---|",
        flush=True,
    )
    with tempfile.TemporaryDirectory() as pasta:
        for cenario in args.cenarios:
            if cenario == "similares-frio":
                redis.Redis.from_url(redis_url).flushdb()
            else:
                rodar_locust(args.host, cenario, args.usuarios, AQUECIMENTO_S, None)
            prefixo = Path(pasta) / cenario
            rodar_locust(args.host, cenario, args.usuarios, args.duracao, prefixo)
            r = ler_resultado(prefixo)
            print(
                f"| {r['Name']} | {args.usuarios} | {r['Request Count']} | {r['Failure Count']} "
                f"| {float(r['Requests/s']):.1f} | {r['50%']} | {r['95%']} | {r['99%']} |",
                flush=True,
            )


if __name__ == "__main__":
    main()
