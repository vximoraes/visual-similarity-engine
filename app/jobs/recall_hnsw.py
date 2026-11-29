"""
Recall do HNSW: com as ~4 mil imagens reais o índice aproximado erra pouco demais para aparecer,
então este job gera uma base maior (os vetores reais repetidos com ruído gaussiano e normalizados)
numa tabela temporária, cria o mesmo índice da migração 0001 (m=16, ef_construction=64) e compara,
para cada `hnsw.ef_search`, os vizinhos do HNSW com a busca exata.

A busca exata (gabarito) é feita em numpy, produto interno com a base inteira. A consulta é um vetor
da própria base, excluído do resultado, como em `GET /images/{id}/similares`. A tabela é `TEMP`:
some quando a conexão fecha e não toca em `embeddings_imagem`.

Precisa das imagens importadas (`make importar`). Rodar: `make recall` (ou
`uv run python -m app.jobs.recall_hnsw --vetores 100000`). Resultados em docs/desempenho.md.
"""

import argparse
import logging
import statistics
import time
from dataclasses import dataclass

import numpy as np
import psycopg
from pgvector.psycopg import register_vector_async

from app import repository
from app.clip_model import Vetores, normalizar
from app.config import config
from app.db import Sessao, rodar

log = logging.getLogger(__name__)

EF_SEARCH = (40, 64, 100, 200)
VIZINHOS = 30
TABELA = "recall_hnsw"


@dataclass(frozen=True)
class Medida:
    ef_search: int | None
    recall: float
    recall_minimo: float
    abaixo_de_90: float
    p50_ms: float
    p95_ms: float


def gerar_base(reais: Vetores, quantidade: int, ruido: float, semente: int) -> Vetores:
    """Cópias dos reais com ruído N(0, ruido) em cada componente, renormalizadas; reais primeiro"""
    gerador = np.random.default_rng(semente)
    repeticoes = -(-quantidade // len(reais))
    base = np.tile(reais, (repeticoes, 1))[:quantidade]
    base[len(reais) :] += gerador.normal(0, ruido, base[len(reais) :].shape).astype(np.float32)
    return normalizar(base)


def vizinhos_exatos(base: Vetores, consultas: list[int], k: int) -> list[set[int]]:
    """Maior produto interno = menor distância de cosseno (vetores normalizados), sem a própria"""
    similaridades = base[consultas] @ base.T
    similaridades[np.arange(len(consultas)), consultas] = -np.inf
    melhores = np.argpartition(-similaridades, k, axis=1)[:, :k]
    return [set(linha.tolist()) for linha in melhores]


def percentil(valores: list[float], p: float) -> float:
    return float(np.percentile(valores, p))


async def preparar_tabela(conexao: psycopg.AsyncConnection[tuple[int]], base: Vetores) -> None:
    await conexao.execute(f"CREATE TEMP TABLE {TABELA} (id int PRIMARY KEY, embedding vector(512))")
    async with conexao.cursor().copy(
        f"COPY {TABELA} (id, embedding) FROM STDIN WITH (FORMAT BINARY)"
    ) as copia:
        copia.set_types(["int4", "vector"])
        for i, vetor in enumerate(base):
            await copia.write_row((i, vetor))
    antes = time.perf_counter()
    # Memória para o build caber inteiro (senão o pgvector avisa e fica bem mais lento)
    await conexao.execute("SET maintenance_work_mem = '1GB'")
    await conexao.execute(
        f"CREATE INDEX ON {TABELA} USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 64)"
    )
    await conexao.execute(f"ANALYZE {TABELA}")
    log.info("Índice HNSW de %d vetores criado em %.0f s", len(base), time.perf_counter() - antes)


async def medir(
    conexao: psycopg.AsyncConnection[tuple[int]],
    base: Vetores,
    consultas: list[int],
    gabarito: list[set[int]],
    ef_search: int | None,
) -> Medida:
    """ef_search None = busca exata no Postgres (sem índice), só para comparar a latência"""
    if ef_search is None:
        await conexao.execute("SET enable_indexscan = off")
    else:
        await conexao.execute("SET enable_indexscan = on")
        await conexao.execute(f"SET hnsw.ef_search = {int(ef_search)}")
    recalls: list[float] = []
    tempos: list[float] = []
    for consulta, esperados in zip(consultas, gabarito, strict=True):
        antes = time.perf_counter()
        cursor = await conexao.execute(
            f"SELECT id FROM {TABELA} WHERE id <> %s ORDER BY embedding <=> %s LIMIT %s",
            (consulta, base[consulta], VIZINHOS),
        )
        achados = {linha[0] for linha in await cursor.fetchall()}
        tempos.append((time.perf_counter() - antes) * 1000)
        recalls.append(len(achados & esperados) / VIZINHOS)
    return Medida(
        ef_search=ef_search,
        recall=statistics.fmean(recalls),
        recall_minimo=min(recalls),
        abaixo_de_90=sum(r < 0.9 for r in recalls) / len(recalls),
        p50_ms=percentil(tempos, 50),
        p95_ms=percentil(tempos, 95),
    )


def tabela_markdown(medidas: list[Medida]) -> str:
    linhas = [
        f"| hnsw.ef_search | recall@{VIZINHOS} médio | pior consulta | consultas < 0,9 "
        "| p50 (ms) | p95 (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for m in medidas:
        nome = "exata (sem índice)" if m.ef_search is None else str(m.ef_search)
        linhas.append(
            f"| {nome} | {m.recall:.3f} | {m.recall_minimo:.3f} | {m.abaixo_de_90:.1%} "
            f"| {m.p50_ms:.1f} | {m.p95_ms:.1f} |"
        )
    return "\n".join(linhas)


async def executar(
    quantidade: int, n_consultas: int, ruido: float, ef_search: list[int], semente: int
) -> list[Medida]:
    async with Sessao() as sessao:
        _, reais = await repository.todos_embeddings(sessao)
    if len(reais) == 0:
        raise SystemExit("embeddings_imagem vazia: rode `make importar` antes")
    base = gerar_base(reais, quantidade, ruido, semente)
    consultas = np.random.default_rng(semente + 1).choice(quantidade, n_consultas, replace=False)
    lista_consultas = [int(c) for c in consultas]
    gabarito = vizinhos_exatos(base, lista_consultas, VIZINHOS)
    log.info("%d reais, base de %d vetores, %d consultas", len(reais), quantidade, n_consultas)

    async with await psycopg.AsyncConnection.connect(config().postgres_url) as conexao:
        await conexao.set_autocommit(True)
        await register_vector_async(conexao)
        await preparar_tabela(conexao, base)
        medidas = []
        for ef in [*ef_search, None]:
            await medir(conexao, base, lista_consultas[:10], gabarito[:10], ef)
            medida = await medir(conexao, base, lista_consultas, gabarito, ef)
            log.info("ef_search=%s: recall %.3f, p50 %.1f ms", ef, medida.recall, medida.p50_ms)
            medidas.append(medida)
    return medidas


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="recall@30 e latência do HNSW por ef_search")
    parser.add_argument("--vetores", type=int, default=100_000)
    parser.add_argument("--consultas", type=int, default=200)
    parser.add_argument("--ruido", type=float, default=0.02)
    parser.add_argument("--ef-search", type=int, nargs="+", default=list(EF_SEARCH))
    parser.add_argument("--semente", type=int, default=42)
    args = parser.parse_args()
    medidas = rodar(
        executar(args.vetores, args.consultas, args.ruido, args.ef_search, args.semente)
    )
    print(tabela_markdown(medidas))


if __name__ == "__main__":
    main()
