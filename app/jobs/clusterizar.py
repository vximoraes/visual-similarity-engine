"""
Recalcula as categorias: k-means sobre todos os embeddings, rótulo automático por zero-shot do
CLIP e troca atômica da execução ativa.

Rodar à mão: `uv run python -m app.jobs.clusterizar` (ou pela rota admin, que pede ao worker).
"""

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

import numpy as np
from sqlalchemy import func, select, text, update

from app import clip_model, clusterizacao, repository
from app.config import config
from app.db import Sessao, rodar
from app.models import Cluster, EmbeddingImagem, ExecucaoClusterizacao

log = logging.getLogger(__name__)

# Trava do Postgres: só uma clusterização por vez, mesmo com várias réplicas do worker
TRAVA_CLUSTERIZACAO = 7_310_001


async def precisa_recalcular() -> bool:
    """Evita refazer o k-means quando nada mudou desde a última execução ativa"""
    async with Sessao() as sessao:
        ativa = await repository.execucao_ativa(sessao)
        if ativa is None or ativa.ativado_em is None:
            return True
        total, ultima = (
            await sessao.execute(select(func.count(), func.max(EmbeddingImagem.atualizado_em)))
        ).one()
    return bool(total != ativa.amostras or (ultima and ultima > ativa.ativado_em))


def deve_pedir(novas: int, horas: float | None, a_cada: int, intervalo_horas: float) -> bool:
    if novas == 0:
        return False
    return novas >= a_cada or (horas is not None and horas >= intervalo_horas)


class PedidoAutomatico:
    def __init__(self, publicar: Callable[[], Awaitable[None]]) -> None:
        self.publicar = publicar
        self.ultimo: tuple[uuid.UUID | None, datetime] | None = None

    async def verificar(self) -> bool:
        async with Sessao() as sessao:
            ativa = await repository.execucao_ativa(sessao)
            desde = ativa.ativado_em if ativa else None
            novas = await repository.contar_novas(sessao, desde)
        execucao_id = ativa.id if ativa else None
        agora = datetime.now(UTC)
        intervalo = config().clusterizar_intervalo_horas
        if (
            self.ultimo is not None
            and self.ultimo[0] == execucao_id
            and agora - self.ultimo[1] < timedelta(hours=intervalo)
        ):
            return False
        horas = (agora - desde).total_seconds() / 3600 if desde else None
        if not deve_pedir(novas, horas, config().clusterizar_a_cada_imagens, intervalo):
            return False
        await self.publicar()
        self.ultimo = (execucao_id, agora)
        log.info("Recálculo das categorias pedido: %d imagens novas", novas)
        return True


async def executar(forcar: bool = False) -> uuid.UUID | None:
    if not forcar and not await precisa_recalcular():
        log.info("Clusterização ignorada: nenhuma imagem nova desde a última")
        return None

    async with Sessao() as sessao, sessao.begin():
        if not await sessao.scalar(
            text("select pg_try_advisory_xact_lock(:t)"), {"t": TRAVA_CLUSTERIZACAO}
        ):
            log.info("Clusterização ignorada: outra já está rodando")
            return None

        ids, vetores = await repository.todos_embeddings(sessao)
        modelo = clip_model.carregar()
        execucao_id = await repository.criar_execucao(sessao, modelo.nome, len(ids))

        try:
            resultado = await asyncio.to_thread(
                clusterizacao.clusterizar, vetores, config().k_min, config().k_max
            )
        except clusterizacao.AmostrasInsuficientes as erro:
            await sessao.execute(
                update(ExecucaoClusterizacao)
                .where(ExecucaoClusterizacao.id == execucao_id)
                .values(status="falhou", motivo_falha=str(erro))
            )
            log.warning("Clusterização não executada: %s", erro)
            return execucao_id

        vetores_vocabulario = await asyncio.to_thread(
            clusterizacao.vetores_do_vocabulario, modelo.codificar_textos
        )
        rotulos = clusterizacao.rotular(
            vetores, resultado.rotulos, resultado.k, vetores_vocabulario
        )

        clusters: list[Cluster] = []
        for indice in range(resultado.k):
            membros = np.flatnonzero(resultado.rotulos == indice)
            representativa = (
                ids[membros[resultado.distancias[membros].argmin()]] if len(membros) else None
            )
            clusters.append(
                Cluster(
                    id=uuid.uuid7(),
                    execucao_id=execucao_id,
                    indice=indice,
                    centroide=resultado.centroides[indice],
                    rotulo=rotulos[indice],
                    tamanho=int(len(membros)),
                    imagem_representativa_id=representativa,
                )
            )

        atribuicoes: list[dict[str, object]] = [
            {
                "imagem_id": imagem_id,
                "cluster_id": clusters[int(resultado.rotulos[i])].id,
                "distancia_centroide": float(resultado.distancias[i]),
            }
            for i, imagem_id in enumerate(ids)
        ]
        await repository.ativar_execucao(
            sessao, execucao_id, resultado.k, resultado.silhueta, clusters, atribuicoes
        )

    log.info(
        "Clusterização %s ativa: k=%d, silhueta=%.3f, %d imagens",
        execucao_id,
        resultado.k,
        resultado.silhueta,
        len(ids),
    )
    return execucao_id


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rodar(executar(forcar=True))
