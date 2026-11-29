"""
Teste de carga das rotas de leitura. Cada cenário é uma tag do Locust e roda sozinho (ver
`scripts/carga/README.md` e `scripts/carga/rodar.py`).

O próprio locustfile serve um JWKS (porta CARGA_PORTA_JWKS) e assina os tokens da busca por texto: a
API sobe com AUTH_JWKS_URL apontando para ele e AUTH_ISSUER=http://carga.local. A chave é fixa e só
vale para esse issuer local; ela não serve em nenhum ambiente do grupo.

Os ids das imagens e dos clusters da execução ativa vêm do banco (`make importar` e
`make clusterizar` antes).
"""

import hashlib
import itertools
import json
import os
import random
import threading
import time
import uuid
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import jwt
import psycopg
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from locust import HttpUser, constant, events, tag, task
from locust.env import Environment

PORTA_JWKS = int(os.environ.get("CARGA_PORTA_JWKS", "4599"))
ISSUER = "http://carga.local"
KID = "carga"
POSTGRES_URL = os.environ.get("POSTGRES_URL", "postgresql://vse:vse@127.0.0.1:5435/vse")
QUENTES = 50
CONSULTAS = [
    "cachorro",
    "gato",
    "comida",
    "paisagem",
    "pássaro",
    "carro",
    "roupa",
    "macaco",
    "peixe",
    "inseto",
    "instrumento musical",
    "móveis",
    "arquitetura",
    "réptil",
]

CHAVE = Ed25519PrivateKey.from_private_bytes(hashlib.sha256(b"simila-carga-local").digest())

ids: list[uuid.UUID] = []
clusters: list[uuid.UUID] = []
_proximo_frio: Iterator[uuid.UUID] = iter(())
_trava = threading.Lock()


def servir_jwks() -> None:
    publica = json.loads(jwt.algorithms.OKPAlgorithm.to_jwk(CHAVE.public_key()))
    corpo = json.dumps({"keys": [{**publica, "kid": KID, "alg": "EdDSA", "use": "sig"}]}).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(corpo)

        def log_message(self, *args: Any) -> None:
            pass

    servidor = ThreadingHTTPServer(("127.0.0.1", PORTA_JWKS), Handler)
    threading.Thread(target=servidor.serve_forever, daemon=True).start()


def assinar() -> str:
    agora = int(time.time())
    payload: dict[str, str | int] = {"sub": str(uuid.uuid4()), "name": "Carga", "role": "user"}
    payload |= {"iss": ISSUER}
    payload |= {"aud": "simila", "iat": agora, "exp": agora + 3600}
    return jwt.encode(payload, CHAVE, algorithm="EdDSA", headers={"kid": KID})


def proximo_frio() -> uuid.UUID:
    """Cada id uma vez, em ordem aleatória: com o Redis limpo, toda requisição é cache miss"""
    with _trava:
        return next(_proximo_frio)


@events.init.add_listener  # type: ignore[untyped-decorator]
def ao_iniciar(environment: Environment, **_kwargs: Any) -> None:
    global _proximo_frio
    servir_jwks()
    with psycopg.connect(POSTGRES_URL) as conexao:
        ids.extend(linha[0] for linha in conexao.execute("select imagem_id from embeddings_imagem"))
        clusters.extend(
            linha[0]
            for linha in conexao.execute(
                "select c.id from clusters c join execucoes_clusterizacao e"
                " on e.id = c.execucao_id where e.ativa"
            )
        )
    if not ids:
        raise SystemExit("embeddings_imagem vazia: rode `make importar` antes")
    embaralhados = random.sample(ids, len(ids))
    _proximo_frio = itertools.cycle(embaralhados)


class Leitor(HttpUser):
    """Sem espera entre requisições: mede a vazão máxima com N usuários simultâneos"""

    wait_time = constant(0)

    def on_start(self) -> None:
        self.token = assinar()

    @tag("similares-frio")
    @task
    def similares_frio(self) -> None:
        self.client.get(f"/api/similar/images/{proximo_frio()}/similares", name="similares (frio)")

    @tag("similares-quente")
    @task
    def similares_quente(self) -> None:
        imagem = random.choice(ids[:QUENTES])
        self.client.get(f"/api/similar/images/{imagem}/similares", name="similares (quente)")

    @tag("texto")
    @task
    def busca_texto(self) -> None:
        self.client.get(
            "/api/similar/search-text",
            params={"q": random.choice(CONSULTAS)},
            headers={"Authorization": f"Bearer {self.token}"},
            name="search-text",
        )

    @tag("clusters")
    @task
    def listar_clusters(self) -> None:
        self.client.get("/api/similar/clusters", name="clusters")

    @tag("clusters-imagens")
    @task
    def imagens_do_cluster(self) -> None:
        self.client.get(
            f"/api/similar/clusters/{random.choice(clusters)}/images",
            params={"limit": 20},
            name="clusters/{id}/images",
        )
