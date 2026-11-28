# Teste de carga

Cenários do Locust para as rotas de leitura. Resultados e análise em
[docs/desempenho.md](../../docs/desempenho.md).

| Tag | Rota | Observação |
|---|---|---|
| `similares-frio` | `GET /images/{id}/similares` | Redis limpo, cada id pedido uma vez: sempre cache miss (KNN no HNSW) |
| `similares-quente` | `GET /images/{id}/similares` | 50 ids repetidos: quase sempre cache hit |
| `texto` | `GET /search-text?q=...` | 14 consultas em português, com token; o vetor de cada uma fica no Redis |
| `clusters` | `GET /clusters` | Categorias da execução ativa |
| `clusters-imagens` | `GET /clusters/{id}/images?limit=20` | Cluster aleatório da execução ativa |

## Preparação

```bash
docker compose up -d
make migrate
make importar PASTA=assets    # imagens no banco
make clusterizar              # execução ativa para as rotas de clusters
```

## Subir a API apontando para o JWKS do Locust

O `locustfile.py` serve um JWKS na porta 4599 (`CARGA_PORTA_JWKS`) e assina os tokens com uma chave
fixa que só vale para o issuer `http://carga.local`. A API precisa subir com:

```bash
AUTH_JWKS_URL=http://127.0.0.1:4599/api/auth/jwks AUTH_ISSUER=http://carga.local \
  uv run uvicorn app.main:app --port 8000 --workers 1 --loop asyncio:SelectorEventLoop
```

- Sem `fastapi dev`: o reload e os logs por requisição distorcem a medição.
- `--loop asyncio:SelectorEventLoop` é necessário no Windows: o psycopg async não roda no
  `ProactorEventLoop`, que é o padrão do uvicorn com um processo só. No Linux não faz diferença.
- Para comparar 1 e 2 processos, troque `--workers`. Cada processo carrega o CLIP e o tradutor.

## Rodar

```bash
uv run python scripts/carga/rodar.py --usuarios 20 --duracao 30
```

Imprime uma tabela Markdown com requisições, falhas, req/s, p50, p95 e p99 de cada cenário. O
cenário frio limpa o Redis (`FLUSHDB` no `REDIS_URL`): rode só com o Redis de desenvolvimento.
Com 3.923 imagens no banco, o cenário frio só é frio de verdade se fizer menos de 3.923
requisições; acima disso os ids se repetem.

Um cenário isolado, com a interface web do Locust em http://localhost:8089:

```bash
uv run locust -f scripts/carga/locustfile.py --host http://127.0.0.1:8000 --tags texto
```
