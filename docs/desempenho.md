# Desempenho

Medições que justificam os valores padrão de desempenho do `.env.example`. Três partes: inferência do
worker (`LOTE_MAX`, `TORCH_THREADS`), precisão do índice HNSW (`HNSW_EF_SEARCH`) e carga nas rotas
(número de processos da API, cache).

## Ambiente

| Item | Valor |
|---|---|
| CPU | 4 núcleos físicos, 8 lógicos, só CPU (sem GPU) |
| Sistema | Windows 11; Postgres 18 + pgvector 0.8.7, Redis e RabbitMQ no Docker Desktop |
| Software | Python 3.14, torch 2.15.0+cpu, CLIP ViT-B/32 |
| Dados | Base do professor importada (`make importar`, 3.923 imagens, [avaliacao.md](avaliacao.md)) |

É uma máquina de desenvolvimento, com o Locust, o Postgres e a API dividindo a mesma CPU. Os números
absolutos mudam no servidor; as comparações (lote A contra lote B, 1 contra 2 processos) são o que vale.
Entre execuções iguais a variação ficou perto de 10%.

## 1. Inferência do worker

`make benchmark` (`app/jobs/benchmark.py`): 256 thumbnails do conjunto real, geradas pelo mesmo
pipeline do simila-imagens e já decodificadas em memória, codificadas pelo CLIP em lotes. Mede só a
parte de CPU do `processar_lote` (sem download nem gravação). Um lote de aquecimento por combinação
fica fora da medição.

| TORCH_THREADS | LOTE_MAX | imagens/s | ms por lote (mediana) | ms por imagem | RSS máx. (MB) |
|---|---|---|---|---|---|
| 1 | 1 | 7.7 | 127 | 129.9 | 1435 |
| 1 | 8 | 8.8 | 895 | 113.6 | 1174 |
| 1 | 16 | 9.6 | 1672 | 104.2 | 1182 |
| 1 | 32 | 9.6 | 3346 | 104.2 | 1259 |
| 1 | 64 | 9.4 | 6829 | 106.4 | 1245 |
| 2 | 1 | 12.0 | 81 | 83.3 | 1258 |
| 2 | 8 | 15.1 | 535 | 66.2 | 1194 |
| 2 | 16 | 14.8 | 1068 | 67.6 | 1196 |
| 2 | 32 | 15.3 | 2086 | 65.4 | 1264 |
| 2 | 64 | 14.8 | 4336 | 67.6 | 1376 |
| 4 | 1 | 11.7 | 83 | 85.3 | 1434 |
| 4 | 8 | 15.8 | 498 | 63.2 | 1185 |
| 4 | 16 | 16.2 | 968 | 61.9 | 1190 |
| 4 | 32 | 16.6 | 1932 | 60.2 | 1258 |
| 4 | 64 | 16.5 | 3866 | 60.6 | 1370 |
| 8 | 1 | 11.9 | 76 | 83.9 | 1368 |
| 8 | 8 | 17.3 | 434 | 58.0 | 1189 |
| 8 | 16 | 17.4 | 908 | 57.5 | 1191 |
| 8 | 32 | 17.8 | 1816 | 56.0 | 1262 |
| 8 | 64 | 16.9 | 3780 | 59.3 | 1366 |

As linhas de 4 e 8 threads são de uma segunda execução, com a máquina parada: na primeira, o Docker
Desktop subiu durante a medição de 4 threads.

O processo tem ~465 MB antes do CLIP (torch importado) e ~1.380 MB com ele carregado.

**Leitura**

- **Lote**: de 1 para 8 imagens a vazão sobe 14% (1 thread) a 45% (8 threads); de 8 para 32 o ganho
  fica entre 1% e 9%, e com 64 cai (mais memória, pior uso de cache da CPU). O tempo do lote cresce linearmente: lote 16 leva
  ~1 s com 4 threads, lote 64 leva ~4 s.
- **Threads**: de 1 para 2 a vazão sobe ~55%, de 2 para 4 só ~10%, e os 8 núcleos lógicos
  (hyper-threading) acrescentam outros ~7%. O CLIP já satura a CPU com poucos threads.
- **Memória**: o lote mexe pouco na memória (~1,2 GB até 32, ~1,4 GB com 64).

**Escolhas**

| Variável | Valor | Por quê |
|---|---|---|
| `LOTE_MAX` | **16** (mantido) | Fica no platô de vazão (8 a 32) com lote de ~1 s: uma mensagem espera no máximo um lote para virar vetor. 32 ganharia ~2% e dobraria essa espera |
| `TORCH_THREADS` | **0** (mantido) | 0 deixa o padrão do torch, que é o número de núcleos físicos (4 aqui). Os núcleos lógicos ganham ~7%, mas tiram CPU da API e do Postgres quando dividem a máquina |
| `LOTE_ESPERA_MS` | **200** (mantido) | Desprezível perto do ~1 s do próprio lote. Só pesa com pouco tráfego, quando junta mensagens que chegam juntas (upload de várias fotos) |

**Para a reindexação (Arthur)**: um worker processa ~16 imagens por segundo (só CPU; download e
gravação somam pouco, ver `processar_lote`). A base de 3.923 imagens leva ~4 min; 100 mil levariam
~1 h 45 min por worker. Mais réplicas do worker dividem a fila, se houver núcleos livres.

## 2. Recall do HNSW

`make recall` (`app/jobs/recall_hnsw.py`). Com 3.923 vetores o índice aproximado é praticamente exato,
então o job gera uma base de **100 mil vetores**: os reais repetidos com ruído gaussiano (desvio 0,02
por componente) e normalizados, numa tabela `TEMP` com o mesmo índice da migração 0001 (`m = 16`,
`ef_construction = 64`). Para 200 consultas (vetores da própria base, excluídos do resultado, como em
`GET /images/{id}/similares`), compara os 30 vizinhos do HNSW com o gabarito exato calculado em numpy.

A construção do HNSW não é determinística (níveis sorteados), e o recall variou bastante entre
execuções. Abaixo, a média de 3 execuções (entre parênteses, o menor e o maior valor):

| hnsw.ef_search | recall@30 médio | consultas com recall < 0,9 | p50 (ms) | p95 (ms) |
|---|---|---|---|---|
| 40 | 0,954 (0,931 a 0,965) | 4,8% | 2,6 | 4,2 |
| 64 | 0,966 (0,949 a 0,979) | 3,5% | 2,9 | 4,6 |
| **100** | **0,984 (0,979 a 0,988)** | **1,7%** | **3,8** | **7,2** |
| 200 | 0,994 (0,993 a 0,995) | 0,7% | 5,9 | 13,9 |
| exata (sem índice) | 1,000 | 0% | 352 | 472 |

A latência é a da consulta isolada no Postgres, medida pelo cliente.

**Leitura**

- Com 100 mil vetores a busca exata leva ~350 ms; o HNSW leva 3 a 6 ms. O índice se paga.
- O recall médio esconde consultas que se perdem: com `ef_search` 40 a 100 houve consultas com recall
  **0** (os 30 vizinhos ficam num pedaço do grafo que a busca não alcança). A base sintética é um caso
  difícil para o HNSW: cada imagem vira ~25 cópias muito próximas entre si, grupos densos e separados.
  Num acervo real o recall tende a ser melhor; esta tabela é o lado pessimista.
- De 64 para 100: metade das consultas ruins some (3,5% para 1,7%) por ~1 ms a mais. De 100 para 200:
  mais 1% de recall pelo dobro do tempo.

**Escolha**: `HNSW_EF_SEARCH` de 64 para **100**. O milissegundo a mais é invisível na rota: a
requisição inteira leva 25 a 30 ms (seção 3), quase tudo fora do banco. Com acervo bem maior que 100
mil, vale medir de novo (`uv run python -m app.jobs.recall_hnsw --vetores N`).

## 3. Carga nas rotas

Scripts em [`scripts/carga/`](../scripts/carga/README.md) (Locust). Cada cenário roda sozinho por 20 s
com 20 usuários simultâneos sem pausa entre requisições (mede a vazão máxima), depois de 5 s de
aquecimento. O cenário frio limpa o Redis e pede cada imagem uma vez; o quente repete 50 imagens. A API
sobe com `uvicorn` sem reload nem log de acesso, com 3.943 vetores e a clusterização ativa (k = 10).

**1 processo** (`--workers 1`)

| Cenário | requisições | falhas | req/s | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---|---|---|---|---|
| similares (frio) | 3345 | 0 | 165,2 | 120 | 160 | 220 |
| similares (quente) | 16288 | 0 | 805,8 | 23 | 33 | 47 |
| search-text | 3955 | 0 | 195,5 | 97 | 130 | 190 |
| clusters | 3676 | 0 | 181,8 | 100 | 170 | 230 |
| clusters/{id}/images | 3114 | 0 | 153,8 | 120 | 200 | 280 |

**2 processos** (`--workers 2`)

| Cenário | requisições | falhas | req/s | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---|---|---|---|---|
| similares (frio) | 2299 | 0 | 224,2 | 82 | 140 | 220 |
| similares (quente) | 17343 | 0 | 857,9 | 18 | 26 | 38 |
| search-text | 5163 | 0 | 255,2 | 72 | 120 | 170 |
| clusters | 5057 | 0 | 249,2 | 74 | 110 | 170 |
| clusters/{id}/images | 4586 | 0 | 226,5 | 89 | 130 | 170 |

O frio com 2 processos rodou 10 s: em 20 s passaria das 3.943 imagens e repetiria ids já em cache.

**Memória**: cada processo da API tem ~1,45 GB (CLIP + tradutor da busca por texto). Com 2 processos,
~2,9 GB.

**Onde está o gargalo**: com 1 processo, toda rota que vai ao banco para em 150 a 200 req/s, inclusive
`GET /clusters`, que é uma consulta trivial. Com 5 usuários já dava ~170 req/s; com 20, a vazão é a
mesma e só a latência sobe. Durante a carga o processo da API ficou em **96% de CPU (um núcleo cheio)**
e o Postgres em 23%. O limite é o custo em Python de cada requisição (FastAPI, Pydantic, SQLAlchemy) num
event loop só; não é o banco, o HNSW nem o pool de conexões. A busca no HNSW em si leva ~3 ms
(seção 2).

O cache quente (só Redis) chega a ~800 req/s, mas ali o limite já é o próprio Locust (um processo, um
núcleo): com 2 processos da API o número quase não muda.

**Escolhas**

| Ponto | Valor | Por quê |
|---|---|---|
| Processos da API | **2 em produção**, se houver ~3 GB livres (`WEB_CONCURRENCY=2`, lido pelo uvicorn do `fastapi run`) | +31% a +47% de vazão nas rotas com banco e latência menor. Cada processo a mais custa ~1,45 GB; não dobra porque aqui Locust, Postgres e API dividem 4 núcleos |
| Pool do SQLAlchemy | `pool_size=5, max_overflow=5` (mantido) | Um processo com a CPU cheia não chega a usar 10 conexões; com 2 processos são 20 no máximo, bem abaixo do `max_connections` (100) do Postgres |
| `CACHE_TTL_SIMILARES` | **300** (mantido) | Hit é ~5x mais rápido que miss (p50 23 ms contra 120 ms). O vetor da própria imagem já invalida a chave; o TTL só limita quanto tempo uma imagem nova demora para aparecer como vizinha das antigas. 5 min é aceitável para um feed |
| `CACHE_TTL_TEXTO` | **86400** (mantido) | O vetor de um texto só muda se mudar o modelo, o que exige reprocessar tudo de qualquer forma. A primeira busca de cada texto paga tradução e CLIP (~113 ms, [pendencias.md](pendencias.md)) |

## Como reproduzir

```bash
docker compose up -d && make migrate
make importar PASTA=assets && make clusterizar
make benchmark PASTA=assets          # seção 1 (~15 min)
make recall                          # seção 2 (~2 min por execução)
# seção 3: ver scripts/carga/README.md
```

Os testes (`make test`) limpam as tabelas: depois deles, rode `make importar` e `make clusterizar` de
novo antes de medir.

No Windows os pontos de entrada usam o `SelectorEventLoop` (`app.db.rodar`), porque o psycopg async não
roda no `ProactorEventLoop`, que é o padrão lá.
