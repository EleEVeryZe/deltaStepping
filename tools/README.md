# Como gerar a pasta `benchmark/`

A pasta `benchmark/` fica na raiz do repositório e reúne os cinco grafos
em CSR binário ponderado (`.wcsr`) usados nas execuções em CUDA. Os
arquivos preparados ocupam cerca de **9,8 GiB** no total.

## 1. Separe os arquivos de entrada

Mantenha os quatro arquivos `.graph` extraídos na mesma pasta. Para o
GAP-road, escolha o formato **Matrix Market** e extraia `GAP-road.mtx`.

| Dataset | Vértices | Arcos no CSR | Política de pesos | Fonte |
|---|---:|---:|---|---|
| `random_10m.graph` | 1.000.000 | 9.999.966 | Sintéticos, seed 2026 | [Pacote Stanford CS149][pacote] |
| `GAP-road.mtx` | 23.947.347 | 57.708.624 | Distâncias publicadas | [SuiteSparse GAP-road][gap] |
| `soc-livejournal1_68m.graph` | 4.847.571 | 68.993.773 | Sintéticos, seed 2026 | [SNAP LiveJournal][snap] e [binário Stanford CS149][pacote] |
| `rmat_200m.graph` | 33.554.432 | 199.491.925 | Sintéticos, seed 2026 | [Pacote Stanford CS149][pacote] |
| `random_500m.graph` | 50.000.000 | 499.999.944 | Sintéticos, seed 2026 | [Pacote Stanford CS149][pacote] |

## 2. Gere os cinco arquivos

Na **raiz do repositório**, execute os comandos abaixo. Ajuste os
caminhos se os arquivos estiverem em outro local. A preparação roda na
CPU e requer Bash, `make`, `sha256sum` e um compilador C++17.

```bash
TP2_DATASETS="../../tp2/code/datasets"
GAP_ROAD_MTX="dados/GAP-road/GAP-road.mtx"

make -C tools
bash tools/prepare_benchmark.sh "$TP2_DATASETS" "$GAP_ROAD_MTX" benchmark
```

O script cria `benchmark/` automaticamente, gera os pesos dos grafos
do TP2 com uma seed fixa e preserva os pesos do GAP-road. Se aparecer
`Unexpected SHA-256`, confira se a entrada corresponde à versão
registrada. [Catálogo dos arquivos de entrada](benchmark.tsv)

## 3. Confira o resultado

Ao final, `ls -lh benchmark/` deve mostrar estes cinco arquivos.

```text
benchmark/
├── GAP-road.wcsr
├── random_10m.wcsr
├── random_500m.wcsr
├── rmat_200m.wcsr
└── soc-livejournal1_68m.wcsr
```

Para executar as variantes CUDA com esses arquivos, consulte o
[guia da GPU](../GPU/README.md).

[pacote]: http://cs149.stanford.edu/cs149asstdata/all_graphs.tgz
[gap]: https://sparse.tamu.edu/GAP/GAP-road
[snap]: https://snap.stanford.edu/data/soc-LiveJournal1.html
