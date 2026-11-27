# Caminhos mínimos em CUDA

## Compilar

Na pasta `GPU/`, compile com `make` e `nvcc`. O Makefile usa
`sm_120` (RTX 5070) por padrão.

```bash
make                 # Build all CUDA implementations
make implicit        # ./bin/delta-stepping-baseline-implicit
make explicit        # ./bin/delta-stepping-baseline-explicit
make near-far        # ./bin/near-far-baseline
make near-far-mlq    # ./bin/near-far-mlq
```

O Makefile usa o nome de cada fonte `.cu` para gerar o executável em
`GPU/bin/`.

## Executar

As quatro implementações usam os mesmos argumentos de base e o mesmo
formato de saída.

```bash
./bin/delta-stepping-baseline-implicit graph source-node delta numBlocks numThreads [--directed|--undirected] [output.txt]
./bin/delta-stepping-baseline-explicit graph source-node delta numBlocks numThreads [--directed|--undirected] [output.txt]
./bin/near-far-baseline graph source-node delta numBlocks numThreads [--directed|--undirected] [output.txt]
./bin/near-far-mlq graph source-node delta numBlocks numThreads [--directed|--undirected] [output.txt] [--max-local-rounds N] [--local-near-capacity N] [--local-far-capacity N]
```

O argumento `graph` aceita texto ou um arquivo `.wcsr` preparado conforme
o [guia de preparação do benchmark](../tools/README.md).
Para o CSR preparado, a direção é lida do cabeçalho e as flags de direção
são opcionais. Se usada, a flag precisa corresponder à direção do arquivo.

```bash
./bin/near-far-baseline ../benchmark/random_10m.wcsr 0 32 128 256 output-distances.txt
./bin/near-far-mlq ../benchmark/random_10m.wcsr 0 32 128 256 output-mlq.txt \
    --max-local-rounds 4 --local-near-capacity 256 --local-far-capacity 256
```

O MLQ usa por padrão 4 rodadas locais, 256 posições por fila Near
local e 256 posições no Far local. Use `--local-far-capacity 0` para
encaminhar o trabalho futuro diretamente ao Far global.
