## Preparação dos grafos do benchmark

O [guia em tools/README.md](tools/README.md) explica como converter os grafos
para CSR binário ponderado, reproduzir os pesos e usar os arquivos na GPU.

O código em `common/` pode ser reutilizado por diferentes implementações
de algoritmos sobre grafos para centralizar a leitura e a escrita dos
arquivos `.wcsr` de `benchmark/`. O módulo em C++ também define a
representação CSR compartilhada.

## Delta-Stepping em CUDA

`make -C GPU` gera `GPU/bin/delta-stepping-baseline-implicit` (V0) e
`GPU/bin/delta-stepping-baseline-explicit` (V1). Os alvos `implicit` e
`explicit` compilam cada versão separadamente.
[Guia de compilação e execução](GPU/README.md)

# 1. CPU
## 1.1 SEQUENCIAL DIJKSTRA

### How to execute
    gcc -O3 dijkstra.c -o dijkstra
    ./dijkstra base de dados. Ex:
        ./dijkstra ../dados/emailEu/Email-EuAll.txt
        
###  How to execute in root
    gcc -O3 ./CPU/dijkstra.c -o ./CPU/dijkstra
    
    Sobre a base:
    ./CPU/dijkstra ./dados/emailEu/Email-EuAll.txt 



# 1.2 DELTA STEPPING

### How to execute (ROOT)
    gcc -O3 ./CPU/delta_v0.c -o ./CPU/delta_v0
    ./CPU/delta_v0 ./dados/gerador/v30e120
