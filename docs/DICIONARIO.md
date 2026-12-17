# Onde está cada informação

A pasta de preservação mantém os caminhos do projeto. O [inventário](../catalogo/inventario.csv) é relativo à raiz dessa pasta. Nos exemplos abaixo, R significa `runs/m4_author_fixed_01` e P significa Monthly ou Quarterly.

| Caminho | Conteúdo |
|---|---|
| acervo/originais | Seis arquivos oficiais de treino, metadados e os dois testes utilizados |
| prepared/P/ids.parquet | Ordem de ID, categoria, T, C, V e cobertura por série |
| prepared/P/train.parquet | Histórico longo com unique_id, ds e y |
| prepared/P/diagnostic.parquet | Diagnóstico interno, calculado antes dos últimos H pontos do treino |
| R/P/development/seed_101 | Arquivos de uma rede. As demais sementes seguem o mesmo padrão |
| R/P/development/ensemble | Média, mediana, desvio amostral e erros nas coleções de pesos fixos |
| R/metrics/P/validation_rolling | Primeiro vetor, último vetor, trajetórias completas e erros por horizonte |
| R/metrics/P/official_test_no_refit | Avaliação oficial, erros, métodos e intervalos bootstrap |
| R/acceptance_no_refit.csv | Contagens do experimento ativo. O arquivo acceptance.csv pertence ao plano inicial |
| R/frozen_no_refit.json | Assinaturas anteriores à abertura dos alvos oficiais |

## Quatro coleções dentro de cada rede

| Pasta | Qual é a previsão? | Chave adicional |
|---|---|---|
| training_batches | Saída real antes do passo do Adam | Passo e posição no lote |
| fitted_train | Pesos finais reaplicados aos cortes de 1 até C−1 | Emissão t |
| validation_rolling | Pesos finais e janela atualizada de C até T−1 | Emissão t |
| official_test_no_refit | Uma emissão em T com os pesos de C | Emissão t = T |

Os arquivos .zst são matrizes NPZ comprimidas. Cada linha representa uma janela, com H colunas para previsões. Os .json vizinhos informam SHA-256, bytes e linhas. idx começa em zero e identifica a linha de ids.parquet no painel. Use a posição original antes de qualquer reordenação. O índice de tempo t começa em 1. A coluna de posição zero em pred corresponde a h = 1.

- **nx e ny** indicam as últimas nx entradas válidas e os primeiros ny alvos disponíveis. Falta de alvo aparece como NaN no erro. O horizonte completo exige ny igual a H na avaliação de ajuste ou validação.
- **center, scale, normalized e pred** guardam a transformação. A previsão original é center + scale × normalized. Na normalização, fallback 0 usa MAD, 1 usa desvio populacional e 2 usa unidade. mase representa a escala da janela usada na perda.
- **error** é y − pred. Em ensemble, as chaves são mean, median, std, mean_error e median_error. Em fitted_train, sampled marca se aquela emissão apareceu durante o treino. Não há média entre lotes sorteados de forma independente.
- **level, parts, stack, theta, before, after, back e energy** descrevem o interior da rede. A previsão original soma o centro uma vez, o nível escalado e as seis parcelas escaladas. A parte harmônica pode combinar ciclos. As entradas residuais armazenadas estão em ordem cronológica. Em fitted_train, theta e energy permitem investigar o ajuste sem armazenar todas as ativações.
- **weights/15000.pt** é o pacote final. Os demais pesos vão de 00000 a 14000 em intervalos de 1.000. resume/latest.pt guarda Adam e geradores para retomada. O notebook de inspeção usa só weights. Não carregue estados de retomada de origem desconhecida.

## Como encontrar uma série sem carregar a coleção inteira

No painel, procure o ID e sua posição i no arquivo ids.parquet. A ordem é por ID original e depois por t. O primeiro deslocamento da série em fitted_train é a soma de C−1 das séries anteriores. Na validação é a soma de V das anteriores. No teste é o próprio i. Os arquivos recebem o deslocamento da primeira linha com nove dígitos. Use blocos de 32.768 no ajuste e 8.192 na validação e no teste. Uma série pode cruzar a fronteira do arquivo. Para o treino durante a otimização, cada partição termina no passo indicado pelo nome e contém 100 lotes de 1.024 posições.

Exemplo para um acervo montado em dados, com as pastas originais. O código só abre as duas partições necessárias para o teste.

~~~python
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.leitura import unpack
base = Path("dados")
p = "Monthly"
ids = pd.read_parquet(base / "prepared" / p / "ids.parquet")
i = ids.index[ids.unique_id == "M1"].item()
nome = f"{(i // 8192) * 8192:09}.zst"
r = base / "runs/m4_author_fixed_01"
colecao = "official_test_no_refit"
pred = unpack(r / p / "development/ensemble" / colecao / nome)
obs = unpack(r / "metrics" / p / colecao / "errors" / nome)
j = i % 8192
assert pred["idx"][j] == obs["idx"][j] == i
assert pred["t"][j] == obs["t"][j] == ids.loc[i, "T"]
erro = obs["y"][j] - pred["mean"][j]
np.testing.assert_allclose(erro, obs["error"][j, 10])
print(erro)
~~~

Os arquivos oficiais congelados têm ny = 0 e erros ausentes por desenho. Os valores observados e erros posteriores ficam em metrics/P/official_test_no_refit/errors. A ordem de métodos é a de methods.json, com dez sementes, média, mediana, N1, SN e N2. O índice 10 é a média. Na validação, os erros dos membros estão nas próprias partições e os erros das referências ficam em metrics. Não cole por posição entre painéis diferentes.

## Interpretação das tabelas

- first usa t = C. last usa t = T−H. rolling usa só trajetórias completas e primeiro calcula a média das emissões em cada série. horizon inclui todos os alvos conhecidos por passo.
- F mede concentração espectral. Os quartis 1 a 4 são internos à frequência. O código 0 indica indefinido. O indicador foi calculado até T−H e pode incorporar informações indisponíveis em uma emissão anterior.
- sMAPE vale zero quando previsão e observado são ambos zero. MASE não usa epsilon. n_common indica o suporte válido para OWA. bias positivo indica subestimação média. As métricas nas unidades originais dependem da escala da série.
