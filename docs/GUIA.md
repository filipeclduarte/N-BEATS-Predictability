# Guia do grupo de pesquisa

**Objetivo da primeira sessão** — conferir uma previsão, calcular o erro e localizar o momento em que esse erro ficou disponível. Comece com M1. Repita com Q1 quando quiser ver o caso de validação curta.

## 1. Comece sem instalar programas

Abra [a primeira trajetória de teste de M1](../exemplos/M1_teste.csv) no GitHub. Cada linha representa um passo futuro da mesma previsão. Leia a primeira linha.

| Coluna | Valor aproximado | Interpretação |
|---|---:|---|
| t | 469 | Última observação conhecida na emissão |
| h | 1 | Primeiro mês previsto |
| ds | 470 | Posição do alvo, obtida por t + h |
| y | 8.720,00 | Valor observado depois da emissão |
| media | 7.650,41 | Média das dez previsões |
| erro | +1.069,59 | O modelo subestimou o observado |

Subtraia a média do observado. Na [primeira linha de Q1](../exemplos/Q1_teste.csv), o erro é −93,41, indicando superestimação. Os cálculos usam os números completos do CSV. A apresentação acima arredonda para facilitar a leitura.

![Exemplo mensal com todas as redes](previsao_M1.png)

**Leia o desenho.** Em M1, as primeiras 415 observações entraram no ajuste. As 54 seguintes compõem a validação. A rede prevê 18 passos por vez. Em 469, usa os últimos 36 meses observados para prever 470 a 487. As dez redes mantêm os pesos aprendidos até 415. Os índices representam posições dentro da série, sem datas compartilhadas entre IDs.

| Exemplo | Até onde treinou (C) | Último valor disponível (T) | Validação (V) | Horizonte (H) |
|---|---:|---:|---:|---:|
| M1 | 415 | 469 | 54 | 18 |
| Q1 | 17 | 25 | 8 | 8 |

**Pergunta para o grupo** — Em Q1, quantas emissões de validação têm os oito alvos observados? Uma, em 17. A primeira e a última trajetória completa coincidem. Na emissão 24, só o primeiro passo pertence à validação.

## 2. Execute os cinco primeiros notebooks

Baixe o ZIP pelo botão **Code → Download ZIP** do repositório público e extraia em uma pasta de trabalho. Também é possível usar Git. O ambiente de leitura requer Python 3.11. Os exemplos usam PowerShell com o utilitário uv instalado. Execute na pasta que contém leitura.txt.

~~~powershell
uv venv --managed-python --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r leitura.txt
.\.venv\Scripts\python.exe -m jupyterlab
~~~

No navegador do JupyterLab, abra a pasta notebooks. Selecione o arquivo e use **Run → Run All Cells**. Se preferir VS Code, selecione como kernel o Python da pasta .venv. Para Linux e macOS, o executável fica em .venv/bin/python.

| Ordem | Pergunta | O que conferir |
|---|---|---|
| [01](../notebooks/01_dados.ipynb) | O que a rede conhecia? | Os cortes e o gráfico da série |
| [02](../notebooks/02_previsoes.ipynb) | Como combinar as redes? | A média, a mediana e o desvio entre sementes |
| [03](../notebooks/03_erros.ipynb) | O que já podia ser avaliado? | A queda na quantidade de erros ao aumentar h |
| [04](../notebooks/04_blocos.ipynb) | Como a rede chegou ao valor? | A soma do nível e das seis contribuições da semente 101 |
| [05](../notebooks/05_previsibilidade.ipynb) | O ganho varia entre grupos? | OWA dos quartis dentro da frequência e bootstrap do painel |

Troque `serie = 'M1'` por `serie = 'Q1'` na primeira célula e execute tudo novamente. Use uma cópia do notebook para registrar seus próprios resultados.

## 3. Escolha os dados certos

- **Estudar o ajuste** — use fitted_train. O modelo já teve acesso ao futuro dessas janelas durante o treino global. Os resíduos descrevem ajuste retrospectivo.
- **Estudar erros futuros ao longo da validação** — use validation_rolling. Mantenha h fixo. Um erro da emissão t só pode ser usado quando a posição t+h for observada. As trajetórias consecutivas se sobrepõem.
- **Revisar os números finais** — abra [Monthly](../resultados/Monthly/official_test_no_refit/test.csv) ou [Quarterly](../resultados/Quarterly/official_test_no_refit/test.csv). Filtre quartile igual a all. A linha mean mede a previsão média. A linha member_average calcula a média das métricas individuais. São operações diferentes.
- **Analisar uma série qualquer** — obtenha apenas o Parquet necessário na [pasta de acesso rápido](https://drive.google.com/drive/folders/1vBCOiDxEUaKffoSbsr5tiggh2qJ2WARa). Os nomes terminam em first, last, rolling ou test. Esses arquivos contêm métricas por ID, não as trajetórias brutas. Para localizar previsões ponto a ponto, veja o [dicionário](DICIONARIO.md).

Exemplo para conferir os resultados de uma série específica. Crie a pasta dados na raiz do repositório, salve nela Monthly_test.parquet e execute a célula a partir da raiz.

~~~python
import pandas as pd
tabela = pd.read_parquet("dados/Monthly_test.parquet")
print(tabela.loc[tabela.unique_id == "M1", ["unique_id", "mean_MASE", "mean_sMAPE"]])
~~~

A sMAPE é percentual. MASE e RMSSE usam escalas históricas sazonais. O OWA compara as médias macro à referência Naïve 2. OWA menor que 1 favorece o método no painel considerado. O bootstrap informa o ganho da média em OWA, definido por referência menos média. Os limites de 2,5% e 97,5% usam 2.000 sorteios de IDs com reposição, mantendo os passos juntos.

**Cuidado científico** — o teste já foi usado na avaliação. Não o utilize para escolher sementes, atributos, cortes ou corretores. Para uma análise prospectiva, recalcule todo descritor com o histórico que existia na emissão. Não interprete os dois exemplos como uma amostra representativa do desempenho.

## 4. Abra o modelo da semente 101 em CPU

Esta parte é opcional. Baixe Monthly_101_15000.pt ou Quarterly_101_15000.pt da [pasta de acesso rápido](https://drive.google.com/drive/folders/1vBCOiDxEUaKffoSbsr5tiggh2qJ2WARa) e coloque em dados, sem renomear. Feche o JupyterLab antes de atualizar o ambiente. Execute na raiz do repositório.

~~~powershell
git clone https://github.com/ServiceNow/N-BEATS.git vendor/N-BEATS
git -C vendor/N-BEATS checkout c746a4f13ffc957487e0c3279b182c3030836053
uv pip install --python .venv/Scripts/python.exe gin-config==0.5.0 pyyaml psutil
uv pip install --python .venv/Scripts/python.exe torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m jupyterlab
~~~

Abra [06 · Modelo em CPU](../notebooks/06_modelo_cpu.ipynb). O notebook confere o SHA-256 antes de carregar os pesos e compara a emissão com o arquivo original. Pequenas diferenças numéricas podem ocorrer ao mudar dispositivo e tamanho de lote. Na conferência local dos exemplos, a diferença máxima foi inferior a 0,002 unidade.

## 5. Registre sua contribuição

1. Identifique a pergunta, o painel, a coleção, o método e o horizonte.
2. Anote o commit do repositório e o caminho dos arquivos consultados. Registre as exclusões e os valores ausentes.
3. Separe resultados derivados dos arquivos originais. Se usar Git, abra uma branch e solicite revisão com um pull request.
4. A leitura do GitHub é pública. Para acessar os arquivos restritos do Drive, solicite acesso ao responsável pelo acervo.

**Se algo falhar** — confira o kernel, o diretório e o nome do arquivo. Em caso de hash divergente, obtenha outra cópia do mesmo arquivo antes de continuar. Para abrir uma partição .zst, baixe também o .json com o mesmo nome.
