# Reprodução e integridade

## O que foi executado

O plano em configs/m4_author.yaml inclui duas etapas. O pesquisador adiou o reajuste. A execução registrada em resultados/no_refit.json usa somente development, com dez inicializações por painel. A rotina sem_refit emite o teste oficial com os pesos do fim do desenvolvimento. As 186 conferências em resultados/acceptance_no_refit.csv registram cobertura, modelos, partições e contagens. Elas não são comprovantes de transferência para a nuvem.

O modelo interpreta cada entrada de 2H observações por meio de três aplicações do bloco de tendência e três do harmônico. A normalização usa mediana e MAD, com desvio populacional ou unidade quando necessário. A função de perda desconsidera pares com preenchimento e janelas sem escala MASE positiva. Os pesos seguem 15.000 passos de Adam por rede. O código original de terceiros vem de um clone separado. Os adaptadores locais preservam a assinatura e a orientação das bases.

## Conferir os arquivos

O inventário possui 24.902 caminhos, totalizando 266.578.608.556 bytes. A coluna origem_hash indica o SHA-256 registrado no congelamento, no manifesto da partição ou calculado pela leitura local. O inventário cobre o acervo de origem. O pacote didático posterior tem versionamento próprio no GitHub. Ambientes virtuais, caches, histórico Git, arquivos de autenticação e bloqueios de processo ficam fora da cópia. Os CSV de origem usados estão em acervo/originais. Os dados de treino das seis frequências e os testes de Monthly e Quarterly são os únicos dados M4 necessários.

Para verificar um subconjunto restaurado, preserve os caminhos relativos. O exemplo espera que a pasta dados contenha diretamente as pastas acervo, prepared e runs, conforme o subconjunto baixado.

~~~powershell
.\.venv\Scripts\python.exe scripts/leitura.py dados --prefixo acervo/originais/
.\.venv\Scripts\python.exe scripts/leitura.py dados --prefixo runs/m4_author_fixed_01/Monthly/development/seed_101/weights/15000.pt
~~~

Sem prefixo, o script lê toda a cópia e verifica cada SHA-256. Isso exige tempo de disco. Se faltar um arquivo, o programa informa o caminho e termina com erro. A pasta de acesso rápido contém cópias com nomes curtos, listadas em [atalhos.csv](../catalogo/atalhos.csv). O notebook 06 aceita também esses nomes.

## Reproduzir as análises

1. Para repetir as análises publicadas, siga o [guia](GUIA.md). Os primeiros cinco cadernos usam apenas os dados distribuídos aqui. O sexto precisa do modelo, do código dos autores e de PyTorch.
2. Para reconstruir os CSV de demonstração, use uma cópia de trabalho do repositório e defina M4_ARCHIVE como o caminho da raiz restaurada. Execute `python scripts/exemplos.py`. Esse comando substitui somente as cópias didáticas em exemplos. Confere a igualdade entre alvos, previsões e erros.
3. Para testar os adaptadores com dados sintéticos, clone o código dos autores conforme a seção 4 do guia. Instale as dependências correspondentes ao ambiente original em uma segunda pasta virtual.

~~~powershell
uv venv --managed-python --python 3.11.15 .venv-estudo
uv pip install --python .venv-estudo/Scripts/python.exe -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match
.\.venv-estudo\Scripts\python.exe -m pytest tests -q
~~~

O ambiente registrado usou Windows, Python 3.11.15 e PyTorch 2.7.1 com CUDA 12.6. Em outra máquina, prefira os notebooks e o verificador de arquivos. O comando `python -m sem_refit run` pertence à execução assinada original e depende do manifesto, caminhos, versões, acelerador e dados preparados. O comando `python -m experiment run` inicia o plano que inclui reajuste. Nenhum dos dois é necessário para consultar os resultados. A pasta de preservação não deve ser usada como diretório de trabalho.

## Como citar o recorte

Registre a versão do GitHub, ID m4_author_fixed_01, painel, semente ou ensemble, coleção, origem e horizonte. Cite [N-BEATS](https://arxiv.org/abs/1905.10437), a [implementação original](https://github.com/ServiceNow/N-BEATS/tree/c746a4f13ffc957487e0c3279b182c3030836053) e o [M4](https://github.com/Mcompetitions/M4-methods/tree/6c1067e5a57161249b17289a565178dc7a3fb3ca). Informe que se trata de uma adaptação sem reajuste. O conjunto de teste já foi avaliado e não fornece confirmação independente para hipóteses construídas a partir dele.
