# M4 · N-BEATS-I sem reajuste

**Comece por [este guia](docs/GUIA.md).** Para explorar previsões, erros e componentes de uma série real, basta o conteúdo deste repositório. Os exemplos M1 e Q1 foram extraídos dos arquivos originais. Não é preciso treinar uma rede ou baixar o acervo completo.

[Resultados](resultados/results_no_refit.md) · [Dicionário](docs/DICIONARIO.md) · [Arquivos no Drive](https://drive.google.com/drive/folders/1kEKs2T6abqUsV7ovr1OtvAiTxc5EKWwo) · [Inventário](catalogo/inventario.csv) · [Reprodução e integridade](docs/REPRODUCAO.md)

## O que foi medido

O estudo examina como o erro de previsão varia entre séries da mesma frequência. As dez redes de cada painel compartilham o mesmo desenho e diferem na inicialização e na amostragem. Em cada série, os pesos aprenderam até o corte C. Para emitir a previsão de teste em T, a janela inclui os valores de validação já observados. **Os pesos ficaram congelados desde C.**

| Painel | IDs | Horizonte | sMAPE da média | MASE da média | OWA da média | OWA da mediana |
|---|---:|---:|---:|---:|---:|---:|
| [Monthly](resultados/Monthly/official_test_no_refit/test.csv) | 48.000 | 18 meses | 12,9508% | 0,9453 | 0,8933 | 0,8919 |
| [Quarterly](resultados/Quarterly/official_test_no_refit/test.csv) | 24.000 | 8 trimestres | 11,4359% | 1,2911 | 0,9900 | 0,9841 |

O Naïve 2 tem OWA igual a 1. Valores menores são melhores. A média das previsões é o método principal definido antes do teste. No painel trimestral, o Naïve 2 teve sMAPE menor que a média das redes. O ganho em OWA não implica que toda métrica ou série tenha melhorado.

![M1, dez trajetórias, média, observado e Naïve 2](docs/previsao_M1.png)

## Percursos

| Quero… | Abrir |
|---|---|
| Entender quais observações entraram no treino | [01 · Dados](notebooks/01_dados.ipynb) |
| Conferir as previsões das dez sementes | [02 · Previsões](notebooks/02_previsoes.ipynb) |
| Distinguir resíduos de ajuste de erros prospectivos | [03 · Erros](notebooks/03_erros.ipynb) |
| Reconstruir a saída dos seis blocos | [04 · Blocos](notebooks/04_blocos.ipynb) |
| Comparar quartis e interpretar o bootstrap | [05 · Previsibilidade](notebooks/05_previsibilidade.ipynb) |
| Inspecionar os pesos reais na CPU | [06 · Modelo](notebooks/06_modelo_cpu.ipynb) |

## Proveniência

Execução de 16–17/12/2026, 20 redes, 300.000 atualizações e 320 estados de pesos. Consulte o [manifesto vigente](resultados/no_refit.json) e as [186 conferências](resultados/acceptance_no_refit.csv). A configuração original descreve também a etapa futura de reajuste, que foi adiada. A implementação usa o construtor de [Oreshkin et al.](https://arxiv.org/abs/1905.10437) no [commit c746a4f](https://github.com/ServiceNow/N-BEATS/tree/c746a4f13ffc957487e0c3279b182c3030836053). A janela 2H, a normalização robusta, MASE adaptado e a média de dez sementes são escolhas deste estudo. Os dados e as referências vêm do [M4](https://github.com/Mcompetitions/M4-methods/tree/6c1067e5a57161249b17289a565178dc7a3fb3ca).

Repositório público para pesquisa. Os arquivos no Google Drive exigem autorização separada. Observe a [licença dos autores](docs/LICENCA-NBEATS.txt), os termos das fontes e as permissões institucionais antes de redistribuir material. Guarde alterações em uma branch própria e resultados derivados fora do acervo original.
