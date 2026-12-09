# Behavior Score: Modelo Preditivo para Aumento de Limite de Crédito

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-data%20analysis-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-modeling-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-gradient%20boosting-02569B)

Projeto de **credit scoring comportamental (behavior score)** para apoiar a decisão de aumento de limite de crédito. O repositório compara dois modelos:

- **Regressão logística com WoE** (*Weight of Evidence*): abordagem clássica em risco de crédito, com alta interpretabilidade e auditabilidade.
- **LightGBM Classifier**: modelo desafiante baseado em *gradient boosting*, capaz de capturar relações não lineares entre as variáveis.

O fluxo cobre a construção da variável alvo, prevenção de vazamento de dados (*data leakage*), engenharia de variáveis, seleção por **Information Value (IV)**, treinamento, avaliação com métricas usuais em crédito e uma simulação de decisão para 20 perfis de clientes.

## Base de dados e definição do target

A base `base_behavior_aumento_limite_100k_sem_target.csv` contém **100.000 registros** e **18 variáveis** comportamentais, cadastrais e de mercado, como score interno, utilização de limite, histórico de atrasos, renda estimada e endividamento no SCR.

Como a base não possui uma variável alvo pré-definida, o target foi construído por uma regra de negócio. Um cliente é classificado como **bom pagador (`1`)** quando atende simultaneamente aos três critérios:

| Critério | Variável | Regra |
|---|---|---|
| Atraso máximo nos últimos 6 meses | `max_atraso_dias_6m` | `< 60` dias |
| Faturas pagas integralmente nos últimos 6 meses | `qtd_faturas_pagas_total_6m` | `>= 5` |
| Tempo desde o último atraso | `meses_desde_ultimo_atraso` | `>= 10` meses |

Clientes que não atendem a todos os critérios são classificados como **maus pagadores (`0`)**. Pela regra, **57.994 clientes (57,99%)** foram classificados como bons pagadores.

> **Prevenção de vazamento:** as três variáveis utilizadas na construção do target foram removidas da lista de variáveis candidatas à modelagem. Assim, os modelos não recebem diretamente as informações que definem a resposta.

## Engenharia e seleção de variáveis

Foram criadas três variáveis derivadas:

- `alavancagem_potencial = limite_atual / renda_mensal_estimada`
- `compromentimento_renda_mensal_potencial = renda_mensal_estimada / limite_atual`
- `potencial_de_pagamento = saldo_medio_conta / limite_atual`

A base foi dividida em **80% para treino e 20% para teste**, com `random_state=42` e estratificação pela variável alvo. Os dois modelos utilizam exatamente a mesma divisão, permitindo uma comparação pareada no mesmo conjunto de teste.

A seleção de variáveis foi feita por **Information Value (IV)**, calculado somente na base de treino, com ponto de corte `IV >= 0,02`. As variáveis selecionadas foram:

| Variável | IV no treino | Leitura |
|---|---:|---|
| `uso_rotativo_6m` | 3,9712 | Poder preditivo extremamente alto |
| `score_interno_atual` | 1,7995 | Poder preditivo muito alto |
| `tempo_relacionamento_meses` | 0,0295 | Poder preditivo fraco, mas acima do corte |

As demais variáveis candidatas ficaram abaixo do ponto de corte e não entraram nos modelos finais.

## Modelos desenvolvidos

### Regressão logística com WoE

As variáveis selecionadas foram transformadas em **Weight of Evidence (WoE)** usando apenas a base de treino:

- `score_interno_atual` e `tempo_relacionamento_meses` foram discretizadas em decis calculados no treino.
- `uso_rotativo_6m` foi tratada por seus valores, com truncamento em 2.
- Os mesmos cortes e mapeamentos WoE do treino foram aplicados à base de teste.

O modelo final é uma `LogisticRegression(max_iter=1000)`. Essa abordagem é especialmente relevante em crédito porque permite interpretar a contribuição de cada faixa de variável e auditar a decisão do modelo.

### LightGBM Classifier

O modelo desafiante é um `LGBMClassifier` configurado com:

```python
LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    random_state=42,
    verbose=-1
)
```

Ele recebe diretamente as três variáveis selecionadas, sem transformação WoE, e pode capturar interações e relações não lineares entre elas.

## Resultados na base de teste

| Métrica | LightGBM | Regressão logística (WoE) | Interpretação |
|---|---:|---:|---|
| **AUC-ROC** | **0,8280** | 0,8221 | Capacidade geral de ordenação; maior é melhor |
| **Gini** | **0,6561** | 0,6442 | Poder discriminatório, calculado como `2 × AUC − 1`; maior é melhor |
| **KS** | **0,5286** | 0,5063 | Separação máxima entre bons e maus pagadores; maior é melhor |
| **Brier Score** | **0,1494** | 0,1543 | Erro quadrático das probabilidades; menor é melhor |
| **PSI (treino vs. teste)** | **0,0003** | **0,0003** | Diferença entre as distribuições de score; menor indica maior semelhança |

### Principais leituras

- O **LightGBM** apresentou o melhor desempenho nas métricas de discriminação e no Brier Score.
- A **regressão logística com WoE** ficou próxima do LightGBM, com a vantagem de ser mais interpretável e auditável, características importantes em modelos de crédito.
- O PSI praticamente zero indica que as distribuições de score do treino e do teste são muito semelhantes. Como a divisão foi aleatória e estratificada, esse resultado não deve ser interpretado como validação de estabilidade temporal.
- A comparação evidencia o trade-off clássico entre **performance preditiva** e **explicabilidade**: o LightGBM é o modelo desafiante mais forte, enquanto a regressão logística representa a abordagem tradicional de mercado.

## Simulação de decisão

Os dois notebooks incluem uma simulação com **20 perfis sintéticos de clientes**, construídos a partir das três variáveis selecionadas. Para fins ilustrativos, um perfil é marcado como aprovado para aumento de limite quando:

```text
probabilidade de bom pagador > 0,65
```

Esse ponto de corte é apenas uma regra de demonstração. Em uma aplicação real, ele deveria ser definido a partir de apetite a risco, perda esperada, custo de capital, rentabilidade, limites de exposição e demais políticas da instituição.

## Estrutura do repositório

```text
.
├── Behavior_lgbm_bons_pagadores.ipynb
├── Behavior_regressao_logistica_bom_pagador.ipynb
├── base_behavior_aumento_limite_100k_sem_target.csv
├── requirements.txt
└── README.md
```

- `Behavior_lgbm_bons_pagadores.ipynb`: pipeline completo com LightGBM.
- `Behavior_regressao_logistica_bom_pagador.ipynb`: pipeline completo com WoE e regressão logística.
- `base_behavior_aumento_limite_100k_sem_target.csv`: base comportamental com 100 mil registros, ainda sem a coluna de target.
- `requirements.txt`: dependências necessárias para executar os notebooks.

## Como executar

Instale as dependências:

```bash
pip install -r requirements.txt
```

Depois, abra um dos notebooks e execute as células em ordem, mantendo o arquivo CSV na raiz do repositório:

- `Behavior_lgbm_bons_pagadores.ipynb`
- `Behavior_regressao_logistica_bom_pagador.ipynb`

## Limitações e cuidados metodológicos

- O target é uma **regra construída a partir do comportamento observado**, não um evento futuro de inadimplência acompanhado em uma janela de performance. Portanto, o modelo estima a probabilidade de o cliente satisfazer essa regra, e não diretamente a probabilidade de default futuro.
- O IV de `uso_rotativo_6m` é extremamente alto, o que indica uma relação quase determinística com o target nesta base. Em dados reais, um valor dessa magnitude exigiria investigação cuidadosa de vazamento, qualidade da variável e processo de geração dos dados.
- A validação foi feita com divisão aleatória estratificada. Para uma avaliação mais próxima do uso real, seria importante adicionar validação temporal, por exemplo treinando em um período e testando em um período posterior.
- O ponto de corte de `0,65` usado na simulação não foi otimizado economicamente e não representa uma política de crédito pronta para produção.

## Tecnologias utilizadas

- **Python**
- **Pandas** e **NumPy** para manipulação de dados e cálculo de IV, WoE e PSI
- **scikit-learn** para divisão treino/teste, regressão logística, AUC e Brier Score
- **LightGBM** para o modelo de *gradient boosting*
- **SciPy** para o cálculo do KS
