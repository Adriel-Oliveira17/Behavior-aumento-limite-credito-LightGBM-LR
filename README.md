# Behavior Score: Modelo Preditivo para Aumento de Limite de Crédito

Este repositório apresenta o desenvolvimento e a comparação de dois modelos de **Credit Scoring (Behavior Score)** voltados para a decisão de aumento de limite de crédito: **LightGBM** e **Regressão Logística com WoE (Weight of Evidence)**.

O projeto cobre desde a definição da variável alvo (target) e prevenção de *data leakage* até a seleção de variáveis via **IV (Information Value)**, avaliação com métricas padrão de mercado financeiro e simulação de aprovação em carteira.

---

## Base de Dados e Definição do Target

A base original (`base_behavior_aumento_limite_100k_sem_target.csv`) contém **100.000 registros** e **18 variáveis** comportamentais, cadastrais e de mercado (como renda estimada, score interno, utilização de limite, histórico de atrasos e endividamento SCR).

Como a base não possuía variável alvo pré-definida, foi criada a regra de negócio para classificar o cliente como **Bom Pagador (`1`)** ou **Mau Pagador (`0`)**:

* **Atraso máximo nos últimos 6 meses:** `< 60 dias` (`max_atraso_dias_6m`)
* **Faturas pagas integralmente nos últimos 6 meses:** `>= 5` (`qtd_faturas_pagas_total_6m`)
* **Tempo desde o último atraso:** `>= 10 meses` (`meses_desde_ultimo_atraso`)

> **Resultado da marcação:** 57.994 clientes classificados como bons pagadores (**57,99%** da base).  
> **Prevenção de Data Leakage:** As três variáveis utilizadas na construção do target foram estritamente removidas da lista de candidatas à modelagem.

---

## Engenharia e Seleção de Variáveis

Foram criadas variáveis derivadas de alavancagem, comprometimento de renda, potencial de pagamento e folga de limite. Em seguida, aplicou-se o cálculo de **Information Value (IV)** com ponto de corte `IV >= 0.02` para filtrar apenas atributos com poder preditivo relevante.

**Variáveis selecionadas para os modelos:**
1. `uso_rotativo_6m`
2. `score_interno_atual`
3. `tempo_relacionamento_meses`

---

## Modelos Desenvolvidos

Os dados foram divididos em **80% treino e 20% teste** (`random_state=42`).

1. **LightGBM (`LGBMClassifier`)**
   * Modelo baseado em *Gradient Boosting* configurado com `n_estimators=500` e `learning_rate=0.05`.
   * Captura interações não lineares diretamente nas variáveis originais.

2. **Regressão Logística + WoE (`LogisticRegression`)**
   * Abordagem clássica de risco de crédito com alta interpretabilidade.
   * As variáveis contínuas foram discretizadas em decis e transformadas em **Weight of Evidence (WoE)** ajustado exclusivamente na base de treino para evitar vazamento de dados.

---

## Comparativo de Performance (Base de Teste)

| Métrica | LightGBM | Regressão Logística (WoE) | Interpretação |
| :--- | :---: | :---: | :--- |
| **AUC-ROC** | **0.8214** | 0.8171 | Capacidade geral de ordenação (maior é melhor) |
| **Gini** | **0.6428** | 0.6343 | Poder discriminatório: 2 * AUC - 1 (maior é melhor) |
| **KS** | **0.5212** | 0.5034 | Máxima separação entre bons e maus pagadores (maior é melhor) |
| **Brier Score** | **0.1514** | 0.1550 | Calibração das probabilidades previstas (menor é melhor) |
| **PSI (Treino vs. Teste)** | 0.0004 | **0.0002** | Estabilidade populacional (`< 0.10` indica alta estabilidade) |

### Principais Insights
* **Performance:** O **LightGBM** superou a Regressão Logística em todas as métricas de discriminação e calibração (destaque para o **KS de 52,12%** e **Gini de 64,28%**).
* **Trade-off de Negócio:** A **Regressão Logística com WoE** entregou resultados muito próximos com a vantagem de ser totalmente explicável, auditável e apresentar estabilidade ligeiramente superior (`PSI = 0.0002`).
* **Simulação de Política:** Ambos os notebooks incluem uma simulação com 20 perfis sintéticos de clientes utilizando ponto de corte de `probabilidade > 0.65` para aprovação automática de aumento de limite.

---

## Estrutura do Repositório

```text
├── Behavior_lgbm_bons_pagadores.ipynb             # Pipeline e avaliação com LightGBM
├── Behavior_regressao_logistica_bom_pagador.ipynb # Pipeline com WoE e Regressão Logística
├── base_behavior_aumento_limite_100k_sem_target.csv
└── README.md
```

---

## Tecnologias Utilizadas

* **Python 3.13.7**
* **Pandas** e **NumPy** (manipulação de dados e cálculo de IV/WoE/PSI)
* **Scikit-Learn** (divisão de dados, Regressão Logística, AUC e Brier Score)
* **LightGBM** (algoritmo de *Gradient Boosting*)
* **SciPy** (teste estatístico KS)
