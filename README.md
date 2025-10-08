# Detecção de SPAM com LSTM (GloVe) e MLP (TF-IDF) - Vitto Mazeto

Este projeto desenvolve e compara modelos de detecção de SPAM em mensagens SMS usando:

* **LSTM** com **embeddings GloVe** (100d) para capturar semântica.
* **MLP** com **TF-IDF** como baseline forte baseado em frequência de termos.

O fluxo foi pensado para **Google Colab**, utilizando o **mínimo de células** possível, e com comentários explicativos no código.

## 1) Dataset

* Fonte: *SMS Spam Collection* (Kaggle).
* Arquivo: `spam.csv` (codificação `latin1` ou `ISO-8859-1`).
* Colunas originais mais comuns:

  * `v1` → rótulo (`ham` ou `spam`).
  * `v2` → texto da mensagem.
* Pré-processamento inicial:

  * Renomeação para `label` e `text`.
  * Remoção de colunas vazias/irrelevantes.
  * Conversão de `label` para `label_num` (`ham`=0, `spam`=1).
  * Remoção de linhas com texto nulo.

> Após limpeza, o dataframe é exibido com colunas: `label`, `label_num`, `text`, `char_len`, `word_len`.

## 2) Ambiente e Execução

* Ferramentas principais: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `nltk`, `tensorflow/keras`.
* No Colab:

  1. Execute a célula de **carregamento/inspeção** (fornecida por você).
  2. Execute a célula de **EDA e limpeza**.
  3. Execute a célula de **pré-processamento + tokenização + GloVe**.
  4. Execute a célula de **treino/avaliação LSTM e MLP**.

> Para o GloVe, o script baixa e descompacta `glove.6B.zip` diretamente do repositório da Stanford (dimensão escolhida: **100d**).

## 3) Análise Exploratória (EDA)

Visualizações geradas:

* **Balanceamento de classes**: gráfico de barras de `label_num` (0=ham, 1=spam). Em geral, o dataset é **desbalanceado**, com mais mensagens legítimas (ham).
* **Distribuições de comprimento**: histogramas de `char_len` e `word_len` para entender o tamanho típico das mensagens.

Observações:

* Mensagens SPAM tendem a apresentar certos padrões (ex.: palavras ligadas a promoções, ofertas, prêmios).
* O desbalanceamento motiva atenção a métricas além da acurácia (por exemplo, precisão/recall em SPAM).

## 4) Pipeline de PLN

Etapas aplicadas em `text_clean`:

* Remoção de URLs e dígitos.
* `lowercase`.
* Remoção de pontuação e múltiplos espaços.
* Remoção de *stopwords* em inglês (NLTK).

> O dataframe **pós-pré-processamento** é exibido, com amostras de `text` → `text_clean`.

Divisão de dados:

* **Treino/Teste** estratificado (80/20) com `random_state=42`.

## 5) Representações de Texto

### 5.1) Embeddings GloVe (para LSTM)

* Vocabulário: `max_words = 20000` (com `<OOV>`).
* Sequências e **padding**:

  * `max_len` definido pelo **percentil 95** do comprimento das sequências de treino.
  * No experimento reportado: `max_len = 20`.
* Matriz de embeddings:

  * `glove.6B.100d.txt` carregado em memória.
  * Palavras não encontradas ficam com vetor zero.
  * `trainable=False` para estabilizar o início do treinamento.

> Uma amostra de vetorização (sequências e comprimentos) é exibida em dataframe para inspeção rápida.

### 5.2) TF-IDF (para MLP)

* `TfidfVectorizer(max_features=20000, ngram_range=(1,2))` para capturar unigrama e bigrama.
* Matriz esparsa convertida para `float32` antes de alimentar a rede.

## 6) Modelos e Hiperparâmetros

### 6.1) LSTM + GloVe

* Arquitetura:

  * `Embedding(num_words, 100, weights=[embedding_matrix], trainable=False)`
  * `Bidirectional(LSTM(64))`
  * `Dropout(0.3)`
  * `Dense(64, activation='relu')`
  * `Dropout(0.3)`
  * `Dense(1, activation='sigmoid')`
* Treino:

  * Otimizador `adam`, `binary_crossentropy`.
  * `epochs=12`, `batch_size=64`, `validation_split=0.2`.
  * Callbacks: `EarlyStopping(monitor='val_accuracy', patience=3)` e `ReduceLROnPlateau`.

### 6.2) MLP + TF-IDF

* Arquitetura:

  * `Dense(256, relu)` → `Dropout(0.4)`
  * `Dense(64, relu)` → `Dropout(0.3)`
  * `Dense(1, sigmoid)`
* Treino:

  * Mesmo esquema de otimização e callbacks.
  * `epochs=20`, `batch_size=64`, `validation_split=0.2`.

## 7) Resultados

Divisão de teste: **1.115** amostras.

### 7.1) Acurácia (Teste)

| Modelo           | Vetorização   | Acurácia   |
| ---------------- | ------------- | ---------- |
| LSTM             | GloVe 100d    | **0,9731** |
| MLP (rede densa) | TF-IDF (1–2g) | **0,9803** |

### 7.2) Relatórios de Classificação (resumo)

* **LSTM + GloVe**

  * Classe 0 (ham): `precision=0.9855`, `recall=0.9834`, `f1=0.9845`
  * Classe 1 (spam): `precision=0.8940`, `recall=0.9060`, `f1=0.9000`

* **MLP + TF-IDF**

  * Classe 0 (ham): `precision=0.9816`, `recall=0.9959`, `f1=0.9887`
  * Classe 1 (spam): `precision=0.9704`, `recall=0.8792`, `f1=0.9225`

### 7.3) Matrizes de Confusão

* São exibidas no notebook como **heatmaps** após cada avaliação.
* Em linhas gerais:

  * **LSTM + GloVe** teve desempenho muito forte em ham e um bom equilíbrio em spam, com `recall` de spam ligeiramente superior ao do MLP.
  * **MLP + TF-IDF** atingiu **maior acurácia global** e f1 robusto, porém com `recall` de spam um pouco menor, refletindo mais falsos negativos em spam comparado ao LSTM.

## 8) Discussão

* **Por que o MLP+TF-IDF foi superior em acurácia?**
  Para textos curtos como SMS, TF-IDF com n-gramas captura sinais léxicos muito discriminativos (ex.: “win”, “free”, padrões de oferta). Isso frequentemente rivaliza ou supera embeddings densos quando o contexto é limitado e o vocabulário é relativamente controlado.

* **Pontos fortes do LSTM+GloVe**
  Capta semântica e variações linguísticas, oferecendo bom **recall** em spam, o que é relevante quando o custo de perder um spam (falso negativo) é alto. Ajustes como `Embedding(trainable=True)`, `LSTM` mais largo ou `GRU` podem melhorar resultados.

* **Impacto do desbalanceamento**
  Pequeno desbalanceamento favorece métricas globais; avaliar **precision/recall** por classe é importante. Para cenários de produção, considerar técnicas como:

  * `class_weight`,
  * *focal loss*,
  * oversampling de spam (ex.: SMOTE para TF-IDF),
  * limiar de decisão ajustado a partir da curva Precision-Recall.

## 9) Reprodutibilidade

* `random_state=42` no `train_test_split`.
* Seeds definidas para `numpy` e `tensorflow`.
* Resultados ainda podem variar com:

  * percentil usado no `max_len`,
  * dimensionalidade de embedding,
  * taxa de aprendizado e callbacks,
  * tamanho do vocabulário, n-gramas e limpeza.

## 10) Como Rodar (resumo)

1. **Célula 1 (já fornecida por você)**: carregar `spam.csv` e inspecionar.
2. **Célula 2**: EDA, limpeza e gráficos.
3. **Célula 3**: pré-processamento PLN, tokenização, download do GloVe, construção de `embedding_matrix` e amostra de vetorização.
4. **Célula 4**: treino/avaliação de **LSTM+GloVe** e **MLP+TF-IDF**, com exibição de relatórios e matrizes de confusão, e comparação de acurácias.

## 11) Limitações e Próximos Passos

* Testar **`Embedding(trainable=True)`** e arquiteturas **GRU/CNN-text**.
* Explorar **GloVe 200d/300d** e embeddings contextuais (ex.: **BERT** com *fine-tuning*).
* Ajustar **limiar de decisão** para otimizar `recall` de spam conforme o objetivo do negócio.
* Realizar **validação cruzada** estratificada para reduzir variância de estimativas.
* Aplicar **class weighting** ou reamostragem para compensar desbalanceamento.
* Incluir **análise de erros** qualitativa (ex.: top mensagens mal classificadas).

---

**Resumo:** O baseline **MLP+TF-IDF** atingiu a melhor acurácia global (**0,9803**), enquanto o **LSTM+GloVe** apresentou desempenho competitivo (**0,9731**) e bom equilíbrio de métricas, especialmente em `recall` para a classe SPAM. A escolha do modelo final depende do objetivo (minimizar falsos negativos de SPAM ou maximizar acurácia geral) e do custo operacional.
