# Naive-Bayes

## Fontes
Foi realizado o scraping das seguintes fontes no ano de 2020 filtrando por notícias relacionadas a COVID-19
* **Os fatos** - Fake News
* **Globo** - Real News

## Estrutura dos dados
news_title: string, isReal: boolean

## Parametros do treinamento
* 25% - Testes
* 75% - Treinamento

## Qualidade dos Dados
* Remoção das stopwords brasileiras;
* Remoção de padrões como "falsa", "é falso", "são falsos", etc. das notícias falsas;
* 200 notícias reais e 200 notícias falsas.

## Rode o scraping, o treinamento e gere um relatório do modelo
./run.sh

## Teste o modelo (dados precisam estar disponiveis)
./test.sh
