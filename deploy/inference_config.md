# Configuração de Inferência (Azure ML)

Este projeto foi estruturado para deployment no Azure ML.

Componentes:
- score.py: script de inferência
- conda.yaml: ambiente de execução
- Modelo registrado via MLflow

Fluxo esperado:
1. Treinamento no Azure ML Compute
2. Registro do modelo
3. Criação de endpoint online
4. Consumo via REST API
