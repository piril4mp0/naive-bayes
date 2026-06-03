echo "Treinando o modelo e gerando estatisticas..."
uv run python main.py

echo "Rodando o diagnostico teste..."
uv run python diagnostics.py
