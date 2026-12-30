# Experimentos — Nem todo drift é ataque (SBRC 2027, v1)

Requisitos: Python 3.11+, `pip install river pandas pyarrow scikit-learn scipy matplotlib`.
Dados: `dtst.csv` do dataset OpenIreland (Mendeley Data, DOI 10.17632/t2rzh9y4mp.1).

Ordem de execução:
1. `python prep.py`  — lê o dtst.csv, remove features constantes, gera `oi.parquet` (ajuste o caminho do CSV no topo do script).
2. `python calib.py` — fluxos de CALIBRAÇÃO (sementes 100–139), treina o classificador de caracterização (`clf.pkl`).
3. `python run_all.py` — fluxos de TESTE (sementes 0–29): todos os métodos e orçamentos (`results.csv`) e detectores (`detectors.csv`).
4. `python analysis.py` — Friedman/Nemenyi, Wilcoxon, AUC nos eventos de teste.
5. `python figs.py` — figuras do artigo.

Arquivos: `streams.py` (construção dos fluxos), `sim.py` (perfil, caracterização, política e baselines).
Calibração e teste usam sessões disjuntas do testbed (ver `split_sessions`).

v2: `python extras.py` — análises pedidas na revisão (recontagem de transições, pesos e ablação dos sinais,
sensibilidade de theta e da regra >=1/>=2, TPR por tipo de ataque, latência da caracterização e teste de estresse
com drift benigno forte). Saídas em `x_*.csv`.
