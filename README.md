# GEO-HYBRI — modelo híbrido de geotecnia

Framework Python de geotecnia que combina equações físicas validadas com correções empíricas interpretáveis para dados SPT/CPT, umidade e sucção. O objetivo é explicitar a influência dos parâmetros e da variabilidade espacial, em vez de depender de pesos opacos.

## Escopo e estrutura

O projeto estima fator de segurança de taludes, potencial de liquefação, piping/erosão interna, capacidade de carga de fundações rasas e recalque por adensamento. Inclui análises de incerteza (FOSM, índice β e probabilidade de falha), regressão reversa, estudos de calibração e comparações com históricos CPT/SPT.

- [`main.py`](https://github.com/houslast3/GEO-HYBRI/blob/main/main.py): execução principal.
- [`solos/`](https://github.com/houslast3/GEO-HYBRI/tree/main/solos): equações, validação, estudos e carregamento de dados.
- [`dados/`](https://github.com/houslast3/GEO-HYBRI/tree/main/dados) e `BI2014_CPT_case_histories.csv`: conjuntos de dados utilizados nas análises.
- `comparativo.py`, `melhoria_modelo.py` e `relatorio_calibracao.py`: comparação, estudo de liquefação e relatórios de calibração.
- [`requirements.txt`](https://github.com/houslast3/GEO-HYBRI/blob/main/requirements.txt): dependências Python declaradas.

## Instalação e execução

Na raiz do clone:

```bash
python -m pip install -r requirements.txt
python main.py
```

Para os estudos específicos descritos no projeto:

```bash
python relatorio_calibracao.py
python melhoria_modelo.py
python comparativo.py
```

As saídas e os resultados dependem dos dados de entrada e dos pressupostos geotécnicos adotados. Os números de validação e calibração citados no README do projeto são resultados reportados pelos autores do modelo; não substituem investigação geotécnica, ensaios de campo ou avaliação de profissional habilitado.

## Figuras

As imagens abaixo estão presentes no repositório; os caminhos são relativos à raiz:

![Curva ROC](figuras/fig1_roc.png)

![Matriz de confusão](figuras/fig2_confusion.png)

![Comparação de resultados](figuras/fig9_comparativo.png)

| Figura | Link |
| --- | --- |
| ROC | [fig1_roc.png](figuras/fig1_roc.png) |
| Matriz de confusão | [fig2_confusion.png](figuras/fig2_confusion.png) |
| Trigger | [fig3_trigger.png](figuras/fig3_trigger.png) |
| Jornada | [fig4_jornada.png](figuras/fig4_jornada.png) |
| Eventos | [fig5_eventos.png](figuras/fig5_eventos.png) |
| FoS/CPT | [fig6_fos_cpt.png](figuras/fig6_fos_cpt.png) |
| Cc | [fig7_cc.png](figuras/fig7_cc.png) |
| φ | [fig8_phi.png](figuras/fig8_phi.png) |
| Comparativo | [fig9_comparativo.png](figuras/fig9_comparativo.png) |
| Histograma | [fig10_hist.png](figuras/fig10_hist.png) |
| Umidade | [fig11_umidade.png](figuras/fig11_umidade.png) |

## Imagens

![Curva ROC da classificação de liquefação.](figuras/fig1_roc.png)

Curva ROC da classificação de liquefação.

![Fator de segurança estimado a partir de dados CPT.](figuras/fig6_fos_cpt.png)

Fator de segurança estimado a partir de dados CPT.

![Comparação entre modelo físico e correções empíricas.](figuras/fig9_comparativo.png)

Comparação entre modelo físico e correções empíricas.

Figuras já publicadas no repositório, geradas pelos scripts Python do próprio projeto.
