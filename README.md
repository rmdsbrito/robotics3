# robotics3

> **Nota:** Para evitar conflitos de `PATH`, todos os scripts devem ser executados a partir da pasta raiz da entrega.

## Scripts para gerar as figuras do relatório

### `plot_inclinometer.py`
Aplica a matemática associada ao inclinómetro (acelerómetro) e testa nos ficheiros indicados. Testa também os filtros digitais no primeiro ficheiro passado em `argv`.

```bash
python code/plot_inclinometer.py data/arm/ssrot_x.csv data/arm/ssrot_y.csv data/arm/ssrot_z2.csv
```

### `plot_gyro.py`
Aplica a matemática associada ao giroscópio, comparando o método da matriz de rotação e o método de integração direta dos ângulos de Euler.

```bash
python code/plot_gyro.py data/arm/ssrot_x.csv data/arm/ssrot_y.csv data/arm/ssrot_z2.csv
```

### `plot_fusion.py`
Aplica a matemática associada ao Filtro Complementar.

```bash
python code/plot_fusion.py data/arm/ssrot_x.csv data/arm/ssrot_y.csv data/arm/ssrot_z2.csv
```

### `plot_ci_fusion.py`
Aplica a matemática associada à fusão por *Covariance Intersection* (CI).

```bash
python code/plot_ci_fusion.py data/arm/ssrot_x.csv data/arm/ssrot_y.csv data/arm/ssrot_z2.csv
```

### `plot_gestures.py`
Aplica o inclinómetro, o giroscópio e o Filtro Complementar aos *datasets* dos gestos manuais (*waving* e *punching*).

```bash
python code/plot_gestures.py data/gestures/wave.csv data/gestures/punch.csv
```

---

## Scripts para cálculo de métricas e visualização de dados

### `data_dynamic_tests.py`
Calcula os fatores de escala do giroscópio (matriz diagonal $3 \times 3$).

```bash
python code/test_values_plotting/data_dynamic_tests.py
```

### `data_long_tests.py`
Calcula as matrizes de covariância da derivada do *bias* para o acelerómetro e para o giroscópio ($Q_a$ e $Q_g$).

```bash
python code/test_values_plotting/data_long_tests.py
```

### `data_static_tests.py`
Calcula, a partir dos ensaios estáticos:
- Média e desvio padrão da aceleração (em cada eixo) por ficheiro;
- Média e desvio padrão das velocidades angulares (em cada eixo) por ficheiro;
- Matrizes de covariância do ruído ($3 \times 3$) para o acelerómetro e para o giroscópio;
- *Bias* do giroscópio (média dos vários ensaios);
- *Bias* do acelerómetro;
- Fatores de escala do acelerómetro (matriz diagonal $3 \times 3$).

```bash
python code/test_values_plotting/data_static_tests.py
```

### `plots.py`
Script auxiliar para visualizar os valores brutos obtidos em laboratório a partir de um ficheiro `.csv`.

```bash
python code/test_values_plotting/plots.py data/[pasta]/[ficheiro.csv]
```

## Link para a drive com os vídeos
https://drive.google.com/drive/folders/10uR7vLjnCFRBMDqLBRGXkz2WCLkC40gW?usp=drive_link