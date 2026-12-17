# robotics3

Nota:
Para evitar conflitos de PATH, todos os ficheiros devem ser corridos da página de entrega

Ficheiros para obter figuras dos relatórios:

- plot_inclinometer.py: Aplica a matemática associada ao inclinometro e testa nos ficheiros escolhidos. Testa também os filtros no primeiros dos ficheiros enunciados em argv

    - cmd: python code/plot_inclinometer.py data/arm/ssrot_x.csv data/arm/ssrot_y.csv data/arm/ssrot_z2.csv

- plot_gyro.py: Aplica a matemática associada ao giroscópio, para o método da matriz e de dos angulos direto

    - cmd: python code/plot_gyro.py data/arm/ssrot_x.csv data/arm/ssrot_y.csv data/arm/ssrot_z2.csv

- plot_fusion.py: Aplica a matemática associada ao Filtro Complementar

    - cmd: python code/plot_fusion.py data/arm/ssrot_x.csv data/arm/ssrot_y.csv data/arm/ssrot_z2.csv

- plot_ci_fusion.py: Aplica a matemática associada à Covariance Intersection

    - cmd: python code/plot_ci_fusion.py data/arm/ssrot_x.csv data/arm/ssrot_y.csv data/arm/ssrot_z2.csv  

- plot_gestures.py: Aplica o inclinometro, o giroscópio, o filtro complementar e depois aplica-os nos datasets escolhidos: Os dos gestos

    - cmd: python code/plot_gestures.py data/gestures/wave.csv data/gestures/punch.csv


Ficheiros para retirar as métricas:

- data_dynamic_test.py: Calcula os fatores de escala do giroscópio (matriz 3x3 diagonal)

    - cmd: python code/test_values_plotting/data_dynamic_tests.py

- data_long_tests.py: Calcula as matrizes de covariância da derivada do bias para o acelerómetro e para o giroscópio (Q_a e Q_g)

    - cmd: python code/test_values_plotting/data_long_tests.py

- data_long_tests.py: Calcula as matrizes de covariância da derivada do bias para o acelerómetro e para o giroscópio (Q_a e Q_g)

    - cmd: python code/test_values_plotting/data_long_tests.py